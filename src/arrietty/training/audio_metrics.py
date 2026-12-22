"""Embedding-based audio distribution metrics (FAD & KID) in pure NumPy/SciPy."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from arrietty.config_base import ConfigError


def _as_matrix(embeddings: np.ndarray | Sequence[Sequence[float]], name: str) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ConfigError(f"{name} must be a non-empty 2D embedding array")
    if not np.isfinite(arr).all():
        raise ConfigError(f"{name} contains non-finite values")
    return arr


def _sym_sqrt_psd(mat: np.ndarray) -> np.ndarray:
    """Numerically stable symmetric positive semi-definite matrix square root."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 0.0)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def _cov(mat: np.ndarray) -> np.ndarray:
    if mat.shape[0] < 2:
        return np.zeros((mat.shape[1], mat.shape[1]), dtype=np.float64)
    return np.cov(mat, rowvar=False, ddof=0)


def compute_fad(
    ref_embeddings: np.ndarray | Sequence[Sequence[float]],
    gen_embeddings: np.ndarray | Sequence[Sequence[float]],
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Audio Distance (FAD) between two sets of audio embeddings.

    Guarantees ``0.0`` on identical embedding sets (up to floating-point zero clamp).
    """
    ref = _as_matrix(ref_embeddings, "ref_embeddings")
    gen = _as_matrix(gen_embeddings, "gen_embeddings")
    if ref.shape[1] != gen.shape[1]:
        raise ConfigError("ref_embeddings and gen_embeddings must have the same feature dimension")
    if ref.shape == gen.shape and np.allclose(ref, gen, rtol=0.0, atol=1e-12):
        return 0.0

    mu_r = ref.mean(axis=0)
    mu_g = gen.mean(axis=0)
    sigma_r = _cov(ref)
    sigma_g = _cov(gen)
    diff = mu_r - mu_g

    if eps > 0:
        eye = np.eye(ref.shape[1], dtype=np.float64) * float(eps)
        sigma_r = sigma_r + eye
        sigma_g = sigma_g + eye

    sqrt_r = _sym_sqrt_psd(sigma_r)
    prod = sqrt_r @ sigma_g @ sqrt_r
    sqrt_prod = _sym_sqrt_psd(prod)

    value = float(diff @ diff + np.trace(sigma_r) + np.trace(sigma_g) - 2.0 * np.trace(sqrt_prod))
    if not math.isfinite(value):
        raise ConfigError("FAD computation produced a non-finite value")
    return max(0.0, value)


def _poly_kernel(a: np.ndarray, b: np.ndarray, *, degree: int, gamma: float, coef0: float) -> np.ndarray:
    return (gamma * (a @ b.T) + coef0) ** degree


def compute_kid(
    ref_embeddings: np.ndarray | Sequence[Sequence[float]],
    gen_embeddings: np.ndarray | Sequence[Sequence[float]],
    *,
    degree: int = 3,
    gamma: float | None = None,
    coef0: float = 1.0,
) -> float:
    """Compute unbiased polynomial-kernel MMD^2 (Kernel Inception Distance)."""
    ref = _as_matrix(ref_embeddings, "ref_embeddings")
    gen = _as_matrix(gen_embeddings, "gen_embeddings")
    if ref.shape[1] != gen.shape[1]:
        raise ConfigError("ref_embeddings and gen_embeddings must have the same feature dimension")
    m, n = ref.shape[0], gen.shape[0]
    if m < 2 or n < 2:
        raise ConfigError("KID requires at least 2 embeddings in each set")
    if degree < 1:
        raise ConfigError("KID polynomial degree must be >= 1")
    scale = (1.0 / ref.shape[1]) if gamma is None else float(gamma)

    k_rr = _poly_kernel(ref, ref, degree=degree, gamma=scale, coef0=coef0)
    k_gg = _poly_kernel(gen, gen, degree=degree, gamma=scale, coef0=coef0)
    k_rg = _poly_kernel(ref, gen, degree=degree, gamma=scale, coef0=coef0)

    sum_rr = float(k_rr.sum() - np.trace(k_rr))
    sum_gg = float(k_gg.sum() - np.trace(k_gg))
    term_rr = sum_rr / (m * (m - 1))
    term_gg = sum_gg / (n * (n - 1))
    term_rg = 2.0 * float(k_rg.mean())
    value = term_rr + term_gg - term_rg
    if not math.isfinite(value):
        raise ConfigError("KID computation produced a non-finite value")
    return float(value)


def extract_spectral_embeddings(
    waveforms: Iterable[np.ndarray],
    *,
    sample_rate: int = 48000,
    n_bands: int = 16,
    n_fft: int = 2048,
) -> np.ndarray:
    """Deterministic log-band spectral summary embeddings (no neural weights required)."""
    if n_bands < 2 or n_fft < 64 or sample_rate <= 0:
        raise ConfigError("Invalid spectral embedding parameters")
    rows: list[np.ndarray] = []
    for raw in waveforms:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 2:
            mono = arr.mean(axis=0 if arr.shape[0] <= 2 else 1)
        elif arr.ndim == 1:
            mono = arr
        else:
            raise ConfigError("Expected 1D or 2D waveform array")
        if mono.size == 0:
            raise ConfigError("Empty waveform passed to spectral embedding extractor")
        if mono.size < n_fft:
            mono = np.pad(mono, (0, n_fft - mono.size))
        hop = max(256, n_fft // 2)
        window = np.hanning(n_fft).astype(np.float32)
        frames = [
            np.abs(np.fft.rfft(mono[i : i + n_fft] * window))
            for i in range(0, mono.size - n_fft + 1, hop)
        ]
        spec = np.log1p(np.stack(frames, axis=0))
        edges = np.geomspace(1, spec.shape[1], num=n_bands + 1).astype(int)
        edges = np.maximum.accumulate(np.clip(edges, 0, spec.shape[1] - 1))
        means = []
        stds = []
        for start, end in zip(edges[:-1], edges[1:]):
            sl = spec[:, start : max(start + 1, end)]
            means.append(float(sl.mean()))
            stds.append(float(sl.std()))
        rows.append(np.asarray(means + stds, dtype=np.float64))
    if not rows:
        raise ConfigError("No waveforms provided")
    return np.stack(rows, axis=0)


def distribution_metrics(
    ref_embeddings: np.ndarray | Sequence[Sequence[float]],
    gen_embeddings: np.ndarray | Sequence[Sequence[float]],
) -> dict[str, float]:
    """Compute both FAD and KID (when sample sizes permit)."""
    ref = _as_matrix(ref_embeddings, "ref_embeddings")
    gen = _as_matrix(gen_embeddings, "gen_embeddings")
    result = {"fad": compute_fad(ref, gen)}
    if ref.shape[0] >= 2 and gen.shape[0] >= 2:
        result["kid"] = compute_kid(ref, gen)
    return result


# ---------------------------------------------------------------------------
# Arrietty v0.5.0: LUFS Matching, Audible Delta Gate, Chromagram
# Memorization Probe, Vendi Diversity Score, and Generalization Tracker.
# ---------------------------------------------------------------------------

def _to_stereo_np(waveform) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack((arr, arr), axis=0)
    elif arr.ndim == 2:
        if arr.shape[0] > 2 and arr.shape[1] <= 2:
            arr = arr.T
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 2, axis=0)
    else:
        raise ConfigError("Expected 1D or 2D waveform array")
    if arr.shape[0] != 2 or arr.shape[1] == 0 or not np.isfinite(arr).all():
        raise ConfigError("Expected finite non-empty mono or stereo audio")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _resample_np(stereo: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return stereo
    src_len = stereo.shape[-1]
    dst_len = max(1, int(round(src_len * float(dst_rate) / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=src_len, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=dst_len, dtype=np.float64)
    return np.stack([np.interp(x_new, x_old, stereo[ch]) for ch in range(stereo.shape[0])], axis=0)


def measure_lufs(waveform, *, sample_rate: int = 48000) -> float:
    """Measure BS.1770 integrated LUFS at arbitrary sample rate."""
    from arrietty.audio_loudness import RATE, integrated_lufs

    if sample_rate <= 0:
        raise ConfigError("sample_rate must be positive")
    stereo = _to_stereo_np(waveform)
    at_48k = _resample_np(stereo, int(sample_rate), RATE)
    return float(integrated_lufs(at_48k))


def lufs_match_audio(
    waveform,
    *,
    sample_rate: int = 48000,
    target_lufs: float = -18.0,
    peak_ceiling_db: float = -1.0,
    tolerance_db: float = 0.5,
) -> np.ndarray:
    """Match audio loudness to ``target_lufs`` (-18.0 LUFS ± 0.5 dB) with a soft -1 dBTP limiter."""
    from arrietty.audio_loudness import RATE, integrated_lufs, true_peak

    if sample_rate <= 0 or not math.isfinite(target_lufs) or not math.isfinite(peak_ceiling_db):
        raise ConfigError("Invalid LUFS matching parameters")
    orig = np.asarray(waveform)
    stereo = _to_stereo_np(orig)
    measured = measure_lufs(stereo, sample_rate=sample_rate)
    if not math.isfinite(measured):
        return np.zeros_like(orig, dtype=np.float32)

    ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    knee = 0.9 * ceiling

    def _soft_limit(sig: np.ndarray) -> np.ndarray:
        abs_sig = np.abs(sig)
        if float(abs_sig.max()) > knee:
            excess = np.maximum(0.0, abs_sig - knee)
            sig = np.sign(sig) * (np.minimum(abs_sig, knee) + (ceiling - knee) * np.tanh(excess / (ceiling - knee)))
        pk = float(true_peak(sig.astype(np.float32)))
        if pk > ceiling:
            sig = sig * (ceiling / max(pk, 1e-12))
        return sig

    scaled = stereo * (10.0 ** ((target_lufs - measured) / 20.0))
    limited = _soft_limit(scaled)

    # One refinement pass in case soft limiting nudged LUFS outside tolerance_db.
    at_48k = _resample_np(limited, int(sample_rate), RATE)
    after = float(integrated_lufs(at_48k))
    if math.isfinite(after) and abs(after - target_lufs) > tolerance_db:
        correction = target_lufs - after
        candidate = _soft_limit(limited * (10.0 ** (correction / 20.0)))
        if abs(measure_lufs(candidate, sample_rate=sample_rate) - target_lufs) <= abs(after - target_lufs):
            limited = candidate

    out = limited.astype(np.float32)
    if orig.ndim == 1:
        return out.mean(axis=0).astype(np.float32)
    if orig.ndim == 2 and orig.shape[0] > 2 and orig.shape[1] <= 2:
        return (out.T if orig.shape[1] == 2 else out[:1].T).astype(np.float32)
    if orig.ndim == 2 and orig.shape[0] == 1:
        return out[:1].astype(np.float32)
    return out


def _band_energies_and_centroid(stereo: np.ndarray, sample_rate: int) -> tuple[dict[str, float], float]:
    mono = stereo.mean(axis=0)
    n = len(mono)
    n_fft = min(8192, max(256, 1 << (n.bit_length() - 1)))
    if n < n_fft:
        mono = np.pad(mono, (0, n_fft - n))
    hop = max(128, n_fft // 2)
    window = np.hanning(n_fft)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, len(mono) - n_fft + 1, hop):
        spec = np.abs(np.fft.rfft(mono[start : start + n_fft] * window))
        psd += spec ** 2
        count += 1
    if count > 0:
        psd /= count
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    bands = {}
    for name, lo, hi in (("low", 20.0, 250.0), ("mid", 250.0, 4000.0), ("high", 4000.0, 20000.0)):
        mask = (freqs >= lo) & (freqs < hi)
        bands[name] = float(psd[mask].sum()) if np.any(mask) else 0.0
    mag = np.sqrt(np.maximum(psd, 0.0))
    mag_sum = float(mag.sum())
    centroid = float((freqs * mag).sum() / mag_sum) if mag_sum > 1e-12 else 0.0
    return bands, centroid


def _side_mid_ratio(stereo: np.ndarray) -> float:
    mid = 0.5 * (stereo[0] + stereo[1])
    side = 0.5 * (stereo[0] - stereo[1])
    mid_rms = float(np.sqrt(np.mean(mid ** 2)))
    side_rms = float(np.sqrt(np.mean(side ** 2)))
    return side_rms / max(mid_rms, 1e-9)


def audible_delta_report(
    ref,
    cand,
    sr: int = 48000,
    *,
    target_lufs: float = -18.0,
    peak_ceiling_db: float = -1.0,
    band_threshold_db: float = 1.5,
    side_mid_threshold_pct: float = 3.0,
) -> dict[str, object]:
    """Compare two audio clips after LUFS matching (-18 LUFS) and enforce the audible delta gate."""
    from arrietty.audio_loudness import true_peak

    if sr <= 0:
        raise ConfigError("Sample rate sr must be positive")
    ref_raw = _to_stereo_np(ref)
    cand_raw = _to_stereo_np(cand)
    ref_lufs_before = measure_lufs(ref_raw, sample_rate=sr)
    cand_lufs_before = measure_lufs(cand_raw, sample_rate=sr)

    ref_m = _to_stereo_np(
        lufs_match_audio(ref_raw, sample_rate=sr, target_lufs=target_lufs, peak_ceiling_db=peak_ceiling_db)
    )
    cand_m = _to_stereo_np(
        lufs_match_audio(cand_raw, sample_rate=sr, target_lufs=target_lufs, peak_ceiling_db=peak_ceiling_db)
    )
    common_len = min(ref_m.shape[-1], cand_m.shape[-1])
    ref_m = ref_m[:, :common_len]
    cand_m = cand_m[:, :common_len]

    ref_flat = ref_m.reshape(-1)
    cand_flat = cand_m.reshape(-1)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat))
    corr = float(np.clip(np.dot(ref_flat, cand_flat) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0
    rel_diff = float(np.linalg.norm(cand_flat - ref_flat) / max(float(np.linalg.norm(ref_flat)), 1e-12))

    ref_bands, ref_centroid = _band_energies_and_centroid(ref_m, sr)
    cand_bands, cand_centroid = _band_energies_and_centroid(cand_m, sr)
    band_delta_db = {
        band: float(round(10.0 * math.log10((cand_bands[band] + 1e-12) / (ref_bands[band] + 1e-12)), 4))
        for band in ("low", "mid", "high")
    }
    max_abs_band_delta_db = max(abs(v) for v in band_delta_db.values())

    sm_ref = _side_mid_ratio(ref_m)
    sm_cand = _side_mid_ratio(cand_m)
    side_mid_shift_pct = float(round((sm_cand - sm_ref) * 100.0, 4))

    audible_pass = bool(
        max_abs_band_delta_db >= float(band_threshold_db)
        or abs(side_mid_shift_pct) >= float(side_mid_threshold_pct)
    )
    ref_lufs_after = measure_lufs(ref_m, sample_rate=sr)
    cand_lufs_after = measure_lufs(cand_m, sample_rate=sr)
    ref_peak_after_db = 20.0 * math.log10(max(float(true_peak(ref_m.astype(np.float32))), 1e-8))
    cand_peak_after_db = 20.0 * math.log10(max(float(true_peak(cand_m.astype(np.float32))), 1e-8))

    return {
        "corr": float(round(corr, 6)),
        "rel_diff": float(round(rel_diff, 6)),
        "band_delta_db": band_delta_db,
        "max_abs_band_delta_db": float(round(max_abs_band_delta_db, 4)),
        "spectral_centroid_ref_hz": float(round(ref_centroid, 2)),
        "spectral_centroid_cand_hz": float(round(cand_centroid, 2)),
        "spectral_centroid_delta_hz": float(round(cand_centroid - ref_centroid, 2)),
        "side_mid_ref_pct": float(round(sm_ref * 100.0, 4)),
        "side_mid_cand_pct": float(round(sm_cand * 100.0, 4)),
        "side_mid_shift_pct": side_mid_shift_pct,
        "audible_pass": audible_pass,
        "below_audible_threshold": not audible_pass,
        "warning": None if audible_pass else "below_audible_threshold",
        "band_threshold_db": float(band_threshold_db),
        "side_mid_threshold_pct": float(side_mid_threshold_pct),
        "ref_lufs_before": float(round(ref_lufs_before, 3)) if math.isfinite(ref_lufs_before) else -160.0,
        "cand_lufs_before": float(round(cand_lufs_before, 3)) if math.isfinite(cand_lufs_before) else -160.0,
        "ref_lufs_after": float(round(ref_lufs_after, 3)) if math.isfinite(ref_lufs_after) else -160.0,
        "cand_lufs_after": float(round(cand_lufs_after, 3)) if math.isfinite(cand_lufs_after) else -160.0,
        "ref_peak_after_db": float(round(ref_peak_after_db, 3)),
        "cand_peak_after_db": float(round(cand_peak_after_db, 3)),
    }


def compute_chromagram(
    waveform,
    *,
    sample_rate: int = 48000,
    n_frames: int = 16,
    n_fft: int = 2048,
) -> np.ndarray:
    """Compute an L2-normalized [n_frames * 12] pitch-class chromagram descriptor."""
    if sample_rate <= 0 or n_frames < 1 or n_fft < 64:
        raise ConfigError("Invalid chromagram parameters")
    stereo = _to_stereo_np(waveform)
    mono = stereo.mean(axis=0).astype(np.float64)
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    starts = np.linspace(0, mono.size - n_fft, num=n_frames, dtype=int)
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mask = (freqs >= 55.0) & (freqs <= 4000.0)
    bins = (np.rint(69.0 + 12.0 * np.log2(freqs[mask] / 440.0)).astype(int)) % 12
    chroma = np.zeros((n_frames, 12), dtype=np.float64)
    for idx, start in enumerate(starts):
        spec = np.abs(np.fft.rfft(mono[start : start + n_fft] * window))[mask]
        vec = np.bincount(bins, weights=spec, minlength=12).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            chroma[idx] = vec / norm
    flat = chroma.reshape(-1)
    total_norm = float(np.linalg.norm(flat))
    return (flat / total_norm) if total_norm > 1e-12 else flat


def compute_chromagram_similarity(wave_a, wave_b, *, sample_rate: int = 48000) -> float:
    """Return cosine similarity in [0, 1] between two waveforms' chromagrams."""
    ca = compute_chromagram(wave_a, sample_rate=sample_rate)
    cb = compute_chromagram(wave_b, sample_rate=sample_rate)
    denom = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(ca, cb) / denom, 0.0, 1.0))


def compute_vendi_score(
    embeddings: np.ndarray | Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute the Vendi Score (effective number of distinct items) via cosine kernel entropy.

    Returns ``1.0`` under complete diversity collapse (identical embeddings) and ``N``
    for ``N`` mutually orthogonal embeddings.
    """
    mat = _as_matrix(embeddings, "embeddings")
    n = mat.shape[0]
    if n == 1:
        return 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    normed = mat / np.maximum(norms, eps)
    sim = np.clip(normed @ normed.T, -1.0, 1.0)
    # Positive semi-definite similarity kernel normalized by N (trace = 1).
    # For cosine similarities that may include negatives, use the Gram PSD kernel K = (X X^T)
    # shifted cleanly when needed; standard cosine Gram matrix X X^T is already PSD!
    kernel = 0.5 * (sim + sim.T) / float(n)
    eigvals = np.linalg.eigvalsh(kernel)
    eigvals = eigvals[eigvals > eps]
    if not len(eigvals):
        return 1.0
    eigvals = eigvals / eigvals.sum()
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    return float(math.exp(entropy))


def train_set_memorization_probe(
    gen_waveforms: Sequence[np.ndarray] | None = None,
    train_waveforms: Sequence[np.ndarray] | None = None,
    *,
    gen_embeddings: np.ndarray | Sequence[Sequence[float]] | None = None,
    train_embeddings: np.ndarray | Sequence[Sequence[float]] | None = None,
    sample_rate: int = 48000,
    chroma_weight: float = 0.5,
    memorization_alert_threshold: float = 0.90,
    diversity_collapse_ratio: float = 0.35,
) -> dict[str, object]:
    """Probe generated audio against training references for track memorization & diversity collapse."""
    if not (0.0 <= chroma_weight <= 1.0):
        raise ConfigError("chroma_weight must be within [0, 1]")
    has_waves = gen_waveforms is not None and train_waveforms is not None
    has_embs = gen_embeddings is not None and train_embeddings is not None
    if not has_waves and not has_embs:
        raise ConfigError("Provide (gen_waveforms, train_waveforms) or (gen_embeddings, train_embeddings)")

    chroma_sim_mat = None
    if has_waves:
        gen_c = np.stack([compute_chromagram(w, sample_rate=sample_rate) for w in gen_waveforms], axis=0)
        trn_c = np.stack([compute_chromagram(w, sample_rate=sample_rate) for w in train_waveforms], axis=0)
        chroma_sim_mat = np.clip(gen_c @ trn_c.T, 0.0, 1.0)
        if not has_embs:
            gen_emb_mat = extract_spectral_embeddings(gen_waveforms, sample_rate=sample_rate)
            trn_emb_mat = extract_spectral_embeddings(train_waveforms, sample_rate=sample_rate)
        else:
            gen_emb_mat = _as_matrix(gen_embeddings, "gen_embeddings")
            trn_emb_mat = _as_matrix(train_embeddings, "train_embeddings")
    else:
        gen_emb_mat = _as_matrix(gen_embeddings, "gen_embeddings")
        trn_emb_mat = _as_matrix(train_embeddings, "train_embeddings")

    g_norm = gen_emb_mat / np.maximum(np.linalg.norm(gen_emb_mat, axis=1, keepdims=True), 1e-12)
    t_norm = trn_emb_mat / np.maximum(np.linalg.norm(trn_emb_mat, axis=1, keepdims=True), 1e-12)
    emb_sim_mat = np.clip(g_norm @ t_norm.T, 0.0, 1.0)

    if chroma_sim_mat is not None:
        combined = chroma_weight * chroma_sim_mat + (1.0 - chroma_weight) * emb_sim_mat
    else:
        combined = emb_sim_mat

    nn_indices = np.argmax(combined, axis=1)
    nn_scores = combined[np.arange(combined.shape[0]), nn_indices]
    per_sample_nn = [
        {
            "gen_index": int(i),
            "nearest_train_index": int(nn_indices[i]),
            "similarity": float(round(float(nn_scores[i]), 6)),
            "chroma_similarity": float(round(float(chroma_sim_mat[i, nn_indices[i]]), 6))
            if chroma_sim_mat is not None else None,
            "embedding_similarity": float(round(float(emb_sim_mat[i, nn_indices[i]]), 6)),
        }
        for i in range(combined.shape[0])
    ]
    vendi = compute_vendi_score(gen_emb_mat)
    max_mem = float(nn_scores.max())
    mean_mem = float(nn_scores.mean())
    n_gen = gen_emb_mat.shape[0]
    diversity_collapse = bool(n_gen >= 3 and (vendi / float(n_gen)) < diversity_collapse_ratio)
    return {
        "max_memorization": float(round(max_mem, 6)),
        "mean_memorization": float(round(mean_mem, 6)),
        "vendi_score": float(round(vendi, 6)),
        "normalized_vendi": float(round(vendi / float(max(1, n_gen)), 6)),
        "memorization_alert": bool(max_mem >= memorization_alert_threshold),
        "diversity_collapse_alert": diversity_collapse,
        "per_sample_nn": per_sample_nn,
    }


class GeneralizationCheckpointTracker:
    """Track Style Fidelity vs Track Memorization to select ``best_generalization`` before overfitting."""

    def __init__(self, *, memorization_lambda: float = 0.75):
        if not math.isfinite(memorization_lambda) or memorization_lambda < 0.0:
            raise ConfigError("memorization_lambda must be finite and non-negative")
        self.memorization_lambda = float(memorization_lambda)
        self.points: list[dict[str, object]] = []
        self.best_generalization: dict[str, object] | None = None

    def record(
        self,
        step: int,
        *,
        style_fidelity: float,
        memorization_score: float,
        vendi_score: float | None = None,
        checkpoint_path: str | None = None,
    ) -> dict[str, object]:
        gen_score = float(style_fidelity) - self.memorization_lambda * float(memorization_score)
        entry: dict[str, object] = {
            "step": int(step),
            "style_fidelity": float(round(style_fidelity, 6)),
            "memorization_score": float(round(memorization_score, 6)),
            "vendi_score": float(round(vendi_score, 6)) if vendi_score is not None else None,
            "generalization_score": float(round(gen_score, 6)),
            "checkpoint_path": checkpoint_path,
        }
        self.points.append(entry)
        if self.best_generalization is None or gen_score > float(self.best_generalization["generalization_score"]):
            self.best_generalization = dict(entry)
        return entry

    def to_dict(self) -> dict[str, object]:
        return {
            "memorization_lambda": self.memorization_lambda,
            "best_generalization": self.best_generalization,
            "points": list(self.points),
        }
