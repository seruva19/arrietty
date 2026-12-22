import hmac
import os
import shutil
import stat
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, get_token
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from arrietty.api_config_files import list_config_payloads, load_project_config, trusted_config_path
from arrietty.api_errors import error_response
from arrietty.backend_environments import (
    METADATA_NAME,
    _backend_install_lock,
    _validate_no_reparse_directories,
    backend_environment,
    default_environment_root,
)
from arrietty.backend_preparation import ensure_backend_environment
from arrietty.backend_model_cards import backend_model_card
from arrietty.checkpoints import auto_download_supported, download_required_checkpoints
from arrietty.server_security import validate_config_output_scope
from arrietty.config_base import ConfigError
from arrietty.contracts import ProjectPaths
from arrietty.model_backends.registry import all_backend_ids
from arrietty.studio_preflight import evaluate_studio_preflight, redact_secret_text
from arrietty.upstream_prepare import prepare_pinned_upstream, resolve_upstream_pin


_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_JOBS: dict[str, dict[str, Any]] = {}
_ACTIVE_DOWNLOAD_KEYS: dict[tuple[str, str, str], str] = {}
_DOWNLOAD_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="arrietty-dl")
_MAX_DOWNLOAD_JOBS = 64


def _is_reparse_or_symlink(path: Path) -> bool:
    """Return True if ``path`` is a symlink, Windows junction, or any reparse point."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            if isjunction(path):
                return True
        except OSError:
            return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if getattr(st, "st_file_attributes", 0) & reparse_flag:
        return True
    return stat.S_ISLNK(st.st_mode)


def _is_recognized_environment_dir(path: Path) -> bool:
    meta = path / METADATA_NAME
    return meta.is_file() and not _is_reparse_or_symlink(meta)


def _environment_bytes(root: Path) -> int:
    size = 0
    if not root.exists() or _is_reparse_or_symlink(root):
        return 0
    for directory, subdirectories, files in os.walk(root):
        dir_path = Path(directory)
        subdirectories[:] = [
            name for name in subdirectories
            if not _is_reparse_or_symlink(dir_path / name)
            and (dir_path / name).resolve() == dir_path / name
        ]
        for name in files:
            path = dir_path / name
            try:
                if not _is_reparse_or_symlink(path) and path.is_file():
                    size += path.stat().st_size
            except FileNotFoundError:
                continue
    return size


def _hf_hub_cache_root() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_safe_single_segment(name: str) -> bool:
    if not name or name in {".", ".."}:
        return False
    return "/" not in name and "\\" not in name and Path(name).name == name


def _collect_environment_summary() -> dict[str, Any]:
    env_root = default_environment_root()
    volume = next((path for path in (env_root, *env_root.parents) if path.is_dir()), Path.cwd())
    disk = shutil.disk_usage(volume)

    environments: list[dict[str, Any]] = []
    if env_root.is_dir():
        for entry in sorted(env_root.iterdir()):
            if (
                not entry.is_dir()
                or _is_reparse_or_symlink(entry)
                or entry.name.startswith(".")
                or not _is_recognized_environment_dir(entry)
            ):
                continue
            size = _environment_bytes(entry)
            environments.append({
                "name": entry.name,
                "bytes": size,
                "path": str(entry),
            })
    environments.sort(key=lambda item: (-item["bytes"], item["name"]))

    hf_root = _hf_hub_cache_root()
    weight_caches: list[dict[str, Any]] = []
    if hf_root.is_dir():
        for entry in sorted(hf_root.iterdir()):
            if not entry.is_dir() or _is_reparse_or_symlink(entry) or not entry.name.startswith("models--"):
                continue
            size = _environment_bytes(entry)
            repo_id = entry.name[len("models--"):].replace("--", "/", 1)
            weight_caches.append({
                "name": entry.name,
                "repo_id": repo_id,
                "bytes": size,
                "path": str(entry),
            })
    weight_caches.sort(key=lambda item: (-item["bytes"], item["name"]))

    return {
        "disk_free_bytes": disk.free,
        "disk_total_bytes": disk.total,
        "hf_token_present": bool(get_token()),
        "env_root": str(env_root),
        "hf_cache_root": str(hf_root),
        "total_env_bytes": sum(item["bytes"] for item in environments),
        "total_cache_bytes": sum(item["bytes"] for item in weight_caches),
        "environments": environments,
        "weight_caches": weight_caches,
    }


def _primary_hf_repo_for_backend(backend: str) -> str | None:
    try:
        card = backend_model_card(backend)
    except Exception:
        return None
    prefix = "https://huggingface.co/"
    for section in (card.get("weights"), card.get("source")):
        if not isinstance(section, dict):
            continue
        for value in section.values():
            if not isinstance(value, list):
                continue
            for item in value:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "")
                if url.startswith(prefix):
                    tail = url[len(prefix):].strip("/")
                    parts = tail.split("/")
                    if len(parts) >= 2 and parts[0] not in {"datasets", "spaces"}:
                        return f"{parts[0]}/{parts[1]}"
    return None


def _verify_hf_token(backend: str | None = None) -> dict[str, Any]:
    token = get_token()
    result: dict[str, Any] = {
        "present": bool(token),
        "valid": False,
        "username": None,
        "error": None,
        "backend": backend,
        "repo_id": None,
        "gated_access": None,
    }
    if not token:
        result["error"] = "No Hugging Face token configured (set HF_TOKEN or run huggingface-cli login)."
        return result
    api = HfApi(token=token)
    try:
        info = api.whoami()
        result["valid"] = True
        result["username"] = str(info.get("name") or info.get("fullname") or "authenticated")
    except Exception as exc:
        result["error"] = redact_secret_text(f"Token validation failed: {exc}", token)
        return result

    if backend:
        repo_id = _primary_hf_repo_for_backend(backend)
        result["repo_id"] = repo_id
        if repo_id:
            try:
                auth_check = getattr(api, "auth_check", None)
                if callable(auth_check):
                    auth_check(repo_id=repo_id)
                else:
                    api.model_info(repo_id=repo_id)
                result["gated_access"] = "granted"
            except (GatedRepoError, RepositoryNotFoundError) as exc:
                result["gated_access"] = "denied"
                result["error"] = redact_secret_text(f"Access denied for {repo_id}: {exc}", token)
            except HfHubHTTPError as exc:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code in {401, 403, 404}:
                    result["gated_access"] = "denied"
                    result["error"] = redact_secret_text(f"Access denied for {repo_id}: {exc}", token)
                else:
                    result["gated_access"] = "error"
                    result["error"] = redact_secret_text(
                        f"Connectivity error while checking {repo_id}: {exc}", token
                    )
            except Exception as exc:
                result["gated_access"] = "error"
                result["error"] = redact_secret_text(f"Access check for {repo_id} failed: {exc}", token)
    return result


def build_studio_environment_routes(
    paths: ProjectPaths,
    *,
    allow_external_output: bool = False,
) -> list[Route]:
    async def summary(_: Request) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(_collect_environment_summary))

    async def verify_hf_token(request: Request) -> JSONResponse:
        backend = request.query_params.get("backend") or None
        if backend is not None and backend not in all_backend_ids():
            return error_response(404, "unknown_backend", "Choose a catalog backend.")
        return JSONResponse(await run_in_threadpool(_verify_hf_token, backend))

    async def start_weight_download(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        config_path_raw = payload.get("config_path")
        backend = payload.get("backend")
        if not config_path_raw and backend:
            if backend not in all_backend_ids():
                return error_response(404, "unknown_backend", "Choose a catalog backend.")
            configs = list_config_payloads(paths, backend=str(backend))
            if not configs:
                return error_response(404, "no_config", f"No configuration file found for backend '{backend}'.")
            config_path_raw = configs[0]["path"]
        if not config_path_raw or not isinstance(config_path_raw, str):
            return error_response(400, "invalid_request", "Provide config_path or backend.")

        try:
            resolved_cfg = trusted_config_path(config_path_raw, paths)
        except ValueError as exc:
            return error_response(400, "invalid_request", str(exc))
        if not resolved_cfg.is_file():
            return error_response(404, "not_found", f"Configuration file not found: {config_path_raw}")

        try:
            config = load_project_config(resolved_cfg, paths)
            validate_config_output_scope(
                config,
                paths.root,
                allow_external=allow_external_output,
                include_checkpoint_download=True,
            )
        except (OSError, ValueError) as exc:
            return error_response(400, "invalid_request", str(exc))

        if backend is not None and str(backend) != config.trainer.backend:
            return error_response(
                400,
                "backend_mismatch",
                f"Requested backend '{backend}' does not match config backend '{config.trainer.backend}'.",
            )
        if not auto_download_supported(config.trainer.backend):
            return error_response(
                400,
                "auto_download_unsupported",
                f"Automatic weight pre-download is not supported for backend '{config.trainer.backend}'.",
            )

        dedup_key = (
            config.trainer.backend,
            str(config.trainer.checkpoints_dir.resolve()),
            str(config.trainer.model_variant),
        )
        with _DOWNLOAD_LOCK:
            existing_id = _ACTIVE_DOWNLOAD_KEYS.get(dedup_key)
            if existing_id is not None:
                existing_job = _DOWNLOAD_JOBS.get(existing_id)
                if existing_job is not None and existing_job.get("status") == "running":
                    return JSONResponse(dict(existing_job), status_code=202)
                _ACTIVE_DOWNLOAD_KEYS.pop(dedup_key, None)

            if len(_DOWNLOAD_JOBS) >= _MAX_DOWNLOAD_JOBS:
                terminal_key = next(
                    (
                        key
                        for key, entry in _DOWNLOAD_JOBS.items()
                        if entry.get("status") in {"completed", "failed"}
                    ),
                    None,
                )
                if terminal_key is None:
                    return error_response(
                        429,
                        "download_queue_full",
                        f"Too many active weight download jobs (limit {_MAX_DOWNLOAD_JOBS}). Wait for an existing download to finish.",
                    )
                _DOWNLOAD_JOBS.pop(terminal_key, None)

            job_id = uuid.uuid4().hex[:12]
            job: dict[str, Any] = {
                "job_id": job_id,
                "status": "running",
                "backend": config.trainer.backend,
                "variant": config.trainer.model_variant,
                "config_path": str(config_path_raw),
                "progress_pct": 10,
                "message": f"Downloading checkpoints for {config.trainer.backend}…",
                "result": None,
                "error": None,
            }
            _DOWNLOAD_JOBS[job_id] = job
            _ACTIVE_DOWNLOAD_KEYS[dedup_key] = job_id

        def _worker() -> None:
            try:
                result = download_required_checkpoints(
                    config.trainer.checkpoints_dir,
                    config.trainer.model_variant,
                    backend=config.trainer.backend,
                    config=config,
                )
                with _DOWNLOAD_LOCK:
                    job["status"] = "completed"
                    job["progress_pct"] = 100
                    job["message"] = f"Weights ready for {config.trainer.backend}."
                    job["result"] = result
            except Exception as exc:
                try:
                    active_token = get_token()
                except Exception:
                    active_token = None
                with _DOWNLOAD_LOCK:
                    job["status"] = "failed"
                    job["progress_pct"] = 100
                    job["message"] = "Weight download failed."
                    job["error"] = redact_secret_text(str(exc), active_token)
            finally:
                with _DOWNLOAD_LOCK:
                    if _ACTIVE_DOWNLOAD_KEYS.get(dedup_key) == job_id:
                        _ACTIVE_DOWNLOAD_KEYS.pop(dedup_key, None)

        _DOWNLOAD_EXECUTOR.submit(_worker)
        return JSONResponse(dict(job), status_code=202)

    def weight_download_status(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        with _DOWNLOAD_LOCK:
            job = _DOWNLOAD_JOBS.get(job_id)
            if job is None:
                return error_response(404, "not_found", "Weight download job not found.")
            return JSONResponse(dict(job))

    async def clean_cache(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        target_type = str(payload.get("target_type") or "")
        target_name = str(payload.get("target_name") or "")
        if target_type not in {"env", "hf_cache"} or not _is_safe_single_segment(target_name):
            return error_response(400, "invalid_request", "Provide a valid target_type ('env' or 'hf_cache') and target_name.")
        if target_type == "hf_cache" and not target_name.startswith("models--"):
            return error_response(400, "invalid_request", "Only Hugging Face model cache directories ('models--*') may be cleaned.")
        if target_type == "env" and target_name.startswith("."):
            return error_response(400, "invalid_request", "Hidden environment entries may not be cleaned.")

        base_root = default_environment_root() if target_type == "env" else _hf_hub_cache_root()
        raw_target = base_root / target_name

        def _validate_target() -> tuple[int, str, str] | None:
            if not base_root.is_dir():
                return (404, "not_found", f"Cache target not found: {target_name}")
            if _is_reparse_or_symlink(raw_target):
                return (400, "invalid_request", "Refusing to remove symlink or reparse-point cache target.")
            if not raw_target.exists() or not raw_target.is_dir():
                return (404, "not_found", f"Cache target not found: {target_name}")
            resolved_base = base_root.resolve(strict=True)
            resolved_target = raw_target.resolve(strict=True)
            if resolved_target.parent != resolved_base or resolved_target.name != target_name:
                return (400, "invalid_request", "Target path escapes the allowed cache directory.")
            if target_type == "env" and not _is_recognized_environment_dir(raw_target):
                return (400, "invalid_request", f"Directory '{target_name}' is not a recognized Arrietty backend environment.")
            return None

        initial_error = _validate_target()
        if initial_error is not None:
            return error_response(*initial_error)

        def _remove() -> int:
            lock_ctx = _backend_install_lock(base_root, target_name) if target_type == "env" else nullcontext()
            with lock_ctx:
                recheck_error = _validate_target()
                if recheck_error is not None:
                    raise PermissionError(recheck_error[2])
                _validate_no_reparse_directories(raw_target)
                freed = _environment_bytes(raw_target)
                shutil.rmtree(raw_target)
                return freed

        try:
            freed_bytes = await run_in_threadpool(_remove)
        except (OSError, RuntimeError) as exc:
            return error_response(409, "clean_failed", f"Could not remove cache target: {exc}")
        return JSONResponse({
            "deleted": True,
            "target_type": target_type,
            "target_name": target_name,
            "freed_bytes": freed_bytes,
        })

    def status(request: Request):
        backend = request.path_params["backend"]
        if backend not in all_backend_ids():
            return error_response(404, "unknown_backend", "Choose a catalog backend.")
        root = default_environment_root()
        volume = next(path for path in (root, *root.parents) if path.is_dir())
        disk = shutil.disk_usage(volume)
        environment = backend_environment(backend, root=root)
        checks = [
            {"config": Path(row["path"]).name, "path": row["path"], "variant": row.get("model_variant"),
             "missing": row.get("missing_checkpoints"), "error": row.get("error")}
            for row in list_config_payloads(paths, backend=backend)
        ]
        return JSONResponse({
            "install_status": "installed" if environment and environment.valid else "invalid" if environment else "missing",
            "install_error": environment.error if environment else None,
            "environment_bytes": _environment_bytes(environment.root) if environment else 0,
            "disk_free_bytes": disk.free,
            "disk_total_bytes": disk.total,
            "hf_token_present": bool(get_token()),
            "weight_checks": checks,
        })

    def prepare(request: Request):
        backend = request.path_params["backend"]
        if backend not in all_backend_ids():
            return error_response(404, "unknown_backend", "Choose a catalog backend.")
        try:
            environment = ensure_backend_environment(backend, installer="uv")
        except (OSError, RuntimeError, ValueError):
            return error_response(409, "prepare_failed", "Could not prepare the backend environment.",
                                  "Check the uv installation and local backend requirements.")
        if not environment.valid:
            return error_response(409, "prepare_failed", "The backend environment failed validation.")
        return JSONResponse({"install_status": "installed"})

    async def studio_preflight(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")
        backend_id = payload.get("backend_id")
        graph = payload.get("graph")
        raw_vram = payload.get("vram_gb")
        vram_gb: float | None = None
        if raw_vram is not None:
            try:
                vram_gb = float(raw_vram)
            except (TypeError, ValueError):
                return error_response(400, "invalid_request", "vram_gb must be a number.")
        try:
            report = await run_in_threadpool(
                evaluate_studio_preflight,
                paths,
                graph=graph if isinstance(graph, dict) else None,
                backend_id=str(backend_id) if backend_id is not None else None,
                vram_gb=vram_gb,
            )
        except ConfigError as exc:
            return error_response(400, "invalid_request", str(exc))
        except Exception as exc:
            return error_response(500, "preflight_failed", f"Preflight evaluation failed: {exc}")
        return JSONResponse(report)

    async def studio_prepare_and_run(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return error_response(400, "invalid_request", "Expected JSON request body.")
        if not isinstance(payload, dict):
            return error_response(400, "invalid_request", "Expected JSON object.")

        hf_token_raw = payload.get("hf_token")
        hf_token = str(hf_token_raw).strip() if isinstance(hf_token_raw, str) and hf_token_raw.strip() else None

        if payload.get("confirmed") is not True:
            return error_response(
                400,
                "confirmation_required",
                "Explicit confirmation (confirmed=true) is required before preparing resources.",
            )

        supplied_digest = str(payload.get("plan_digest") or "").strip()
        if len(supplied_digest) != 64:
            return error_response(409, "stale_plan_digest", "Missing or invalid plan_digest; re-run preflight.")

        dry_run = bool(payload.get("dry_run", False))
        backend_id = payload.get("backend_id")
        graph = payload.get("graph")
        raw_vram = payload.get("vram_gb")
        vram_gb: float | None = None
        if raw_vram is not None:
            try:
                vram_gb = float(raw_vram)
            except (TypeError, ValueError):
                return error_response(400, "invalid_request", "vram_gb must be a number.")

        try:
            report = await run_in_threadpool(
                evaluate_studio_preflight,
                paths,
                graph=graph if isinstance(graph, dict) else None,
                backend_id=str(backend_id) if backend_id is not None else None,
                vram_gb=vram_gb,
            )
        except ConfigError as exc:
            return error_response(400, "invalid_request", redact_secret_text(str(exc), hf_token))
        except Exception as exc:
            return error_response(500, "preflight_failed", redact_secret_text(str(exc), hf_token))

        expected_digest = str(report["plan_digest"])
        if not hmac.compare_digest(expected_digest, supplied_digest):
            return error_response(
                409,
                "stale_plan_digest",
                "Preflight plan_digest is stale or does not match current project state; re-run preflight.",
            )

        resolved_backend = str(report["backend_id"])
        executed_steps: list[dict[str, Any]] = []

        def _execute() -> dict[str, Any]:
            upstream_info = report.get("upstream")
            pin = resolve_upstream_pin(resolved_backend)
            if pin is not None and (not upstream_info or not upstream_info.get("vendor_present")):
                vendor_rel = (
                    str(upstream_info.get("vendor_path"))
                    if isinstance(upstream_info, dict) and upstream_info.get("vendor_path")
                    else f"vendor/{resolved_backend}"
                )
                target_dir = paths.root / vendor_rel
                res = prepare_pinned_upstream(
                    resolved_backend,
                    target_dir,
                    project_root=paths.root,
                    confirmed=True,
                    dry_run=dry_run,
                )
                executed_steps.append(
                    {
                        "kind": "prepare_upstream",
                        "dry_run": res.dry_run,
                        "commit_sha": res.commit_sha,
                        "spdx_license": res.spdx_license,
                        "isolation_policy": res.isolation_policy,
                        "actions": list(res.actions),
                        "verified_head": res.verified_head,
                    }
                )

            env_info = report.get("environment") or {}
            if env_info.get("status") != "installed":
                if dry_run:
                    executed_steps.append(
                        {
                            "kind": "prepare_environment",
                            "dry_run": True,
                            "backend_id": resolved_backend,
                            "installer": env_info.get("installer") or "uv",
                            "profile": env_info.get("profile"),
                        }
                    )
                else:
                    env = ensure_backend_environment(resolved_backend, installer="uv")
                    if not env.valid:
                        raise RuntimeError(env.error or "Backend environment failed validation.")
                    executed_steps.append(
                        {
                            "kind": "prepare_environment",
                            "dry_run": False,
                            "backend_id": resolved_backend,
                            "install_status": "installed",
                        }
                    )

            return {
                "ok": True,
                "dry_run": dry_run,
                "backend_id": resolved_backend,
                "plan_digest": expected_digest,
                "status": report["status"],
                "hf_token_supplied": bool(hf_token),
                "steps": executed_steps,
            }

        try:
            result = await run_in_threadpool(_execute)
        except PermissionError as exc:
            return error_response(403, "permission_denied", redact_secret_text(str(exc), hf_token))
        except ConfigError as exc:
            return error_response(400, "invalid_request", redact_secret_text(str(exc), hf_token))
        except Exception as exc:
            return error_response(409, "prepare_failed", redact_secret_text(f"Preparation failed: {exc}", hf_token))

        return JSONResponse(result)

    return [
        Route("/api/studio/preflight", studio_preflight, methods=["POST"]),
        Route("/api/studio/prepare-and-run", studio_prepare_and_run, methods=["POST"]),
        Route("/api/environments/summary", summary, methods=["GET"]),
        Route("/api/environments/hf-token/verify", verify_hf_token, methods=["GET"]),
        Route("/api/environments/weights/download", start_weight_download, methods=["POST"]),
        Route("/api/environments/weights/download/{job_id:str}", weight_download_status, methods=["GET"]),
        Route("/api/environments/cache/clean", clean_cache, methods=["POST"]),
        Route("/api/environments/{backend:str}", status),
        Route("/api/environments/{backend:str}/prepare", prepare, methods=["POST"]),
    ]
