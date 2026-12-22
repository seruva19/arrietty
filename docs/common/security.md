# Security and local deployment

Arrietty's web server is a local application, not a hardened multi-user service.
Its API can read project-scoped files, download model assets, and control local
training processes.

- **Per-session access token (Jupyter-style):** `arrietty serve` generates a random 256-bit access token on every launch (or uses `--token` / `ARRIETTY_SERVER_TOKEN`) and prints a tokenized URL (`http://127.0.0.1:8765/?token=...`). Opening that URL sets an `HttpOnly; SameSite=Lax` session cookie and redirects to a clean URL without the token; API clients may also pass `Authorization: Bearer <token>` or `X-Arrietty-Token: <token>`. `--no-token` is strictly an explicit single-user loopback opt-out and is refused when container bridge mode is enabled.
- **Loopback and request-boundary guards:** Keep the default loopback binding (`127.0.0.1`). `LocalOnlyMiddleware` validates loopback peers and `Host` headers (against DNS rebinding), rejects cross-origin `Sec-Fetch-Site` / `Origin` requests on `/api/*`, mutating endpoints, and WebSockets, and sets `X-Frame-Options: DENY`, `Content-Security-Policy: frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`. Output paths are restricted to the project root unless `arrietty serve --allow-external-output` is passed explicitly. Note that project path containment rejects symlink escapes outside the project boundary (so avoid symlinking `projects/` subdirectories to external targets without configuring paths explicitly).
- **Docker bridge, shared machines, and tunnels:** The Docker image runs as non-root `USER arrietty` (`uid 10001`) and defaults to `127.0.0.1`; container bridge mode (`ARRIETTY_ALLOW_CONTAINER_BRIDGE=1` with `--host 0.0.0.0`, optional `ARRIETTY_BRIDGE_PEERS` allowlist) is strictly opt-in, logs a startup warning, requires token authentication, and **must** only be published on host loopback (`-p 127.0.0.1:8765:8765`, never `-p 8765:8765`). On shared multi-user GPU hosts or behind local reverse proxies / tunnels (`ngrok`, `cloudflared`, VS Code port-forward), keep the access token private and never disable token auth.
- Do not expose the server directly to a LAN, the public internet, or an
  untrusted reverse proxy.
- For remote access, provide authentication, TLS, network allowlists, and
  process and filesystem isolation outside Arrietty.
- Treat imported workflows, manifests, checkpoint paths, source checkouts, and
  model files as untrusted inputs.
- Isolated backend worker subprocesses launch with sanitized Python environment
  variables (`PYTHONNOUSERSITE=1`; host `PYTHONPATH`, `PYTHONHOME`,
  `PYTHONSTARTUP`, and `PYTHONUSERBASE` are stripped).
- Model code execution (`trust_remote_code`) is disabled for stock Transformers
  loaders (such as `MusicGen`, `AudioLDM`, and native `Qwen2_5Omni` /
  `Qwen3OmniMoe` when stock classes are available). Backends that require custom
  upstream modeling code fetch that checkpoint code during explicit asset
  preparation and then load strictly from the local checkpoint directory
  (`local_files_only=True`) during training or generation; note that
  `trust_remote_code=True` still executes Python files inside that local
  checkpoint directory, and built-in SHA-256 Python-file allowlists apply only
  to specific pinned loaders. Backend pages identify these boundaries.
- Copyleft upstream integrations (such as GPL-3.0 `YourMT3+`, `Seed-VC`, and
  `YingMusic-Singer-Plus`, AGPL-3.0 `So-VITS-SVC`, LGPL-2.1 `FluidSynth`, and
  optional AGPL Essentia plugins gated behind `allow_agpl_plugins`) run across
  isolated environment/subprocess boundaries or explicit opt-in gates rather
  than importing copyleft code into the core Arrietty process. See
  [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) for per-backend
  license details.
- PyTorch checkpoints default to tensor-only loading (`weights_only=True`) or
  verified conversion boundaries, except for specific legacy upstream checkpoint
  formats that require `weights_only=False` at runtime (`Make-An-Audio-2` and
  `MelodyFlow` unless `ARRIETTY_ALLOW_LEGACY_PICKLE=0` is set, plus `FUTGA`
  BEATs and `BLAP` checkpoints). Only load those checkpoints from trusted
  sources.
- Store access tokens in the environment or an external secret store. Do not
  put credentials in workflows, manifests, logs, or commits.

Report vulnerabilities through the repository host's private vulnerability
reporting feature. If private reporting is unavailable, use a private contact listed on the [maintainer profile](https://github.com/seruva19) to request a secure channel. If none is listed, wait until private reporting is available. Do not open a public issue or post details in comments.

Model and dataset licenses, consent, copyright, and generated-output rights are
separate from software security. See [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) before use.
