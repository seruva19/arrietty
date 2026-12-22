# Contributing

Run commands from the repository root. Keep changes focused, describe behavior in the pull request, and add or update relevant tests. Keep the root README focused on users; development guidance belongs here.

## CPU checks

For an Ubuntu/Python 3.10 CPU environment, follow [CI's setup](workflows/ci.yml): install FFmpeg, use the pinned CPU `torch`, `torchvision`, `torchaudio`, and `torchcodec` wheels, and apply the same constraints when installing test dependencies. An unconstrained `.[test]` install does not enforce that CPU tuple.

```sh
python -m pytest tests/ -q
python -m ruff check .
python scripts/validate_workflows.py
```

## Frontend

For frontend changes, CI uses Node.js 22:

```sh
npm ci
npm run check
npm run licenses:frontend -- --check
npm run test:ui
npm run build
```

## Generated documentation

Edit the generator, templates, or underlying source rather than only the generated pages. The full generator covers the root `README.md`, the backend index `docs/backends/README.md`, the single common node page `docs/common/nodes.md`, and `docs/backends/<backend>/README.md` and `docs/backends/<backend>/nodes.md` for each backend:

```sh
python scripts/generate_backend_docs.py
python scripts/generate_backend_docs.py --check
python scripts/generate_third_party_notices.py --check
```

To generate or check one backend's setup and node pages only, not the common page, replace `BACKEND` with its ID:

```sh
python scripts/generate_backend_docs.py --backend BACKEND
python scripts/generate_backend_docs.py --backend BACKEND --check
```
