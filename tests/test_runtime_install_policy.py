from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def test_wheel_install_policy_matches_source_install_policy():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = tomllib.loads((root / "environments/runtime-uv.toml").read_text(encoding="utf-8"))
    assert wheel == project["tool"]["uv"]
