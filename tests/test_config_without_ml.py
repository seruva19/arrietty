from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys


def test_configuration_validation_does_not_import_model_runtimes():
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys
from pathlib import Path

class RejectModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'diffusers', 'peft'}:
            raise AssertionError(f'Configuration imported model runtime: {fullname}')

sys.meta_path.insert(0, RejectModelImports())
from arrietty.config import load_run_config
config = load_run_config(Path(sys.argv[1]))
assert config.trainer.backend == 'musicgen'
assert 'torch' not in sys.modules
"""
    env = os.environ.copy()
    if env.get("ARRIETTY_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(root / "src"), env.get("PYTHONPATH")])
        )
    subprocess.run(
        [sys.executable, "-c", script, str(root / "configs/musicgen/example.yaml")],
        check=True, cwd=root,
        env=env,
    )
