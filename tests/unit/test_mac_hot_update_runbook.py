"""Exercise the Mac hot-update preflight from the operator runbook."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("dotenv", "expected_engine"),
    [
        ("FUNASR_PROFILE=mac_prod\n", "qwen3"),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_DEFAULT_ENGINE=qwen3\nFUNASR_QWEN3_ASR_BACKEND=mlx\n", "qwen3"),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_DEFAULT_ENGINE=funasr\n", "funasr"),
        ("FUNASR_PROFILE=mac_dev\nFUNASR_DEFAULT_ENGINE=qwen3\n", None),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_PROFILE=mac_dev\n", None),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_DEFAULT_ENGINE=other\n", None),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_DEFAULT_ENGINE=qwen3=other\n", None),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_DEFAULT_ENGINE=funasr\nFUNASR_DEFAULT_ENGINE=qwen3\n", None),
        ("FUNASR_PROFILE=mac_prod\nFUNASR_QWEN3_ASR_BACKEND=gguf\n", None),
    ],
)
def test_mac_hot_update_config_gate(tmp_path, dotenv, expected_engine):
    runbook = Path(__file__).resolve().parents[2] / "docs/部署.md"
    hot_update = runbook.read_text(encoding="utf-8").split("### 日常更新\n", 1)[1]
    shell = hot_update.split("```bash\n", 1)[1].split("```", 1)[0]
    # Execute the published preflight without running git pull or touching PM2.
    preflight = shell.split("# 1) ", 1)[1].split("\n# 2) ", 1)[0].split("\n", 1)[1]
    (tmp_path / ".env").write_text(dotenv)
    python_path = tmp_path / "venv_qwen3_mlx/bin/python"
    python_path.parent.mkdir(parents=True)
    python_path.symlink_to(sys.executable)
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", preflight + '\nprintf "%s\\n" "${expected_engine-}"'],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if expected_engine is None:
        assert result.returncode != 0, result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected_engine
