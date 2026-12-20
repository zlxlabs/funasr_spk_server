"""Qwen3 模型下载脚本的离线 producer 夹具测试。"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "download_qwen3_models.sh"


_CURL_FIXTURE = r'''#!/bin/bash
set -eu
out=""
prev=""
for arg in "$@"; do
  if [[ "$prev" == "-o" ]]; then out="$arg"; fi
  prev="$arg"
done
url="${!#}"
printf '%s\n' "$url" >> "$CURL_LOG"
case "$url" in
  *.tar.bz2) printf tarball > "$out" ;;
  *qwen3_asr_encoder_frontend*) truncate -s 24063978 "$out" ;;
  *qwen3_asr_encoder_backend*) truncate -s 611276553 "$out" ;;
  *qwen3_asr_llm*) truncate -s 1471800896 "$out" ;;
  */model.onnx) truncate -s 5992913 "$out" ;;
  */model.int8.onnx) truncate -s 1540506 "$out" ;;
  *ctc_forced_aligner*) truncate -s 100000001 "$out" ;;
  *) truncate -s 1 "$out" ;;
esac
'''


def _run(tmp_path: Path, *, tar_fails: bool = False) -> subprocess.CompletedProcess[str]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl = bindir / "curl"
    curl.write_text(_CURL_FIXTURE)
    curl.chmod(0o755)
    tar = bindir / "tar"
    if tar_fails:
        tar.write_text("#!/bin/bash\nexit 17\n")
    else:
        tar.write_text(
            "#!/bin/bash\n"
            "while (($#)); do [[ $1 == -C ]] && dest=$2; shift; done\n"
            "mkdir -p \"$dest\"\ntruncate -s 38000000 \"$dest/embedding.onnx\"\n"
        )
    tar.chmod(0o755)
    log = tmp_path / "curl.log"
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}",
               QWEN3_MODELS_DIR=str(tmp_path / "models"), CURL_LOG=str(log),
               WORD_ALIGN_URL="https://fixture/ctc_forced_aligner")
    return subprocess.run(
        ["bash", str(SCRIPT), "--from-url"], cwd=ROOT, env=env,
        text=True, capture_output=True, timeout=30,
    )


def test_default_nemo_url_and_successful_fixture(tmp_path):
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "models/sherpa/nemo-titanet-small/embedding.onnx").stat().st_size == 38000000
    assert "sherpa-onnx-nemo-speaker-models-titanet-small-en-NN.tar.bz2" in (
        tmp_path / "curl.log"
    ).read_text()


def test_incomplete_home_word_align_cache_is_rejected(tmp_path):
    home = tmp_path / "home"
    cache = home / "ctc_forced_aligner/model.onnx"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"incomplete")
    env = dict(os.environ, HOME=str(home), QWEN3_MODELS_DIR=str(tmp_path / "models"),
               PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl = bindir / "curl"
    curl.write_text("#!/bin/bash\nexit 99\n")
    curl.chmod(0o755)

    result = subprocess.run(
        ["bash", str(SCRIPT), "--word-align"], cwd=ROOT, env=env,
        text=True, capture_output=True, timeout=30,
    )
    assert result.returncode != 0
    assert "缓存不完整或过小" in result.stderr
    assert not (tmp_path / "models/ctc_forced_aligner/model.onnx").exists()


def test_tar_failure_is_nonzero_without_false_success_message(tmp_path):
    result = _run(tmp_path, tar_fails=True)
    assert result.returncode != 0
    assert "NeMo tar 解压失败" in result.stderr
    assert "解压完成" not in result.stdout
