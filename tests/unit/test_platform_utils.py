import os

import src.utils.platform_utils as platform_utils


def test_setup_platform_env_detects_arm64_apple_silicon(monkeypatch):
    monkeypatch.setattr(
        platform_utils,
        "get_platform_info",
        lambda: {
            "is_macos": True,
            "is_linux": False,
            "is_windows": False,
            "is_docker": False,
            "machine": "arm64",
        },
    )
    monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    platform_utils.setup_platform_specific_env()

    assert os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.0"
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_platform_utils_no_longer_exports_dead_platform_config_helper():
    assert not hasattr(platform_utils, "get_platform_specific_config")
