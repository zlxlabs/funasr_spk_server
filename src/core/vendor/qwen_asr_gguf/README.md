# qwen_asr_gguf (vendored)

本目录是从 **[HaujetZhao/CapsWriter-Offline](https://github.com/HaujetZhao/CapsWriter-Offline)**
集成进来的 GGUF/ONNX 混合 ASR 引擎源码（ONNX Runtime / CoreML encoder + llama.cpp GGUF decoder）。

- **上游许可证**:MIT(见本目录 `LICENSE`,版权归 Haujet Zhao)
- **保留范围**：`inference/` 为 GGUF 转写，依赖环境安装的 `gguf` 包读取模型；`export/qwen3_asr_custom/` 供 CoreML 导出实验使用。
- 服务词级时间戳由 `src/core/qwen3/word_align.py` 提供，不用旧 vendor aligner。历史 `spikes/qwen3_word_timestamp` 的 PoC-A 如需复现，请使用 `537b25a1` 的代码与对应模型。
- 主项目对 vendor 的适配(如复用 logger)见 `src/core/vendor/__init__.py`

依据 MIT 许可证,本目录保留了上游的版权与许可声明。主项目整体许可证见仓库根
`LICENSE`,第三方依赖与模型权重许可清单见根 `THIRD_PARTY_NOTICES.md`。
