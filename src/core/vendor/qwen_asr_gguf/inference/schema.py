# coding=utf-8
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class DecodeResult:
    """LLM 解码内核输出标准化"""
    text: str = ""           # 包含前缀的完整文本
    new_text: str = ""       # 本次增量生成的文本
    stable_tokens: List[int] = field(default_factory=list)
    t_prefill: float = 0.0   # 预填充耗时 (ms)
    t_generate: float = 0.0  # 生成耗时 (ms)
    n_prefill: int = 0       # 预填充 token 数
    n_generate: int = 0      # 生成 token 数
    is_aborted: bool = False # 是否因重复或其他原因熔断中断

@dataclass(frozen=True)
class ForcedAlignItem:
    """单个词/字符的对齐结果"""
    text: str
    start_time: float        # 单位：秒
    end_time: float          # 单位：秒

@dataclass
class ForcedAlignResult:
    """对齐结果标准化集合 (官方结构化输出格式)"""
    items: List[ForcedAlignItem]
    performance: Optional[dict] = None

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> ForcedAlignItem:
        return self.items[idx]

@dataclass
class AlignerConfig:
    """对齐引擎配置"""
    model_dir: str
    # 拆分为 Frontend 和 Backend
    encoder_frontend_fn: str = "qwen3_aligner_encoder_frontend.int4.onnx"
    encoder_backend_fn: str = "qwen3_aligner_encoder_backend.int4.onnx"
    
    llm_fn: str = "qwen3_aligner_llm.q4_k.gguf" 
    onnx_provider: str = 'CPU'  # CPU, CUDA, DML, TensorRT
    llm_use_gpu: bool = True
    n_ctx: int = 2048       # 对于 Aligner Decoder，每秒音频+文字，约占 30 个 token
    dml_pad_to: int = 40 # Encoder 填充时长

@dataclass
class ASREngineConfig:
    """ASR 识别引擎配置"""
    model_dir: str
    encoder_frontend_fn: str = "qwen3_asr_encoder_frontend.int4.onnx"
    encoder_backend_fn: str = "qwen3_asr_encoder_backend.int4.onnx"
    llm_fn: str = "qwen3_asr_llm.q4_k.gguf"

    onnx_provider: str = 'CPU'  # CPU, CUDA, DML, TensorRT
    llm_use_gpu: bool = True
    dml_pad_to: int = 40        # 使用 DirectML 加速 onnx 时，Encoder 填充时长
    n_ctx: int = 2048           # 对于 ASR Decoder，每秒音频+文字，约占 20 个 token
    chunk_size: float = 40.0    # 每个片段 40s，对应 800 个 token
    memory_num: int = 1         # 记忆一个片段，转录一个片段，对应 1600 个 token
    verbose: bool = True
    # Keep accepting legacy constructor arguments; the engine rejects enabling the retired aligner.
    enable_aligner: bool = False
    align_config: Optional[AlignerConfig] = None
    # 治理 (上层 Qwen3Config D4): COREML_ANE_FULL backend mlpackage compute_units, 老 env
    # FUNASR_QWEN3_BACKEND_MLPACKAGE_UNITS 提升为参数
    backend_mlpackage_units: str = "CPU_AND_NE"
    # 治理: encoder 打印 mel/fe/be 耗时, 老 env FUNASR_QWEN3_ENCODER_TIMING 提升为参数
    encoder_timing_enabled: bool = False

    def __post_init__(self):
        # 如果没有显式设置 Encoder 填充时长，则默认与 LLM 分段识别时长对齐
        if self.dml_pad_to is None:
            object.__setattr__(self, 'pad_to', int(self.chunk_size))

@dataclass
class TranscribeResult:
    """ASR 转录结果 (含可选的对齐信息)"""
    text: str
    alignment: Optional[ForcedAlignResult] = None
    performance: Optional[dict] = None
    chunks: List["ASRChunk"] = field(default_factory=list)


@dataclass(frozen=True)
class ASRChunk:
    """ASR 内部分片文本及其音频时间窗.

    这不是 forced alignment。它只表示 Qwen3-ASR 内部 40s chunk 的
    粗粒度时间边界, 用于长音频场景下比整窗线性切字更稳地合并
    diarization turn。
    """
    index: int
    text: str
    start_time: float
    end_time: float
