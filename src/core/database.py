"""
数据库管理模块

PR1 变更：
- DatabaseManager 接受可选 db_path（提升可测性）
- transcription_cache 表新增 engine 列
- UNIQUE 约束从 file_hash 单列改为 (file_hash, engine)
- init_db 对旧 schema 自动迁移（加列 + 重建索引）
- get_cached_result / save_result 增加 engine 参数（默认 funasr 保持向后兼容）
"""
import asyncio
import aiosqlite
import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Optional, List
from pathlib import Path
from loguru import logger
from pydantic import ValidationError
from src.core.config import config
from src.models.schemas import TranscribeOptions, TranscriptionResult, TranscriptionSegment


# 数据库 schema 当前期望的引擎列默认值（迁移和旧调用兼容时使用）
DEFAULT_ENGINE = "funasr"


def build_qwen3_run_recipe(
    *,
    asr_backend: str = "gguf",
    diarize: bool = True,
    diarize_backend: Optional[str] = None,
    step_sec: float = 1.0,
    mlx_model_id: Optional[str] = None,
    mlx_revision: Optional[str] = None,
    mlx_quant_bits: Optional[int] = None,
    mlx_chunk_sec: Optional[float] = None,
    vllm_base_url: Optional[str] = None,
    vllm_model_id: Optional[str] = None,
    vllm_chunk_sec: Optional[float] = None,
    vllm_endpoint: Optional[str] = None,
) -> Optional[str]:
    """生成 qwen3 缓存的运行配方 ID (纯函数, 确定性) — Card A1 目标 3 / Card A2 扩展.

    默认旧路径 (asr_backend=="gguf" 且 diarize_backend 为 runtime 默认(None)
    且 step_sec==1.0) 返回 None — 缓存键保持裸 qwen3, 100% 兼容旧缓存。
    非默认配方 (显式 ort_cpu / asr_backend="mlx" / 非默认 step) 返回确定性
    `<asr_backend>-<sha256(摘要)[:12]>`。diarize_backend=None 语义: 未显式指定
    (即 runtime 推荐); diarize=False 时 diarize 参数不影响输出, 不纳入摘要。
    Card A2: asr_backend="mlx" 时模型/revision/量化/chunk 参数纳入摘要
    (MLX 输出分布随这些参数变化, 不同配置严禁互中); gguf 路径完全忽略这些参数。

    ⚠️ 成对不变式 (R2): mlx 的 revision 必须确定 —— 空 revision (None/空串/纯空白) 直接抛
    ValueError(QWEN3-MLX-REVISION-REQUIRED), 既不拼 `rev=None` 生成可复用键, 也不退回裸
    qwen3 (那会命中 GGUF 老缓存行)。配套闸门见 cache_allowed_for。
    """
    if asr_backend == "mlx":
        rev = (mlx_revision or "").strip()
        if not rev:
            raise ValueError(
                "QWEN3-MLX-REVISION-REQUIRED: MLX 缓存配方必须提供确定的不可变 revision"
            )

        # model/quant/chunk 为 None 也入摘要 (确定性): A1 旧调用不带这些参数时形态稳定
        def _fmt(value):
            return f"{value:g}" if isinstance(value, (int, float)) else str(value)

        summary = (
            f"asr=mlx model={mlx_model_id} rev={rev} "
            f"quant={mlx_quant_bits} chunk={_fmt(mlx_chunk_sec)}"
        )
        if diarize:
            summary += f" diarize_backend={diarize_backend or 'auto'} step={step_sec:g}"
        digest = hashlib.sha256(summary.encode("utf-8")).hexdigest()[:12]
        return f"mlx-{digest}"
    if asr_backend == "vllm":
        def _fmt_v(value):
            return f"{value:g}" if isinstance(value, (int, float)) else str(value)

        norm_url = (vllm_base_url or "").strip().rstrip("/")
        summary = (
            f"asr=vllm url={norm_url} model={vllm_model_id} chunk={_fmt_v(vllm_chunk_sec)} "
            f"endpoint={vllm_endpoint or 'chat'}"
        )
        if diarize:
            summary += f" diarize_backend={diarize_backend or 'auto'} step={step_sec:g}"
        digest = hashlib.sha256(summary.encode("utf-8")).hexdigest()[:12]
        return f"vllm-{digest}"
    if diarize:
        summary = (
            f"asr={asr_backend} diarize_backend={diarize_backend or 'auto'} "
            f"step={step_sec:g}"
        )
        is_default = asr_backend == "gguf" and diarize_backend is None and step_sec == 1.0
    else:
        summary = f"asr={asr_backend}"
        is_default = asr_backend == "gguf"
    if is_default:
        return None
    digest = hashlib.sha256(summary.encode("utf-8")).hexdigest()[:12]
    return f"{asr_backend}-{digest}"


def _qwen3_effective_run_recipe(options) -> Optional[str]:
    """解析当前有效配置对应的 run_recipe (仅 qwen3; 非 qwen3 免折维 → None)。

    Card A2: asr_backend 读 config.qwen3.asr_backend; mlx 时额外纳入模型 id /
    HF 缓存 revision (resolve_cached_mlx_revision, 无缓存 → None 也入摘要) /
    量化位宽 / chunk 秒; diarize_backend 用 FUNASR_QWEN3_DIARIZE_BACKEND 显式
    覆盖检测: 未设 → runtime 默认 (配方默认路径, 保裸 qwen3); 显式设置 → 非默认
    配方 (同配方共享缓存); step 读 config.qwen3.diarize_step_sec (Card A3, 缺属性
    回退 diarize_ort 现行常量)。
    """
    from src.core.runtime import _env_diarize_backend_override
    from src.core.qwen3.diarize_ort import PYANNOTE_STEP_SAMPLES

    q = config.qwen3
    # Card A3: step 读 diarize_step_sec 配置 (默认 1.0 保持裸 qwen3; 非 1.0 落 +run:)
    step_sec = float(getattr(q, "diarize_step_sec", PYANNOTE_STEP_SAMPLES / 16000))
    if getattr(q, "asr_backend", "gguf") == "mlx":
        from src.core.qwen3.asr_mlx import resolve_cached_mlx_revision

        return build_qwen3_run_recipe(
            asr_backend="mlx",
            diarize=options.diarize,
            diarize_backend=_env_diarize_backend_override(),
            step_sec=step_sec,
            mlx_model_id=q.mlx_model_id,
            mlx_revision=resolve_cached_mlx_revision(q.mlx_model_id),
            mlx_quant_bits=q.mlx_quant_bits,
            mlx_chunk_sec=q.mlx_chunk_sec,
        )
    if getattr(q, "asr_backend", "gguf") == "vllm":
        return build_qwen3_run_recipe(
            asr_backend="vllm",
            diarize=options.diarize,
            diarize_backend=_env_diarize_backend_override(),
            step_sec=step_sec,
            vllm_base_url=getattr(q, "vllm_base_url", "http://127.0.0.1:8000"),
            vllm_model_id=getattr(q, "vllm_model_id", "Qwen/Qwen3-ASR-1.7B"),
            vllm_chunk_sec=getattr(q, "vllm_chunk_sec", 30.0),
            vllm_endpoint=getattr(q, "vllm_endpoint", "chat"),
        )
    return build_qwen3_run_recipe(
        asr_backend="gguf",
        diarize=options.diarize,
        diarize_backend=_env_diarize_backend_override(),
        step_sec=step_sec,
    )


def compute_cache_engine(
    engine: str,
    *,
    word_align_enabled: bool,
    language: Optional[str],
    word_align_language: str,
    diarize: bool = True,
    output_format: str = "json",
    run_recipe: Optional[str] = None,
) -> str:
    """把 word_align / diarize / run 配方状态折进缓存用的 engine tag (D9 字符串折维).

    word_align 给 segment 加 words、diarize=false 抹 speaker、非默认 run 配方
    (MLX ASR / 显式 diarize backend / 非默认 step) 改变输出分布, 都是契约变化:
    不同形态的结果不能互相命中. 所以缓存 key (file_hash, engine) 的 engine 维
    按固定顺序折状态 (缺省不写):

    - qwen3                  (word_align 关 + diarize 开 + 默认配方, 老 key 不变)
    - qwen3+run:<recipe>     (非默认运行配方, Card A1 配方维; strict 隔离)
    - qwen3+wa:<lang>        (word_align 开; lang = per-request language strip 后
                              非空则用之, 否则 config word_align_language 兜底)
    - qwen3+nospk            (diarize 关)
    - qwen3+run:<r>+wa:<l>+nospk (顺序固定: run → wa → nospk)
    - 非 qwen3 → 原样 (funasr 免折维, D4: 存一行 diarized, serve 层按需投影)

    ⚠️ 决策 2A (2026-06-16): word_align 是 JSON-only (SRT 不挂词, transcribe :699 写死).
    SRT 请求即使 word_align=true, 产出的行实际无词, 故 **缓存维度有效 word_align =
    word_align_enabled AND output_format=='json'**: SRT 降回纯 tag (无 +wa), 避免无词行
    被未来 JSON +wa 请求误命中 (codex #5 同向). output_format 默认 json 向后兼容老调用.

    ⚠️ 触发条件写死: 折维维度 >3 时升级结构化 variant 列, 不再加字符串后缀.
    """
    if engine != "qwen3":
        return engine
    tag = engine
    if run_recipe:
        tag += f"+run:{run_recipe}"
    # 决策 2A: SRT 行无词, 缓存维度上强制视 word_align 为关
    effective_wa = word_align_enabled and output_format == "json"
    if effective_wa:
        # language 规范化 (T-D #8): strip() 后非空才生效, 否则 config 兜底
        lang = (language or "").strip() or word_align_language
        tag += f"+wa:{lang}"
    if not diarize:
        tag += "+nospk"
    return tag


def cache_params(engine: str, options, output_format: str = "json") -> str:
    """返回查询与写入共用的精确缓存标签。

    word_align、language、diarize 和 output_format 均从本次请求的 options 读取，
    保证缓存严格按 (file_hash, engine_tag) 隔离。
    """
    run_recipe = _qwen3_effective_run_recipe(options) if engine == "qwen3" else None
    return compute_cache_engine(
        engine,
        word_align_enabled=options.word_align,
        language=options.language,
        word_align_language=config.qwen3.word_align_language,
        diarize=options.diarize,
        output_format=output_format,
        run_recipe=run_recipe,
    )


def cache_params_for(task) -> str:
    """cache_params 的 TranscriptionTask 便捷入口。"""
    return cache_params(task.engine, task.options, task.output_format)


def cache_allowed_for(options: TranscribeOptions, engine: Optional[str] = None) -> bool:
    """有效 terms 不得命中或写入普通缓存；空 terms 保持旧缓存语义。

    Card A2 R2 成对不变式: MLX 配方必须绑定确定的不可变 revision 才能复用缓存。
    revision 不确定 (多 snapshot 无 refs/main / 非 snapshots 布局 / 尚未加载) 时
    读写同时跳过并告警 QWEN3-MLX-CACHE-BYPASSED-NO-REVISION —— 否则不同实际
    revision 的结果会共用同一个 `rev=None` 配方键互中。build_mlx_engine 真实加载
    并记录 _LOADED_MLX_REVISIONS 后自动恢复可缓存。

    engine 省略时取 config.transcription.default_engine (既有单参调用 100% 兼容);
    非 qwen3 引擎或 asr_backend="gguf" 时零额外开销直接放行。
    """
    if options.terms:
        return False
    effective = engine or config.transcription.default_engine
    if effective == "qwen3" and getattr(config.qwen3, "asr_backend", "gguf") == "mlx":
        from src.core.qwen3.asr_mlx import resolve_cached_mlx_revision

        if not (resolve_cached_mlx_revision(config.qwen3.mlx_model_id) or "").strip():
            logger.warning(
                "QWEN3-MLX-CACHE-BYPASSED-NO-REVISION: MLX revision 不确定, 读写缓存同时跳过 "
                f"(model={config.qwen3.mlx_model_id})"
            )
            return False
    return True


def cache_save_engine_for(task, has_words: bool) -> str:
    """写入用 cache tag — 决策 B (codex #5): 请求 word_align 但实际无词 (CUDA+CPU 都失败)
    时降 +wa 维, 存 base/其它维 tag, 避免无词结果 exact-hit 永久毒化该文件的 +wa 缓存.

    其它折维 (+nospk 等) 不受影响. 非 +wa 请求原样.
    """
    tag = cache_params_for(task)
    if not has_words and "+wa:" in tag:
        demoted = task.options.model_copy(update={"word_align": False})
        tag = cache_params(task.engine, demoted, task.output_format)
    return tag


def restore_funasr_timings(result: TranscriptionResult, raw_result) -> TranscriptionResult:
    """Decode canonical sentence timings before persistence or when reading legacy rows."""
    raw = raw_result[0] if isinstance(raw_result, list) and raw_result else raw_result
    sentences = raw.get("sentence_info") if isinstance(raw, dict) else None
    if not sentences:
        return result
    segments = []
    for sentence in sentences:
        text = sentence.get("text", "").strip()
        if text:
            speaker_id = sentence.get("spk", 0)
            segments.append(TranscriptionSegment(
                start_time=sentence.get("start", 0) / 1000,
                end_time=sentence.get("end", 0) / 1000,
                text=text,
                speaker=f"Speaker{speaker_id + 1}" if isinstance(speaker_id, int) else "Speaker1",
            ))
    return result.model_copy(update={"segments": segments, "speakers": sorted({s.speaker for s in segments})})


class DatabaseManager:
    """数据库管理器"""

    def __init__(self, db_path: Optional[str] = None):
        """
        Args:
            db_path: 可选的数据库文件路径。不传则使用 config.database.path（保持现有单例语义）。
                     传入路径用于测试隔离或多实例场景。
        """
        self.db_path = db_path if db_path is not None else config.database.path
        # 可观测性 (stats 三维度之一): 投影 serve 命中计数 (进程内, 不持久化)
        self.projected_serves = 0
        self._ensure_db_dir()

    def _ensure_db_dir(self):
        """确保数据库目录存在"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    async def init_db(self):
        """初始化数据库（含旧 schema 自动迁移）"""
        async with aiosqlite.connect(self.db_path) as db:
            # 1. 建基础表（已存在则跳过）
            #    注：fresh 创建时这里包含 engine 列；
            #    旧库（无 engine 列）后续会通过 ALTER 补齐。
            await db.execute("""
                CREATE TABLE IF NOT EXISTS transcription_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_hash TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    result TEXT NOT NULL,
                    raw_result TEXT,
                    duration REAL,
                    processing_time REAL,
                    engine TEXT NOT NULL DEFAULT 'funasr',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 2. 列升级（兼容旧库）
            cursor = await db.execute("PRAGMA table_info(transcription_cache)")
            columns = await cursor.fetchall()
            column_names = [col[1] for col in columns]

            if 'raw_result' not in column_names:
                await db.execute("ALTER TABLE transcription_cache ADD COLUMN raw_result TEXT")
                logger.info("数据库迁移：新增 raw_result 列")

            if 'duration' not in column_names:
                await db.execute("ALTER TABLE transcription_cache ADD COLUMN duration REAL")
                logger.info("数据库迁移：新增 duration 列")

            if 'processing_time' not in column_names:
                await db.execute("ALTER TABLE transcription_cache ADD COLUMN processing_time REAL")
                logger.info("数据库迁移：新增 processing_time 列")

            if 'engine' not in column_names:
                # 旧库迁移：加 engine 列 + 已有行回填为 funasr
                await db.execute(
                    "ALTER TABLE transcription_cache ADD COLUMN engine TEXT NOT NULL DEFAULT 'funasr'"
                )
                logger.info("数据库迁移：新增 engine 列，旧数据默认 engine=funasr")

            # 3. 重建索引：丢掉旧的 file_hash 单列 UNIQUE，建 (file_hash, engine) 复合 UNIQUE
            #    SQLite 的 CREATE TABLE IF NOT EXISTS 不会重建 UNIQUE 约束，需要靠索引层处理。
            #    PRAGMA index_list 检查
            cursor = await db.execute("PRAGMA index_list(transcription_cache)")
            indexes = await cursor.fetchall()
            for idx in indexes:
                # idx: (seq, name, unique, origin, partial)
                name = idx[1]
                is_unique = idx[2] == 1
                if not is_unique:
                    continue
                cursor2 = await db.execute(f"PRAGMA index_info({name})")
                idx_cols = [row[2] for row in await cursor2.fetchall()]
                # 旧的单列 file_hash UNIQUE（自动命名 sqlite_autoindex_... 或我们的旧索引）
                if idx_cols == ["file_hash"]:
                    # SQLite 不允许 DROP INDEX 由 UNIQUE 约束自动生成的 sqlite_autoindex_*
                    # 这种情况下需要重建表
                    if name.startswith("sqlite_autoindex_"):
                        await self._rebuild_table_for_unique_migration(db)
                    else:
                        await db.execute(f"DROP INDEX IF EXISTS {name}")
                        logger.info(f"数据库迁移：删除旧 UNIQUE 索引 {name}")

            # 4. 创建新的复合 UNIQUE 索引（已存在则跳过）
            await db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS ux_cache_hash_engine
                    ON transcription_cache(file_hash, engine)
            """)

            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_file_hash ON transcription_cache(file_hash)
            """)
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_created_at ON transcription_cache(created_at)
            """)
            # P4 A1: size-cap 按 accessed_at LRU 挤, 加索引避免 ORDER BY 全表扫
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_accessed_at ON transcription_cache(accessed_at)
            """)

            await db.commit()
            logger.info("数据库初始化完成")

    async def _rebuild_table_for_unique_migration(self, db: aiosqlite.Connection):
        """
        旧 schema 的 file_hash UNIQUE 是 CREATE TABLE 内联约束，
        对应 sqlite_autoindex_* 不允许 DROP INDEX。
        策略：拷贝数据到新表，drop 旧表，rename。
        """
        logger.warning("数据库迁移：检测到旧 file_hash UNIQUE 内联约束，开始重建表")
        await db.execute("""
            CREATE TABLE transcription_cache_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_hash TEXT NOT NULL,
                file_name TEXT NOT NULL,
                result TEXT NOT NULL,
                raw_result TEXT,
                duration REAL,
                processing_time REAL,
                engine TEXT NOT NULL DEFAULT 'funasr',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # 拷贝时回填 engine='funasr'
        await db.execute("""
            INSERT INTO transcription_cache_new
                (id, file_hash, file_name, result, raw_result, duration, processing_time, engine, created_at, accessed_at)
            SELECT id, file_hash, file_name, result, raw_result, duration, processing_time,
                   COALESCE(engine, 'funasr'), created_at, accessed_at
            FROM transcription_cache
        """)
        await db.execute("DROP TABLE transcription_cache")
        await db.execute("ALTER TABLE transcription_cache_new RENAME TO transcription_cache")
        logger.info("数据库迁移：旧表重建完成，原有数据已保留并填充 engine=funasr")

    async def get_cached_result(
        self,
        file_hash: str,
        *,
        engine: str = DEFAULT_ENGINE,
        options=None,
    ) -> Optional[TranscriptionResult]:
        """Read canonical segments by exact recipe, with same-recipe diarized fallback."""
        if not config.transcription.cache_enabled:
            return None

        nospk = options is not None and options.diarize is False

        try:
            async with aiosqlite.connect(self.db_path) as db:
                # 1) 先精确匹配 (file_hash, engine)
                cursor = await db.execute(
                    "SELECT result, CASE WHEN engine = 'funasr' THEN raw_result END, engine "
                    "FROM transcription_cache WHERE file_hash = ? AND engine = ?",
                    (file_hash, engine),
                )
                row = await cursor.fetchone()

                # Only the speaker dimension may fall back; never look up another recipe.
                if row is None and nospk and engine.endswith("+nospk"):
                    diarized_tag = engine[: -len("+nospk")]
                    cursor = await db.execute(
                        "SELECT result, CASE WHEN engine = 'funasr' THEN raw_result END, engine "
                        "FROM transcription_cache WHERE file_hash = ? AND engine = ?",
                        (file_hash, diarized_tag),
                    )
                    row = await cursor.fetchone()
                    if row is not None:
                        logger.info(
                            f"nospk 投影回退命中: file_hash={file_hash} "
                            f"diarized_tag={diarized_tag}"
                        )

                if row is None:
                    return None

                result_json, legacy_raw, cached_engine = row

                # 更新 accessed_at(用 cached_engine 定位实际那行)
                await db.execute(
                    "UPDATE transcription_cache SET accessed_at = CURRENT_TIMESTAMP "
                    "WHERE file_hash = ? AND engine = ?",
                    (file_hash, cached_engine),
                )
                await db.commit()

                result = TranscriptionResult(**json.loads(result_json))
                result.metadata = None
                return restore_funasr_timings(result, json.loads(legacy_raw)) if legacy_raw else result
        except (aiosqlite.Error, json.JSONDecodeError, ValidationError) as e:
            # 具名异常 (T-B): DB 不可用 / 坏缓存行 (非法 JSON / schema 不符) → 当 miss
            # 处理但必须留日志; 其余异常 (编程错误) 冒泡, 禁止 catch-all 静默吞.
            logger.error(
                f"获取缓存结果失败, 当 cache miss 处理: "
                f"file_hash={file_hash} engine={engine}: {type(e).__name__}: {e}"
            )
            return None

    async def save_result(
        self,
        result: TranscriptionResult,
        raw_result: dict | list | None = None,
        engine: str = DEFAULT_ENGINE,
        *,
        deadline: float | None = None,
    ) -> None:
        """Persist canonical data; database and serialization failures reach the caller."""
        result_json = result.model_dump_json(exclude={"metadata"})
        raw_result_json = json.dumps(raw_result) if raw_result else None
        loop = asyncio.get_running_loop()
        lock_timeout = 5.0 if deadline is None else deadline - loop.time()
        if lock_timeout <= 0:
            raise TimeoutError("缓存提交超时")
        async with aiosqlite.connect(self.db_path, timeout=lock_timeout) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO transcription_cache
                (file_hash, file_name, result, raw_result, duration, processing_time, engine)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.file_hash,
                    result.file_name,
                    result_json,
                    raw_result_json,
                    result.duration,
                    result.processing_time,
                    engine,
                ),
            )
            if deadline is not None and loop.time() >= deadline:
                raise TimeoutError("缓存提交超时")
            await db.commit()
        logger.debug(f"转录结果已缓存: {result.file_hash} (engine={engine})")

    async def clean_old_cache(self):
        """清理缓存:① TTL 过期清理 ② size-cap 数量上限挤出(LRU)。

        每小时随 main._periodic_cleanup 调一次, 是防无限增长的兜底, 非实时硬限。

        ⚠️ 时间戳由 SQLite CURRENT_TIMESTAMP 按 UTC 写入；cutoff 也必须按 UTC 计算，
        再格式化为空格分隔的 `YYYY-MM-DD HH:MM:SS`，不能用本地时区或 Python isoformat()。
        """
        try:
            cutoff_utc = datetime.now(timezone.utc) - timedelta(days=config.database.max_cache_days)
            cutoff_str = cutoff_utc.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
            max_count = config.database.max_cache_count

            async with aiosqlite.connect(self.db_path) as db:
                # ① TTL 清理
                cursor = await db.execute(
                    "DELETE FROM transcription_cache WHERE created_at < ?",
                    (cutoff_str,),
                )
                ttl_deleted = cursor.rowcount
                await db.commit()
                if ttl_deleted > 0:
                    logger.info(f"清理了 {ttl_deleted} 条过期缓存(TTL>{config.database.max_cache_days}天)")

                # ② size-cap:仍超数量上限则按 accessed_at LRU 挤(max_count<=0 关闭)
                size_deleted = 0
                if max_count and max_count > 0:
                    cur = await db.execute("SELECT COUNT(*) FROM transcription_cache")
                    total = (await cur.fetchone())[0]
                    overflow = total - max_count
                    if overflow > 0:
                        # accessed_at 读缓存时更新(true LRU), id ASC 做确定性 tie-breaker
                        cursor = await db.execute(
                            """DELETE FROM transcription_cache WHERE id IN (
                                   SELECT id FROM transcription_cache
                                   ORDER BY accessed_at ASC, id ASC
                                   LIMIT ?
                               )""",
                            (overflow,),
                        )
                        size_deleted = cursor.rowcount
                        await db.commit()
                        logger.info(
                            f"缓存数量超上限({total}>{max_count}), 按 LRU 挤出 {size_deleted} 条"
                        )
        except Exception as e:
            logger.error(f"清理缓存失败: {e}")

    async def get_cache_stats(self) -> dict:
        """获取缓存统计信息"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("SELECT COUNT(*) FROM transcription_cache")
                total_count = (await cursor.fetchone())[0]

                today = datetime.now(timezone.utc).date()
                cursor = await db.execute(
                    "SELECT COUNT(*) FROM transcription_cache WHERE DATE(created_at) = ?",
                    (today.isoformat(),),
                )
                today_count = (await cursor.fetchone())[0]

                return {
                    "total_count": total_count,
                    "today_count": today_count,
                    "projected_serves": self.projected_serves,
                }
        except Exception as e:
            logger.error(f"获取缓存统计信息失败: {e}")
            return {
                "total_count": 0,
                "today_count": 0,
                "projected_serves": self.projected_serves,
            }


# 全局数据库管理器实例
db_manager = DatabaseManager()
