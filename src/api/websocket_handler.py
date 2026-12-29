"""
WebSocket处理器
"""
import json
import asyncio
from typing import Dict, Set, Optional
from datetime import datetime
import websockets
from websockets.server import WebSocketServerProtocol
from loguru import logger
from src.models.schemas import (
    WebSocketMessage,
    FileUploadRequest,
    TaskStatusResponse,
    TaskStatusBatchItem,
    TaskStatusBatchResponse,
    TaskStatus,
    ErrorResponse,
    TranscriptionTask,
)
from src.core.config import config
from src.utils.auth import verify_token
import base64
import hashlib
import tempfile
import os
import re
import shutil
import time
import uuid
from pydantic import ValidationError
from src.core.capabilities import build_asr_capabilities
from src.core.runtime import detect_runtime


# 批量状态查询的 task_ids 硬上限（控帧大小）。超出截断 + warn。
# 长音频 JSON 50 份单帧可能数 MB，靠"client 把已完成 id 移出轮询集、每 result 只发一次"摊平。
# 50 是起步硬上限，实测帧过大再降。
TASK_STATUS_BATCH_MAX = 50

# 单次 WebSocket 发送的最长等待；超时即关闭慢客户端，避免阻塞 task worker。
WS_SEND_TIMEOUT_SECONDS = 10.0


def _invalid_terms_reason(validation_error: ValidationError) -> Optional[str]:
    """从 Pydantic errors() 精确提取 invalid_terms 的 reason。"""
    for detail in validation_error.errors():
        if detail.get("type") != "invalid_terms":
            continue
        reason = (detail.get("ctx") or {}).get("reason")
        if reason:
            return str(reason)
    return None


class WebSocketHandler:
    """WebSocket连接处理器"""
    
    def __init__(self):
        self.connections: Dict[str, WebSocketServerProtocol] = {}
        self.task_connections: Dict[str, Set[str]] = {}  # task_id -> connection_ids
        self.upload_sessions: Dict[str, dict] = {}  # 分片上传会话管理
        # 单文件 upload_request 的未提交票据，按连接隔离，避免空任务占用任务容量。
        self.pending_uploads: Dict[str, Dict[str, dict]] = {}
        
    async def handle_connection(self, websocket: WebSocketServerProtocol, path: str):
        """处理WebSocket连接"""
        connection_id = f"{websocket.remote_address[0]}:{websocket.remote_address[1]}_{datetime.now().timestamp()}"
        
        try:
            # 认证
            if config.auth.enabled:
                auth_success = await self._authenticate(websocket)
                if not auth_success:
                    await self._send_error(websocket, "auth_failed", "认证失败")
                    return
            
            # 注册连接
            self.connections[connection_id] = websocket
            logger.info(f"WebSocket连接建立: connection_ref={self._connection_log_ref(connection_id)}")
            
            # 发送欢迎消息
            await self._send_message(websocket, "connected", {
                "connection_id": connection_id,
                "message": "连接成功",
                "server_time": datetime.now().isoformat(),
                "capabilities": self._build_capabilities(),
            })
            
            # 处理消息
            async for message in websocket:
                data = None
                try:
                    data = json.loads(message)
                    await self._handle_message(websocket, connection_id, data)
                except json.JSONDecodeError:
                    await self._send_error(websocket, "invalid_json", "无效的JSON格式")
                except websockets.exceptions.ConnectionClosed:
                    raise
                except Exception as e:
                    message_type = data.get("type") if isinstance(data, dict) else None
                    if not isinstance(message_type, str) or message_type not in {
                        "ping", "upload_request", "upload_data", "upload_chunk",
                        "finalize_upload", "task_status", "task_status_batch", "cancel_task",
                    }:
                        message_type = "unknown"
                    message_data = data.get("data") if isinstance(data, dict) else None
                    task_id = message_data.get("task_id") if isinstance(message_data, dict) else None
                    if message_type == "task_status_batch" and task_id is None and isinstance(message_data, dict):
                        task_ids = message_data.get("task_ids")
                        task_id = task_ids[0] if isinstance(task_ids, list) and len(task_ids) == 1 else None
                    if not isinstance(task_id, str) or re.fullmatch(
                        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", task_id
                    ) is None:
                        task_id = None
                    else:
                        task_id = task_id.lower()
                    self._log_websocket_exception(
                        e,
                        level="ERROR",
                        stage="message_handler",
                        connection_id=connection_id,
                        message_type=message_type,
                        task_id=task_id,
                    )
                    await self._send_error(websocket, "message_error", "消息处理失败")
                    
        except websockets.exceptions.ConnectionClosed as e:
            normal_close = isinstance(e, websockets.exceptions.ConnectionClosedOK)
            self._log_websocket_exception(
                e,
                level="INFO" if normal_close else "WARNING",
                stage="connection_closed" if normal_close else "abnormal_close",
                connection_id=connection_id,
                message_type=None,
            )
        except Exception as e:
            self._log_websocket_exception(
                e,
                level="ERROR",
                stage="connection_handler",
                connection_id=connection_id,
                message_type=None,
            )
        finally:
            # 清理连接
            self._cleanup_connection(connection_id)

    def _connection_log_ref(self, connection_id: str) -> str:
        """用稳定哈希串联连接日志，同时避免把远端地址写入日志。"""
        return hashlib.sha256(connection_id.encode("utf-8")).hexdigest()[:16]

    def _log_websocket_exception(
        self,
        error: Exception,
        *,
        level: str,
        stage: str,
        connection_id: str,
        message_type: Optional[str],
        task_id: Optional[str] = None,
    ) -> None:
        """记录安全的 WebSocket 诊断字段，不读取异常正文或远端 close reason。"""
        connection_ref = self._connection_log_ref(connection_id)
        logger.log(
            level,
            "WebSocket异常: connection_ref={} task_id={} stage={} message_type={} "
            "exception_class={} close_code={}",
            connection_ref,
            task_id,
            stage,
            message_type,
            type(error).__name__,
            getattr(error, "code", None),
        )

    def _build_capabilities(self) -> dict[str, object]:
        """Compose the same minimal capability contract advertised over HTTP."""
        engine = config.transcription.default_engine
        return build_asr_capabilities(
            schema_version=1,
            engine=engine,
            runtime=detect_runtime().name,
            features={"terms": engine in ("funasr", "qwen3")},
        )
    
    async def _authenticate(self, websocket: WebSocketServerProtocol) -> bool:
        """认证WebSocket连接"""
        try:
            # 等待认证消息
            await self._send_message(websocket, "auth_required", {
                "message": "请提供认证令牌"
            })
            
            # 设置超时
            auth_message = await asyncio.wait_for(websocket.recv(), timeout=30.0)
            data = json.loads(auth_message)
            if not isinstance(data, dict) or data.get("type") != "auth" or not isinstance(data.get("data"), dict):
                return False

            token = data["data"].get("token")
            if not isinstance(token, str) or not token:
                return False
            
            # 验证令牌
            from src.utils.auth import verify_token
            user_info = verify_token(token)
            if not user_info:
                return False
            
            await self._send_message(websocket, "auth_success", {
                "message": "认证成功",
                "user": user_info
            })
            return True
            
        except (asyncio.TimeoutError, json.JSONDecodeError):
            return False
        except Exception as e:
            logger.error(f"认证失败: {e}")
            return False
    
    async def _handle_message(self, websocket: WebSocketServerProtocol, connection_id: str, data: dict):
        """处理接收到的消息"""
        msg_type = data.get("type")
        msg_data = data.get("data", {})
        
        if msg_type == "ping":
            # 心跳响应
            await self._send_message(websocket, "pong", {
                "timestamp": datetime.now().isoformat()
            })
            
        elif msg_type == "upload_request":
            # 文件上传请求
            await self._handle_upload_request(websocket, connection_id, msg_data)
            
        elif msg_type == "upload_data":
            # 文件数据上传（单文件模式）
            await self._handle_upload_data(websocket, connection_id, msg_data)
            
        elif msg_type == "upload_chunk":
            # 分片文件上传
            await self._handle_chunk_upload(websocket, connection_id, msg_data)

        elif msg_type == "finalize_upload":
            # 显式重试 finalize（高负载止血：queue_full 后客户端不重传大文件，仅重发此消息）
            if "terms" in msg_data:
                await self._send_error(
                    websocket,
                    "protocol_error",
                    "finalize_upload 不允许 terms 字段",
                )
                return
            task_id = msg_data.get("task_id")
            if task_id:
                await self._handle_finalize_upload(websocket, task_id)
            else:
                await self._send_error(websocket, "missing_task_id", "缺少task_id参数")


        elif msg_type == "task_status":
            # 查询任务状态
            task_id = msg_data.get("task_id")
            if task_id:
                await self._send_task_status(websocket, task_id)
            else:
                await self._send_error(websocket, "missing_task_id", "缺少task_id参数")

        elif msg_type == "task_status_batch":
            # 批量查询任务状态（异步轮询契约 TODOS #20）：一帧拿全集，完成项内联 result，
            # 防 per-task N+1 拉取风暴 + TTL race。
            await self._handle_task_status_batch(websocket, msg_data.get("task_ids"))

        elif msg_type == "cancel_task":
            # 取消任务
            task_id = msg_data.get("task_id")
            if task_id:
                await self._handle_cancel_task(websocket, task_id)
            else:
                await self._send_error(websocket, "missing_task_id", "缺少task_id参数")
                
        else:
            await self._send_error(websocket, "unknown_message_type", f"未知的消息类型: {msg_type}")
    
    async def _handle_upload_request(self, websocket: WebSocketServerProtocol, connection_id: str, data: dict):
        """处理文件上传请求"""
        try:
            # 提取输出格式（默认为json）
            output_format = data.get("output_format", "json")
            if output_format not in ["json", "srt"]:
                await self._send_error(websocket, "invalid_format", 
                                     "不支持的输出格式，支持: json, srt")
                return
            
            # 验证请求数据
            request = FileUploadRequest(**data)
            
            # 检查文件大小
            from src.utils.file_utils import validate_file_size
            if not validate_file_size(request.file_size):
                await self._send_error(websocket, "file_too_large", 
                                     f"文件太大，最大支持{config.server.max_file_size_mb}MB")
                return
            
            # 检查文件类型
            from src.utils.file_utils import is_allowed_file
            if not is_allowed_file(request.file_name):
                await self._send_error(websocket, "invalid_file_type", 
                                     f"不支持的文件类型，支持: {', '.join(config.server.allowed_extensions)}")
                return
            
            # 检查是否为分片上传模式，并与 create_task 共用相同 engine 判定。
            upload_mode = data.get("upload_mode", "single")
            engine_error = self._upload_engine_error(request)

            # 显式 engine 不匹配必须在单文件 upload_request 阶段拒绝，不发票据。
            if engine_error:
                await self._send_error(websocket, "upload_error", engine_error)
                return

            if upload_mode == "chunked":
                # 处理分片上传请求
                await self._handle_chunked_upload_request(
                    websocket, connection_id, data, request=request
                )
                return
            
            # 缓存命中只对通过 create_task 引擎校验的请求有效；无效请求仍由 create_task 拒绝。
            engine = (request.engine or "").strip() or config.transcription.default_engine
            from src.models.schemas import TranscribeOptions, resolve_word_align
            options = TranscribeOptions(
                language=request.language,
                diarize=request.diarize,
                terms=list(request.terms),
                word_align=resolve_word_align(request.word_align, config.qwen3.word_align_enabled),
            )

            # cache key 含 engine; word_align / diarize 折维收拢在 cache_params (D4)
            from src.core.database import cache_allowed_for
            if not request.force_refresh and cache_allowed_for(options):
                from src.core.database import db_manager, cache_params
                _ce = cache_params(engine, options, output_format)
                cached_result = await db_manager.get_cached_result(
                    request.file_hash, output_format, engine=_ce, options=options,
                )
                if cached_result:
                    cache_task_id = str(uuid.uuid4())
                    logger.info(f"使用缓存结果（upload_request阶段）: {cache_task_id}")

                    # E2: 早返回出口同样组装 effective options 回显
                    # DRY(commit 1): projected 提取 + metadata 构建走共享纯函数 cache_hit_metadata
                    from src.core.result_projection import cache_hit_metadata
                    _md, _proj, _srt_ok = cache_hit_metadata(
                        cached_result, engine=engine, options=options,
                        output_format=output_format,
                    )

                    # 根据输出格式准备结果
                    if output_format == "srt":
                        if _srt_ok:
                            # cache_hit_metadata 用 get 不 pop, 此处排除 projected key 不泄漏给客户端
                            result_data = {k: v for k, v in cached_result.items() if k != "projected"}
                            result_data["metadata"] = _md
                        else:
                            # 如果缓存中没有SRT格式，跳过缓存
                            logger.info("缓存中没有SRT格式，继续处理")
                            result_data = None
                    else:
                        # JSON格式：缓存对象是共享值，必须深拷贝后重绑当前对外 task_id。
                        cached_result = cached_result.model_copy(deep=True)
                        cached_result.task_id = cache_task_id
                        cached_result.metadata = _md
                        result_data = cached_result.model_dump()

                    if result_data:
                        # 直接返回缓存结果，不在 TaskManager 登记临时 PENDING 任务
                        await self._send_message(websocket, "task_complete", {
                            "task_id": cache_task_id,
                            "result": result_data
                        })
                        return

            # 未命中缓存只保存连接级票据；收到 upload_data 后再原子认领并创建真实任务。
            task_id = str(uuid.uuid4())
            self.pending_uploads.setdefault(connection_id, {})[task_id] = {
                "task_id": task_id,
                "request": request,
            }

            # 发送响应
            await self._send_message(websocket, "upload_ready", {
                "task_id": task_id,
                "message": "准备接收文件数据"
            })
            
        except ValidationError as e:
            reason = _invalid_terms_reason(e)
            if reason:
                await self._send_message(websocket, "error", {
                    "error": "invalid_terms",
                    "reason": reason,
                    "message": "术语列表校验失败",
                })
                return
            validation_summary = [(detail.get("type"), detail.get("loc")) for detail in e.errors()]
            logger.error("处理上传请求失败: validation_errors={}", validation_summary)
            await self._send_error(websocket, "upload_error", "上传请求参数无效")
        except Exception as e:
            logger.error(f"处理上传请求失败: {e}")
            await self._send_error(websocket, "upload_error", str(e))

    def _upload_engine_error(self, request: FileUploadRequest) -> Optional[str]:
        """复用 TaskManager.create_task 的 engine 判定，供早期准入检查使用。"""
        from src.core.task_manager import check_requested_engine

        server_engine = config.transcription.default_engine
        error = check_requested_engine(request.engine, server_engine)
        if error is not None:
            logger.warning(
                "UPLOAD-ENGINE-REJECTED requested_engine={} server_engine={}",
                (request.engine or "").strip(),
                server_engine,
            )
        return error

    async def _handle_upload_data(self, websocket: WebSocketServerProtocol, connection_id: str, data: dict):
        """处理文件数据上传"""
        try:
            task_id = data.get("task_id")
            if not task_id:
                await self._send_error(websocket, "missing_task_id", "缺少task_id参数")
                return
            
            # 已创建任务的重发必须在任何文件解码/落盘前幂等返回既有状态。
            from src.core.task_manager import task_manager
            task = task_manager.get_task(task_id)
            if task:
                connection_ids = self.task_connections.setdefault(task_id, set())
                connection_ids.add(connection_id)
                await self._send_task_status(websocket, task_id)
                return

            # 单文件票据只允许一个 upload_data 认领者；pop 在首个 await 前完成，保证并发重发不重入。
            ticket = self.pending_uploads.get(connection_id, {}).pop(task_id, None)
            if ticket is None:
                await self._send_error(websocket, "task_not_found", "任务不存在")
                return
            if not self.pending_uploads.get(connection_id):
                self.pending_uploads.pop(connection_id, None)

            # 所有输入校验和落盘必须先完成，失败时 TaskManager.tasks 仍无该 task_id。
            request = ticket["request"]
            file_data_base64 = data.get("file_data")
            if not file_data_base64:
                await self._send_error(websocket, "missing_file_data", "缺少文件数据")
                return

            file_data = base64.b64decode(file_data_base64, validate=True)
            if len(file_data) != request.file_size:
                await self._send_error(websocket, "size_mismatch",
                                       f"文件大小不匹配: 期望{request.file_size}, 实际{len(file_data)}")
                return

            actual_hash = hashlib.md5(file_data).hexdigest()
            if actual_hash != request.file_hash:
                await self._send_error(websocket, "hash_mismatch", "文件哈希不匹配")
                return

            from src.utils.file_utils import save_uploaded_file
            file_path, _ = await save_uploaded_file(file_data, request.file_name)

            # 校验和落盘完成后才创建真实任务。
            task = await task_manager.create_task(request, task_id=task_id)
            self.task_connections.setdefault(task_id, set()).add(connection_id)

            # 提交任务到队列，获取排队信息
            from src.core.task_manager import QueueFullError
            try:
                queue_info = await task_manager.submit_task(task_id, file_path)
            except QueueFullError as qe:
                # 准入控制拒绝：task_manager 已从 tasks 回滚，统一按同 hash live 任务保护文件。
                await task_manager._maybe_delete_task_file(task, reason="队列已满拒绝上传，")
                logger.warning(f"单文件任务入队被拒(queue_full): {task_id}, retry_after={qe.retry_after}s")
                await self._send_message(websocket, "queue_full", {
                    "task_id": task_id,
                    "retry_after": qe.retry_after,
                    "queue_size": qe.queue_size,
                    "max_queue_size": qe.max_queue_size,
                    "error": "queue_full",
                    "message": str(qe),
                })
                return

            # 发送响应，包含排队信息
            response_data = {
                "task_id": task_id,
                "message": "文件上传成功，开始处理"
            }

            # 如果启用了排队状态通知且任务在排队
            if config.transcription.queue_status_enabled and queue_info:
                if queue_info.get("queued", False):
                    response_data.update({
                        "queue_position": queue_info["position"],
                        "estimated_wait_seconds": queue_info["estimated_wait"],
                        "message": f"文件上传成功，排队位置: {queue_info['position']}"
                    })
                    # 发送排队状态
                    await self._send_message(websocket, "task_queued", response_data)
                    return

            await self._send_message(websocket, "upload_complete", response_data)

        except Exception as e:
            logger.error(f"处理文件数据失败: {e}")
            await self._send_error(websocket, "upload_data_error", str(e))
    
    async def _send_task_status(self, websocket: WebSocketServerProtocol, task_id: str):
        """发送任务状态"""
        try:
            from src.core.task_manager import task_manager
            task = task_manager.get_task(task_id)

            if not task:
                # 区分 expired(曾存在被内存清理) vs not_found(从未存在)，
                # 让客户端能据此走缓存兜底 / 报错（codex: size-cap 挤掉结果别返回含糊 not_found）
                if task_manager.was_evicted(task_id):
                    await self._send_error(
                        websocket, "task_expired",
                        "任务结果已过期清理，请用 file_hash 重新提交（命中缓存秒回）",
                    )
                else:
                    await self._send_error(websocket, "task_not_found", "任务不存在")
                return
            
            response = TaskStatusResponse(
                task_id=task.task_id,
                status=task.status,
                progress=task.progress,
                result=task.result if task.output_format != "srt" else None,
                srt_content=task.srt_content if task.output_format == "srt" else None,
                error=task.error
            )
            
            await self._send_message(websocket, "task_status", response.model_dump())
            
        except Exception as e:
            logger.error(f"获取任务状态失败: {e}")
            await self._send_error(websocket, "status_error", str(e))
    
    async def _handle_task_status_batch(self, websocket: WebSocketServerProtocol, task_ids):
        """批量查询任务状态（异步轮询契约 TODOS #20）。

        客户端批量场景必须用此单条消息（禁 per-task 各自轮询），完成项 result 随响应内联。
        - task_ids 上限 TASK_STATUS_BATCH_MAX（50）：超出截断 + warn，控帧大小。
        - 逐 id 复用 _build_task_status_batch_item 组装（DRY：result/SRT/expired 形态收拢一处）。
        - **逐 id 组装是同步循环、中间不 await**：避免撞 task_manager.py:499-500 注释的
          "COMPLETED 翻转在 result 组装后"窗口，否则会返回 status=completed 但 result=null。
        """
        if not isinstance(task_ids, list) or not task_ids:
            await self._send_error(websocket, "missing_task_ids", "缺少task_ids参数（应为非空列表）")
            return

        if len(task_ids) > TASK_STATUS_BATCH_MAX:
            logger.warning(
                f"task_status_batch 请求 {len(task_ids)} 个 id 超上限 "
                f"{TASK_STATUS_BATCH_MAX}，截断（控帧大小）"
            )
            task_ids = task_ids[:TASK_STATUS_BATCH_MAX]

        from src.core.task_manager import task_manager
        # 同步组装全部 item（无 await → 不可能跨协程切换 → 状态-结果读取原子）
        items = [self._build_task_status_batch_item(task_manager, tid) for tid in task_ids]

        response = TaskStatusBatchResponse(items=items)
        await self._send_message(websocket, "task_status_batch", response.model_dump())

    def _build_task_status_batch_item(self, task_manager, task_id: str) -> TaskStatusBatchItem:
        """组装单个 batch 项（**同步**，绝不能 await：钉 task_manager.py:499-500 原子性不变量）。

        - 不存在：was_evicted → task_expired（曾存在被清），否则 task_not_found（从未存在），
          status=None（不整批失败，client 据 error 凭 file_hash 重投）。
        - COMPLETED：JSON 内联 result；SRT 内联 srt_content（codex #11：result 装不下 SRT）。
        - failed/timed_out/cancelled：终态 + error（codex #10：client 据此停轮询）。
        - PENDING/PROCESSING：result/srt_content/error 全 None（小帧）。
        """
        task = task_manager.get_task(task_id)
        if not task:
            err = "task_expired" if task_manager.was_evicted(task_id) else "task_not_found"
            return TaskStatusBatchItem(task_id=task_id, status=None, error=err)

        # 读 status 后据其决定挂 result/srt/error，全程同步
        status = task.status
        item = TaskStatusBatchItem(task_id=task_id, status=status, progress=task.progress)
        if status == TaskStatus.COMPLETED:
            if task.output_format == "srt":
                # SRT 走 srt_content（非 result 字段）
                item.srt_content = task.srt_content
            else:
                item.result = task.result
        elif status in (TaskStatus.FAILED, TaskStatus.TIMED_OUT, TaskStatus.CANCELLED):
            item.error = task.error
        # PENDING/PROCESSING → 小帧（result/srt_content/error 保持 None）
        return item

    async def _handle_cancel_task(self, websocket: WebSocketServerProtocol, task_id: str):
        """处理取消任务请求"""
        try:
            from src.core.task_manager import task_manager
            success = await task_manager.cancel_task(task_id)
            
            if success:
                await self._send_message(websocket, "task_cancelled", {
                    "task_id": task_id,
                    "message": "任务已取消"
                })
            else:
                await self._send_error(websocket, "cancel_failed", "任务取消失败")
                
        except Exception as e:
            logger.error(f"取消任务失败: {e}")
            await self._send_error(websocket, "cancel_error", str(e))
    
    async def notify_task_progress(self, task_id: str, progress: float, status: str, message: str = None):
        """通知任务进度"""
        connection_ids = self.task_connections.get(task_id, set())
        
        # 对于失败状态，提供更详细的错误分类
        error_type = None
        if status == "failed" and message:
            if "VAD" in message:
                error_type = "vad_error"
            elif "索引" in message or "index" in message:
                error_type = "index_error"
            elif "音频" in message:
                error_type = "audio_error"
            elif "模型" in message:
                error_type = "model_error"
            else:
                error_type = "unknown_error"
        
        data = {
            "task_id": task_id,
            "progress": progress,
            "status": status,
            "message": message,
            "error_type": error_type,
            "timestamp": datetime.now().isoformat()
        }
        
        # 向所有相关连接发送进度更新
        for conn_id in list(connection_ids):
            if conn_id in self.connections:
                websocket = self.connections[conn_id]
                try:
                    await self._send_message(websocket, "task_progress", data)
                except Exception as e:
                    self._log_websocket_exception(
                        e, level="ERROR",
                        stage="failure_progress_notification" if status == "failed" else "progress_notification",
                        connection_id=conn_id, message_type="task_progress", task_id=task_id,
                    )
                    self._cleanup_connection(conn_id)

    async def notify_task_error(
        self, task_id: str, error_type: str, message: str, status: str
    ):
        """向任务连接推送显式 error 终态通知，避免客户端继续等待进度消息。"""
        connection_ids = self.task_connections.get(task_id, set())
        for conn_id in list(connection_ids):
            if conn_id in self.connections:
                websocket = self.connections[conn_id]
                try:
                    await self._send_message(
                        websocket,
                        "error",
                        ErrorResponse(
                            error=error_type,
                            message=message,
                            task_id=task_id,
                            details={"status": status},
                        ).model_dump(),
                    )
                except Exception as e:
                    self._log_websocket_exception(
                        e, level="ERROR", stage="failure_notification",
                        connection_id=conn_id, message_type="error", task_id=task_id,
                    )
                    self._cleanup_connection(conn_id)
    
    async def notify_task_complete(self, task_id: str, result: dict):
        """通知任务完成"""
        connection_ids = self.task_connections.get(task_id, set())
        
        data = {
            "task_id": task_id,
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
        
        # 向所有相关连接发送完成通知
        for conn_id in list(connection_ids):
            if conn_id in self.connections:
                websocket = self.connections[conn_id]
                try:
                    await self._send_message(websocket, "task_complete", data)
                except Exception as e:
                    self._log_websocket_exception(
                        e, level="ERROR", stage="completion_notification",
                        connection_id=conn_id, message_type="task_complete", task_id=task_id,
                    )
                    self._cleanup_connection(conn_id)
        
        # 清理任务连接关系
        if task_id in self.task_connections:
            del self.task_connections[task_id]
    
    async def _send_message(self, websocket: WebSocketServerProtocol, msg_type: str, data: dict):
        """限时发送消息；发送超时后关闭慢连接并解除其所有任务关联。"""
        message = WebSocketMessage(type=msg_type, data=data)
        try:
            await asyncio.wait_for(
                websocket.send(message.model_dump_json()), timeout=WS_SEND_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            connection_ids = [
                connection_id
                for connection_id, connected_websocket in self.connections.items()
                if connected_websocket is websocket
            ]
            connection_ref = (
                self._connection_log_ref(connection_ids[0]) if connection_ids else "unregistered"
            )
            logger.warning(
                "WS-SEND-TIMEOUT connection_ref={} message_type={} timeout_seconds={}",
                connection_ref,
                msg_type,
                WS_SEND_TIMEOUT_SECONDS,
            )
            # send 已被 wait_for 取消；立即异步发起 close，避免等待握手超时再次阻塞 worker。
            # websockets 12 的 close 按协议 close_timeout 自行结束或中止 TCP。
            asyncio.create_task(websocket.close())
            for connection_id in connection_ids:
                self._cleanup_connection(connection_id)
            raise
    
    async def _send_error(self, websocket: WebSocketServerProtocol, error_type: str, message: str):
        """发送错误消息"""
        error = ErrorResponse(error=error_type, message=message)
        await self._send_message(websocket, "error", error.model_dump())
    
    def _cleanup_connection(self, connection_id: str):
        """清理连接"""
        if connection_id in self.connections:
            del self.connections[connection_id]

        self.pending_uploads.pop(connection_id, None)
        # 从任务连接中移除
        for task_id, conn_ids in list(self.task_connections.items()):
            if connection_id in conn_ids:
                conn_ids.remove(connection_id)
                if not conn_ids:
                    del self.task_connections[task_id]
        
        logger.debug(f"连接已清理: connection_ref={self._connection_log_ref(connection_id)}")
    
    async def _handle_chunked_upload_request(
        self,
        websocket: WebSocketServerProtocol,
        connection_id: str,
        data: dict,
        request: FileUploadRequest,
    ):
        """处理分片上传请求"""
        # 先校验必填字段，禁止缺参请求创建 delete=False 临时文件。
        total_chunks = data.get("total_chunks")
        if not isinstance(total_chunks, int) or isinstance(total_chunks, bool) or total_chunks <= 0:
            await self._send_error(websocket, "missing_total_chunks", "缺少或无效的total_chunks参数")
            return

        try:
            # 先清遗弃 session（机会式 sweep），再做硬数量上限准入控制，
            # 防恶意/坏客户端把 temp 文件堆满磁盘（codex: 保留 session 的磁盘压力面）
            self._sweep_upload_sessions()
            if len(self.upload_sessions) >= config.transcription.upload_session_max_count:
                await self._send_error(
                    websocket, "too_many_sessions",
                    f"并发上传会话已达上限({config.transcription.upload_session_max_count})，请稍后重试",
                )
                return

            # 生成任务ID
            task_id = str(uuid.uuid4())

            # 创建临时文件存储分片
            temp_file = tempfile.NamedTemporaryFile(delete=False)
            
            # 创建上传会话
            created_at = time.time()
            session = {
                "task_id": task_id,
                "file_name": request.file_name,
                "file_size": request.file_size,
                "file_hash": request.file_hash,
                "chunk_size": data.get("chunk_size", 1024 * 1024),  # 默认1MB
                "total_chunks": total_chunks,
                "received_chunks": 0,
                "temp_file_path": temp_file.name,
                "temp_file": temp_file,
                "chunks_received": set(),  # 记录已收到的分片索引
                "output_format": request.output_format,
                "force_refresh": request.force_refresh,
                "connection_id": connection_id,
                # PR1: 记录引擎选择（strip 空白，空串视为 None），最终化时回填到 FileUploadRequest
                "engine": (request.engine or "").strip() or None,
                # 词级时间戳: 记录 per-request 语言，最终化时回填
                "language": request.language,
                # diarize 开关: 记录 per-request 值，最终化时回填（缺省 True 向后兼容）
                "diarize": request.diarize,
                # word_align 开关: 记录 per-request 原始值（None=未指定），最终化时回填。
                # codex #2: 早返回缓存路径 (_finalize 内 create_task 之前) 须用此值解析 effective。
                "word_align": request.word_align,
                "terms": list(request.terms),
                "request": request,
                # 高负载止血: session 状态机 + TTL 时间戳
                # state: uploading → (收齐) ready → (提交成功) submitted；queue_full 时回到 ready 供重试
                "state": "uploading",
                "created_at": created_at,
                "last_activity_at": created_at,
                # finalize 落地的最终文件路径（queue_full 重试时复用，避免重复落盘）
                "finalized_file_path": None,
            }
            
            self.upload_sessions[task_id] = session
            temp_file.close()
            
            # 关联任务和连接
            if task_id not in self.task_connections:
                self.task_connections[task_id] = set()
            self.task_connections[task_id].add(connection_id)
            
            logger.info(f"创建分片上传会话: {task_id}, 文件: {session['file_name']}, "
                       f"总大小: {session['file_size']/1024/1024:.2f}MB, "
                       f"分片数: {session['total_chunks']}")
            
            await self._send_message(websocket, "upload_ready", {
                "task_id": task_id,
                "message": "准备接收分片数据",
                "chunk_size": session["chunk_size"],
                "total_chunks": session["total_chunks"]
            })
            
        except Exception as e:
            logger.error(f"处理分片上传请求失败: {e}")
            await self._send_error(websocket, "chunked_upload_error", str(e))
    
    async def _handle_chunk_upload(self, websocket: WebSocketServerProtocol, connection_id: str, data: dict):
        """处理分片数据上传"""
        try:
            task_id = data.get("task_id")
            chunk_index = data.get("chunk_index")
            
            if not task_id or chunk_index is None:
                await self._send_error(websocket, "missing_chunk_data", "缺少task_id或chunk_index")
                return
            
            if task_id not in self.upload_sessions:
                await self._send_error(websocket, "session_not_found", "上传会话不存在")
                return
            
            session = self.upload_sessions[task_id]
            # 续传可能来自新连接；保留旧连接并绑定当前连接，确保收尾/异步推送可达。
            session["connection_id"] = connection_id
            self.task_connections.setdefault(task_id, set()).add(connection_id)
            if type(chunk_index) is not int or not 0 <= chunk_index < session["total_chunks"]:
                await self._send_error(websocket, "upload_error", "分片索引超出范围或类型无效")
                return

            # 解码和验证分片数据
            chunk_data_base64 = data.get("chunk_data")
            if not chunk_data_base64:
                await self._send_error(websocket, "missing_chunk_data", "缺少分片数据")
                return

            chunk_data = base64.b64decode(chunk_data_base64)
            expected_chunk_size = session["chunk_size"]
            if (
                (chunk_index < session["total_chunks"] - 1 and len(chunk_data) != expected_chunk_size)
                or (chunk_index == session["total_chunks"] - 1 and len(chunk_data) > expected_chunk_size)
            ):
                await self._send_error(websocket, "upload_error", "分片长度与约定不符")
                return

            # 检查分片是否重复；重复的有效分片也表示该会话仍有客户端活动。
            if chunk_index in session["chunks_received"]:
                session["last_activity_at"] = time.time()
                await self._send_message(websocket, "chunk_received", {
                    "task_id": task_id,
                    "chunk_index": chunk_index,
                    "status": "duplicate",
                    "progress": session["received_chunks"] / session["total_chunks"] * 100
                })
                return

            chunk_hash = hashlib.md5(chunk_data).hexdigest()
            
            # 验证分片哈希
            expected_hash = data.get("chunk_hash")
            if expected_hash and chunk_hash != expected_hash:
                await self._send_error(websocket, "chunk_hash_mismatch", 
                                     f"分片 {chunk_index} 哈希校验失败")
                return
            
            # 写入分片数据到临时文件
            with open(session["temp_file_path"], "r+b") as f:
                f.seek(chunk_index * session["chunk_size"])
                f.write(chunk_data)
            
            # 更新会话状态
            session["chunks_received"].add(chunk_index)
            session["received_chunks"] += 1
            session["last_activity_at"] = time.time()
            
            progress = session["received_chunks"] / session["total_chunks"] * 100
            
            logger.debug(f"接收分片 {chunk_index}/{session['total_chunks']}, "
                        f"进度: {progress:.1f}%")
            
            # 发送分片接收确认
            await self._send_message(websocket, "chunk_received", {
                "task_id": task_id,
                "chunk_index": chunk_index,
                "progress": progress,
                "status": "received"
            })
            
            # An explicit finalize may already have cleaned up while the chunk ACK was in flight.
            if (
                session["received_chunks"] == session["total_chunks"]
                and self.upload_sessions.get(task_id) is session
            ):
                await self._finalize_chunked_upload(websocket, task_id)
                
        except Exception as e:
            logger.error(f"处理分片上传失败: {e}")
            await self._send_error(websocket, "chunk_upload_error", str(e))
    
    async def _finalize_chunked_upload(self, websocket: WebSocketServerProtocol, task_id: str):
        """完成分片上传"""
        from src.core.task_manager import task_manager, QueueFullError

        session = self.upload_sessions[task_id]
        # Claim before hashing, publishing, or any other yield to another connection.
        if session.get("state") == "finalizing":
            logger.info("FINALIZE-IN-PROGRESS task_id={}", task_id)
            await self._send_error(websocket, "finalize_in_progress", "上传正在完成，请勿重复提交")
            return
        session["last_activity_at"] = time.time()
        session["state"] = "finalizing"

        try:
            logger.info(f"完成分片上传: {task_id}, 验证文件完整性...")

            # 将流式 MD5 移出事件循环，避免大文件校验阻塞所有 WebSocket 连接。
            loop = asyncio.get_running_loop()
            file_hash = await loop.run_in_executor(
                None, self._calculate_file_hash, session["temp_file_path"]
            )
            if file_hash != session["file_hash"]:
                await self._cleanup_upload_session(task_id, delete_finalized=True)
                await self._send_error(websocket, "file_hash_mismatch", "文件完整性校验失败")
                return
            
            # 检查缓存（如果不强制刷新）
            # cache key 含 engine（session 中已记录，无则回退 default_engine）;
            # word_align / diarize 折维收拢在 cache_params (D4, 此处无 task 对象走低层入口)
            if not session["force_refresh"]:
                from src.core.config import config as _config
                from src.models.schemas import TranscribeOptions, resolve_word_align
                _engine_for_cache = (
                    (session.get("engine") or "").strip()
                    or _config.transcription.default_engine
                )
                _session_options = TranscribeOptions(
                    language=session.get("language"),
                    diarize=session.get("diarize", True),
                    terms=list(session.get("terms", [])),
                    # 决策 1A: 早返回缓存路径同样解析 effective word_align（请求 > config 兜底）
                    word_align=resolve_word_align(
                        session.get("word_align"), _config.qwen3.word_align_enabled
                    ),
                )
                from src.core.database import cache_allowed_for
                if cache_allowed_for(_session_options):
                    from src.core.database import db_manager, cache_params
                    _ce = cache_params(
                        _engine_for_cache, _session_options, session["output_format"]
                    )
                    cached_result = await db_manager.get_cached_result(
                        session["file_hash"], session["output_format"], engine=_ce,
                        options=_session_options,
                    )
                else:
                    cached_result = None
                if cached_result:
                    logger.info(f"使用缓存结果（分片上传阶段）: {task_id}")

                    # E2: 早返回出口组装 effective options 回显 (session 回填值已在
                    # _session_options 收拢, 优先级 request > session 回填 > config)
                    # DRY(commit 1): projected 提取 + metadata 构建走共享纯函数 cache_hit_metadata
                    from src.core.result_projection import cache_hit_metadata
                    _md, _proj, _srt_ok = cache_hit_metadata(
                        cached_result, engine=_engine_for_cache, options=_session_options,
                        output_format=session["output_format"],
                    )

                    # 根据输出格式准备结果
                    if session["output_format"] == "srt":
                        if _srt_ok:
                            # cache_hit_metadata 用 get 不 pop, 此处排除 projected key 不泄漏给客户端
                            result_data = {k: v for k, v in cached_result.items() if k != "projected"}
                            result_data["metadata"] = _md
                        else:
                            result_data = None
                    else:
                        # JSON 缓存对象可能被多个任务共享；深拷贝并绑定当前对外 task_id。
                        cached_result = cached_result.model_copy(deep=True)
                        cached_result.task_id = task_id
                        cached_result.metadata = _md
                        result_data = cached_result.model_dump()
                    
                    if result_data:
                        # 清理临时文件和会话
                        await self._cleanup_upload_session(task_id)
                        
                        # 直接返回缓存结果
                        await self._send_message(websocket, "task_complete", {
                            "task_id": task_id,
                            "result": result_data
                        })
                        return
            
            # 流式复制到内容寻址位置，避免将整个上传文件读入内存。
            file_path = session.get("finalized_file_path")
            if not (file_path and os.path.exists(file_path)):
                from src.utils.file_utils import get_file_extension, publish_file_atomically

                os.makedirs(config.server.upload_dir, exist_ok=True)
                file_path = os.path.join(
                    config.server.upload_dir,
                    f"{file_hash}{get_file_extension(session['file_name'])}",
                )
                session["finalized_file_path"] = file_path
                await loop.run_in_executor(
                    None,
                    publish_file_atomically,
                    session["temp_file_path"],
                    file_path,
                )

            request = session.get("request")
            if request is None:
                # 旧内存 session 没有 request 字段时只按旧字段兼容恢复；terms 缺失为空。
                from src.models.schemas import FileUploadRequest
                request = FileUploadRequest(
                    file_name=session["file_name"],
                    file_size=session["file_size"],
                    file_hash=session["file_hash"],
                    force_refresh=session["force_refresh"],
                    output_format=session["output_format"],
                    engine=session.get("engine"),
                    language=session.get("language"),
                    diarize=session.get("diarize", True),
                    word_align=session.get("word_align"),
                    terms=session.get("terms", []),
                )

            # 创建任务 + 提交队列
            await task_manager.create_task(request, task_id=task_id)
            queue_info = await task_manager.submit_task(task_id, file_path)

            # 提交成功：标记 submitted，清理 session（temp 删，finalized 文件交给 task 接管不删）
            session["state"] = "submitted"
            await self._cleanup_upload_session(task_id, delete_finalized=False)

            # 发送上传完成消息
            response_data = {
                "task_id": task_id,
                "message": "分片文件上传成功，开始处理"
            }

            # 如果启用了排队状态通知且任务在排队
            if config.transcription.queue_status_enabled and queue_info:
                if queue_info.get("queued", False):
                    response_data.update({
                        "queue_position": queue_info["position"],
                        "estimated_wait_seconds": queue_info["estimated_wait"],
                        "message": f"分片文件上传成功，排队位置: {queue_info['position']}"
                    })
                    await self._send_message(websocket, "task_queued", response_data)
                    return

            await self._send_message(websocket, "upload_complete", response_data)

            logger.info(f"分片上传完成: {task_id}, 文件: {session['file_name']}")

        except QueueFullError as qe:
            # Relinquish the claim before replying; a failed send must not clean up a new owner.
            session["state"] = "ready"
            session["last_activity_at"] = time.time()
            logger.warning(f"分片任务入队被拒(queue_full): {task_id}, retry_after={qe.retry_after}s")
            await self._send_message(websocket, "queue_full", {
                "task_id": task_id,
                "retry_after": qe.retry_after,
                "queue_size": qe.queue_size,
                "max_queue_size": qe.max_queue_size,
                "error": "queue_full",
                "message": str(qe),
            })
        except Exception as e:
            logger.error(f"完成分片上传失败: {e}")
            # 错误分级(codex): 提交成功后(submitted)绝不删最终文件——任务要用它；
            # 提交前的真错误 → 清 session(含 temp + 已落地文件)，防泄漏。
            if session["state"] != "submitted":
                await self._cleanup_upload_session(task_id, delete_finalized=True)
            await self._send_error(websocket, "finalize_error", str(e))

    async def _handle_finalize_upload(self, websocket: WebSocketServerProtocol, task_id: str):
        """显式重试 finalize（queue_full 后客户端重发，避免重传大文件）。

        - session 还在 → 走重试 finalize（复用已落地文件）
        - session 已清但 task 已提交 → 幂等返回当前状态，不重复入队（codex: 防 double-submit）
        - 都没有 → 会话不存在/已过期
        """
        if task_id in self.upload_sessions:
            connection_id = next(
                (cid for cid, connected in self.connections.items() if connected is websocket),
                None,
            )
            if connection_id is not None:
                self.task_connections.setdefault(task_id, set()).add(connection_id)
                self.upload_sessions[task_id]["connection_id"] = connection_id
            await self._finalize_chunked_upload(websocket, task_id)
            return
        from src.core.task_manager import task_manager
        if task_manager.get_task(task_id):
            connection_id = next(
                (cid for cid, connected in self.connections.items() if connected is websocket),
                None,
            )
            if connection_id is not None:
                self.task_connections.setdefault(task_id, set()).add(connection_id)
            await self._send_task_status(websocket, task_id)
        else:
            await self._send_error(websocket, "session_not_found", "上传会话不存在或已过期")

    def _sweep_upload_sessions(self):
        """清理超 TTL 的遗弃上传 session（含 temp + 已落地文件），防磁盘泄漏。

        机会式调用（新建 session 时），无需独立后台循环；配合硬数量上限做准入控制。
        """
        ttl = config.transcription.upload_session_ttl_seconds
        now = time.time()
        for task_id in list(self.upload_sessions.keys()):
            sess = self.upload_sessions[task_id]
            if sess.get("state") == "finalizing":
                continue
            last_activity_at = sess.get("last_activity_at", sess.get("created_at", now))
            if now - last_activity_at > ttl:
                self._remove_session_files(sess, delete_finalized=True)
                del self.upload_sessions[task_id]
                logger.info(f"清理遗弃上传会话(TTL): {task_id}")
    
    def _calculate_file_hash(self, file_path: str, chunk_size: int = 8192) -> str:
        """高效计算文件哈希"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            # 分块计算哈希，避免大文件内存占用
            for chunk in iter(lambda: f.read(chunk_size), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _has_live_task_with_hash(self, file_hash: str) -> bool:
        """确认是否仍有 PENDING/PROCESSING 任务需要该内容寻址上传文件。"""
        from src.core.task_manager import task_manager

        return any(
            task.file_hash == file_hash
            and task.status in [TaskStatus.PENDING, TaskStatus.PROCESSING]
            for task in task_manager.tasks.values()
        )

    def _remove_session_files(
        self,
        session: dict,
        delete_finalized: bool = True,
        *,
        delete_temp: bool = True,
    ):
        """删除 session 文件；无 task 对象时，最终文件仅在无同 hash live task 时删除。"""
        keys = []
        if delete_temp:
            keys.append("temp_file_path")
        if delete_finalized:
            keys.append("finalized_file_path")
        for key in keys:
            path = session.get(key)
            if not path or not os.path.exists(path):
                continue
            if key == "finalized_file_path" and self._has_live_task_with_hash(session["file_hash"]):
                logger.debug("保留分片最终文件，还有同 hash live 任务使用: {}", path)
                continue
            try:
                os.remove(path)
                logger.debug(f"清理文件({key}): {path}")
            except Exception as e:
                logger.error(f"清理文件失败({key}): {e}")

    async def _cleanup_upload_session(self, task_id: str, delete_finalized: bool = True):
        """清理上传会话；最终文件存在 task 时统一通过 TaskManager 的共享文件守卫删除。"""
        if task_id in self.upload_sessions:
            session = self.upload_sessions[task_id]
            self._remove_session_files(session, delete_finalized=False)
            if delete_finalized and session.get("finalized_file_path"):
                from src.core.task_manager import task_manager

                task = task_manager.get_task(task_id)
                if isinstance(task, TranscriptionTask) and task.file_path:
                    await task_manager._maybe_delete_task_file(task, reason="分片会话清理，")
                else:
                    self._remove_session_files(
                        session, delete_finalized=True, delete_temp=False
                    )
            del self.upload_sessions[task_id]
            logger.debug(f"清理上传会话: {task_id}")


# 全局WebSocket处理器实例
ws_handler = WebSocketHandler()
