"""
启动FunASR转录服务器
"""
import faulthandler
import sys
import os
from pathlib import Path
from dotenv import load_dotenv


def enable_faulthandler() -> None:
    """进程入口启用 faulthandler (Refs #71): 原生信号崩溃 (SIGBUS/SIGSEGV)
    无法被 try/except 捕获, faulthandler 把崩溃瞬间的各线程 Python 栈写到
    stderr, 保留现场。

    stderr 不可用/无 fileno (重定向、管道关闭、嵌入环境) 时安全跳过并留一行
    日志。备用流优先 sys.__stdout__, 其为 None 时改用 sys.stdout; 两条都不可用
    或写入抛错时静默, 降级日志自身不得导致进程启动崩溃。
    """
    try:
        faulthandler.enable()
    except (RuntimeError, AttributeError, ValueError, OSError) as exc:
        # 可观测性初始化 fail-open: 日志能写就写, 写不了也不能再炸 (Refs #71)。
        stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
        if stream is None:
            return
        try:
            stream.write(f"[faulthandler] stderr 不可用, 跳过启用: {exc}\n")
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass

# 加载 .env 文件中的环境变量
load_dotenv()

# 添加项目目录到Python路径
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

# 导入并运行主程序
from src.main import main
import asyncio

if __name__ == "__main__":
    # 原生崩溃 (SIGBUS 等) 时打印 Python 栈, 必须在起服务前开启 (Refs #71)
    enable_faulthandler()

    # Windows平台特殊处理
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    # 运行服务器
    asyncio.run(main())