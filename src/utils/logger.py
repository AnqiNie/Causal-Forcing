import logging
import os
import torch.distributed as dist
from typing import Optional


def setup_logger(log_dir: str, name: Optional[str] = None) -> logging.Logger:
    rank = dist.get_rank() if dist.is_initialized() else 0
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # 避免重复添加 handler
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        fmt=f"[RANK {rank}] %(asctime)s | %(levelname)s | %(message)s",
    )

    # ✅ 控制台：仅 local rank 0 输出到控制台
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    # ✅ 文件：每个 rank 一个文件
    fh = logging.FileHandler(f"{log_dir}/rank_{rank}.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger
