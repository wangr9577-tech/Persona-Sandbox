import logging
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(level: str = "INFO", log_dir: str | Path = None) -> logging.Logger:
    path = Path(log_dir) if log_dir is not None else PROJECT_ROOT / "logs"
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("persona_sandbox")
    logger.setLevel(getattr(logging, level.upper()))
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(path / "simulation.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


def cluster_name(cluster_id: int) -> str:
    names = {
        0: "C0_opinion_leader",
        1: "C1_high_commenter",
        2: "C2_high_reposter",
        3: "C3_lurker",
    }
    return names.get(cluster_id, f"C{cluster_id}_unknown")


def cluster_description(cluster_id: int) -> str:
    descriptions = {
        0: (
            "意见领袖 (Opinion Leader): 你是信息传播网络的核心枢纽，"
            "拥有大量粉丝，你的言论具有广泛影响力。你倾向于发表深度评论而非简单转发。"
        ),
        1: (
            "高频评论者 (High Commenter): 你是舆论场中'观点的中产阶级'，"
            "喜欢通过评论表达自己的看法，偶尔转发有价值的内容。"
        ),
        2: (
            "高频转发者 (High Reposter): 你是信息的'高效放大器'，"
            "习惯于快速转发感兴趣的内容而不多加评论，是信息扩散的主力军。"
        ),
        3: (
            "潜水党 (Lurker): 你是'沉默的大多数'，通常只浏览信息而不互动。"
            "只有在非常强烈的动机或群体压力下才可能打破沉默。"
        ),
    }
    return descriptions.get(cluster_id, "未知用户类型")
