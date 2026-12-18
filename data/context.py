from __future__ import annotations
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

AUTHOR_TOPIC_MAP = {
    "A15": "【央视新闻独家视频：神舟十二号航天员聂海胜、刘伯明、汤洪波安全出舱，向祖国敬礼！】",
    "A13": "【人民日报快讯：神舟十二号返回舱成功着陆东风着陆场，空间站阶段首次载人飞行任务圆满成功！】",
    "A06": "【新华社特讯：空中与地面搜救分队已安全接应神舟十二号三名航天员，身体状况良好】",
    "A14": "【中国载人航天官方通报：神舟十二号载人飞船返回舱成功着陆，在轨驻留90天刷新纪录】",
    "A12": "【光明日报评论：三位航天员平安凯旋！致敬自立自强的中国航天人】",
    "A03": "【中国航天科技集团：神舟十二号飞船推进舱与返回舱成功分离，各系统工作正常】",
    "A17": "【科技日报：独家揭秘神舟十二号返回舱防热大底与精确制导控制关键技术】",
    "A07": "【环球网：见证历史时刻！多家海外媒体高度关注中国神舟十二号成功着陆】",
    "A11": "【科普中国：航天员在太空生活90天，返回地球后的第一餐吃什么？】",
    "A04": "【中国科学报：从神舟一号到神舟十二号，中国载人航天工程跨越发展纪实】",
}
KMEANS_ROLE_LABELS = {0: "意见领袖", 1: "高频评论者", 2: "高频转发者", 3: "低活跃潜水者"}
HOLD_OUT_KEYWORDS = [
    "神舟",
    "航天员",
    "返回舱",
    "东风着陆场",
    "空间站",
    "聂海胜",
    "刘伯明",
    "汤洪波",
    "天和核心舱",
    "载人飞船",
]
GENDER_LABELS = {"m": "男", "f": "女", "male": "男", "female": "女"}


def _safe_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return bool(value)


def _to_int(value: Any) -> Optional[int]:
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any, default: str = "未知") -> str:
    parsed = _to_int(value)
    return f"{parsed:,}" if parsed is not None else default


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_text(value: Any, max_len: Optional[int] = None) -> str:
    if value is None:
        return "（无）"
    try:
        if pd.isna(value):
            return "（无）"
    except (TypeError, ValueError):
        pass
    text = re.sub("\\s+", " ", str(value)).strip()
    if not text:
        return "（无）"
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def _safe_rate(value: Any) -> str:
    parsed = _safe_float(value)
    return f"{parsed:.1%}" if parsed is not None else "未知"


def _safe_sentiment(value: Any) -> str:
    parsed = _safe_float(value)
    return f"{parsed:+.2f}" if parsed is not None else "未知"


def render_profile_block(
    profile: Dict[str, Any], persona: str, recent_load: int, history: List[Dict[str, Any]]
) -> str:
    role = KMEANS_ROLE_LABELS.get(
        _to_int(profile.get("cluster")), _safe_text(profile.get("cluster"))
    )
    verified = _safe_bool(profile.get("verified"))
    verified_label = "已认证" if verified is True else "未认证" if verified is False else "未知"
    gender_raw = profile.get("gender")
    gender = GENDER_LABELS.get(str(gender_raw).lower(), _safe_text(gender_raw))
    lines = [
        f"- 真实群体角色：{role}",
        f"- 用户类型：{persona}",
        f"- 认证状态：{verified_label} | 性别：{gender}",
        f"- 社交规模：粉丝数 {_safe_int(profile.get('follower_count'))} 人 | 关注数 {_safe_int(profile.get('follow_count'))} 人 | 近期半天已互动：{recent_load} 次",
        f"- 个人简介：{_safe_text(profile.get('intro'), 120)}",
        f"- 人格标签：{_safe_text(profile.get('personality'), 80)}",
        f"- 历史互动特征：原创 {_safe_int(profile.get('n_original'))} 条（{_safe_rate(profile.get('original_rate'))}）、转发 {_safe_int(profile.get('n_repost'))} 条（{_safe_rate(profile.get('repost_rate'))}）、评论 {_safe_int(profile.get('n_comment'))} 条（{_safe_rate(profile.get('comment_rate'))}）；历史平均情感 {_safe_sentiment(profile.get('avg_sentiment'))}（-1 负面 ~ +1 正面）",
    ]
    if history:
        lines.append("- 过往发言摘录（事件前）：")
        for index, item in enumerate(history, 1):
            action_label = "评论" if str(item.get("action_type")) == "comment" else "转发"
            lines.append(
                f"  {index}. [{action_label}] {_safe_text(item.get('text'), 80)}（情感 {_safe_sentiment(item.get('sentiment'))}）"
            )
    else:
        lines.append("- 过往发言摘录：暂无")
    return "\n".join(lines)


def build_decision_prompt(
    profile: Dict[str, Any],
    persona: str,
    recent_load: int,
    history: List[Dict[str, Any]],
    *,
    author: str,
    source_tier_label: str,
    f_cnt: int,
    verified_label: str,
    topic_text: str,
    age: float,
    freshness_state: str,
    k: int,
    cur_fw: int,
    cur_cm: int,
    cascade_state: str,
    author_attn: int,
) -> str:
    return f"【个人画像】\n{render_profile_block(profile, persona, recent_load, history)}\n【微博信息流上下文】\n- 发布信源：{author}（{source_tier_label}，粉丝数：{f_cnt:,} 人，认证状态：{verified_label}）\n- 微博内容：{topic_text}\n- 发布时效：距今已发布 {age:.1f} 小时（{freshness_state}）\n- 实时互动热度：全网累计转评 K = {k} 次（其中已转发 {cur_fw} 次，已评论 {cur_cm} 次；传播态势：{cascade_state}）\n- 作者当前声望：该作者在当前事件中已累计获得 {author_attn} 次互动\n请输出你的互动决策 JSON："


def load_participant_contexts(
    fixture: Dict[str, Any], data_dir: Path, history_count: int = 3
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    participants = {
        str(profile.get("real_user_id")): profile
        for profile in fixture.get("participant_profiles", [])
        if profile.get("real_user_id") is not None
    }
    profiles: Dict[str, Dict[str, Any]] = {}
    histories: Dict[str, List[Dict[str, Any]]] = {}
    users_path = data_dir / "users_processed.parquet"
    if users_path.exists() and participants:
        users_df = pd.read_parquet(
            users_path,
            columns=[
                "user_id",
                "verified",
                "gender",
                "follow_count",
                "follower_count",
                "intro",
                "personality",
                "n_original",
                "n_repost",
                "n_comment",
                "cluster",
                "repost_rate",
                "comment_rate",
                "original_rate",
                "avg_sentiment",
            ],
        )
        users_df["user_id"] = users_df["user_id"].astype(str)
        users_df = users_df[users_df["user_id"].isin(participants)]
        for row in users_df.to_dict("records"):
            profiles[str(row["user_id"])] = row
    fallback_fields = {
        "follower_count": "followers",
        "verified": "verified",
        "gender": "gender",
        "intro": "intro",
        "personality": "personality",
        "cluster": "cluster",
    }
    for user_id, fixture_profile in participants.items():
        row = profiles.setdefault(user_id, {})
        for field, fallback in fallback_fields.items():
            value = row.get(field)
            try:
                missing = value is None or pd.isna(value)
            except (TypeError, ValueError):
                missing = value is None
            if missing:
                row[field] = fixture_profile.get(fallback)
        profiles[user_id] = row
    interactions_path = data_dir / "interactions_processed.parquet"
    posts_path = data_dir / "posts_processed.parquet"
    target_ids = {
        str(root.get("real_post_id"))
        for root in fixture.get("roots", [])
        if root.get("real_post_id") is not None
    }
    if participants and target_ids and interactions_path.exists() and posts_path.exists():
        posts_df = pd.read_parquet(posts_path, columns=["weibo_id", "created_at"])
        target_posts = posts_df[posts_df["weibo_id"].astype(str).isin(target_ids)]
        if not target_posts.empty:
            event_start = target_posts["created_at"].min()
            interactions_df = pd.read_parquet(
                interactions_path,
                columns=[
                    "user_id",
                    "origin_weibo_id",
                    "timestamp",
                    "text",
                    "sentiment",
                    "action_type",
                ],
            )
            interactions_df["user_id"] = interactions_df["user_id"].astype(str)
            interactions_df = interactions_df[interactions_df["user_id"].isin(participants)]
            interactions_df = interactions_df[interactions_df["timestamp"] < event_start]
            interactions_df = interactions_df[
                ~interactions_df["origin_weibo_id"].astype(str).isin(target_ids)
            ]
            interactions_df["text"] = (
                interactions_df["text"]
                .fillna("")
                .astype(str)
                .str.replace("\\s+", " ", regex=True)
                .str.strip()
            )
            keyword_pattern = "|".join((re.escape(keyword) for keyword in HOLD_OUT_KEYWORDS))
            interactions_df = interactions_df[
                (interactions_df["text"] != "")
                & (interactions_df["text"] != "转发微博")
                & ~interactions_df["text"].str.contains(keyword_pattern, na=False)
            ]
            interactions_df = interactions_df.sort_values("timestamp", ascending=False)
            for user_id, group in interactions_df.groupby("user_id", sort=False):
                histories[user_id] = [
                    {
                        "text": str(row["text"])[:120],
                        "sentiment": row["sentiment"],
                        "action_type": row["action_type"],
                    }
                    for _, row in group.head(history_count).iterrows()
                ]
    return (profiles, histories)
