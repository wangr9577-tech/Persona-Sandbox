#!/usr/bin/env python3
from __future__ import annotations
import json
import random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
FIXTURE_PATH = BASE_DIR / "data" / "fixture_shenzhou.json"
OUT_DIR = BASE_DIR / "data" / "lora_sft"
SYSTEM_PROMPT = '你是一个社交媒体多智能体沙盒中的真实微博用户。请根据你的【个人画像】与当前看到的【微博信息流上下文】，自主做出符合你身份特征与真实社交习惯的互动决策（FORWARD 转发 / COMMENT 评论 / IGNORE 忽略划过）。\n请严格输出单个合法的 JSON 对象：\n{"action": "FORWARD" | "COMMENT" | "IGNORE", "reason": "简短决策理由", "text": "转发附言或评论正文（IGNORE 时为空字符串）"}'
PERSONA_STRATA = [
    ("pioneer", "先锋活跃型用户（个体社会激活阈值 τ_K = 0）", 0),
    ("early", "早期跟进型用户（个体社会激活阈值 τ_K = 1）", 1),
    ("mod", "温和从众型用户（个体社会激活阈值 τ_K = 3）", 3),
    ("soc", "社交证明型用户（个体社会激活阈值 τ_K = 6）", 6),
    ("hot", "热门共鸣型用户（个体社会激活阈值 τ_K = 11）", 11),
    ("high", "高热聚焦型用户（个体社会激活阈值 τ_K = 21）", 21),
    ("viral", "全民爆款围观型用户（个体社会激活阈值 τ_K = 51）", 51),
    ("silent", "潜水晶默浏览型用户（个体社会激活阈值 τ_K = ∞，日常仅浏览不发言）", 999999),
]
STRATA_WEIGHTS = [0.13, 0.08, 0.08, 0.08, 0.07, 0.07, 0.08, 0.41]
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


def build_user_prompt(
    persona_label: str,
    user_followers: int,
    recent_load_int: int,
    source_id: str,
    source_tier_label: str,
    source_followers: int,
    verified_label: str,
    post_text: str,
    age: float,
    freshness_state: str,
    k: int,
    cur_fw: int,
    cur_cm: int,
    cascade_state: str,
    author_attn: int,
) -> str:
    return f"【个人画像】\n- 用户类型：{persona_label}\n- 社交规模：粉丝数 {user_followers:,} 人 | 近期半天已互动：{recent_load_int} 次\n【微博信息流上下文】\n- 发布信源：{source_id}（{source_tier_label}，粉丝数：{source_followers:,} 人，认证状态：{verified_label}）\n- 微博内容：{post_text}\n- 发布时效：距今已发布 {age:.1f} 小时（{freshness_state}）\n- 实时互动热度：全网累计转评 K = {k} 次（其中已转发 {cur_fw} 次，已评论 {cur_cm} 次；传播态势：{cascade_state}）\n- 作者当前声望：该作者在当前事件中已累计获得 {author_attn} 次互动\n请输出你的互动决策 JSON："


def main():
    rng = np.random.default_rng(20261113)
    random.seed(20261113)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    posts_df = pd.read_parquet(DATA_DIR / "posts_processed.parquet")
    inter_df = pd.read_parquet(DATA_DIR / "interactions_processed.parquet")
    users_df = pd.read_parquet(DATA_DIR / "users_processed.parquet")
    with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
        fixture = json.load(f)
    shenzhou_ids = {str(r.get("real_post_id", "")) for r in fixture["roots"]}

    def is_held_out(row) -> bool:
        wid = str(row["weibo_id"])
        if wid in shenzhou_ids:
            return True
        txt = str(row["text"])
        return any((kw in txt for kw in HOLD_OUT_KEYWORDS))

    holdout_mask = posts_df.apply(is_held_out, axis=1)
    train_posts_df = posts_df[~holdout_mask].copy().reset_index(drop=True)
    heldout_count = int(holdout_mask.sum())
    valid_post_ids = set(train_posts_df["weibo_id"])
    train_inter_df = inter_df[inter_df["origin_weibo_id"].isin(valid_post_ids)].copy()
    real_comments = [
        str(t).strip()[:90]
        for t in train_inter_df[train_inter_df["action_type"] == "comment"]["text"]
        .dropna()
        .tolist()
        if 6 <= len(str(t).strip()) <= 100 and "转发微博" not in str(t)
    ]
    real_forwards = [
        str(t).strip()[:80]
        for t in train_inter_df[train_inter_df["action_type"] == "repost"]["text"].dropna().tolist()
        if 4 <= len(str(t).strip()) <= 90
    ]
    if not real_comments:
        real_comments = [
            "支持权威发布，持续关注后续进展！",
            "写得很客观，值得大家理性讨论。",
            "致敬一线工作者，期待更多好消息！",
        ]
    if not real_forwards:
        real_forwards = [
            "转发扩散，关注最新权威消息！",
            "分享给更多人看到。",
            "值得关注的重要资讯，转发！",
        ]
    post_texts = [
        str(t).strip()[:180]
        for t in train_posts_df["text"].dropna().tolist()
        if len(str(t).strip()) >= 15
    ]
    user_followers_pool = (
        users_df["follower_count"].dropna().astype(int).clip(10, 500000).to_numpy()
    )
    k_bins = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 140)]
    total_samples = 13000
    samples = []
    action_counter = Counter()
    for idx in range(total_samples):
        s_idx = int(rng.choice(len(PERSONA_STRATA), p=STRATA_WEIGHTS))
        s_key, persona_label, tau_k = PERSONA_STRATA[s_idx]
        u_foll = int(rng.choice(user_followers_pool))
        recent_load = int(
            rng.choice([0, 0, 0, 1, 2, 3, 4], p=[0.45, 0.15, 0.1, 0.12, 0.08, 0.06, 0.04])
        )
        r_src = rng.random()
        source_id = f"A{int(rng.integers(1, 19)):02d}"
        if r_src < 0.22:
            source_tier_label = "普通个人草根博主"
            source_followers = int(rng.integers(120, 45000))
            verified_label = "个人未认证账号（非一手权威信源）"
            is_unverified = True
        elif r_src < 0.68:
            source_tier_label = "国家级权威央媒/官方融媒"
            source_followers = int(rng.integers(1050000, 130000000))
            verified_label = "蓝V官方机构认证（一手权威发布）"
            is_unverified = False
        elif r_src < 0.86:
            source_tier_label = "知名科技媒体/机构专栏"
            source_followers = int(rng.integers(300000, 980000))
            verified_label = "专业机构认证"
            is_unverified = False
        else:
            source_tier_label = "科普专栏/领域自媒体博主"
            source_followers = int(rng.integers(25000, 290000))
            verified_label = "领域黄V认证"
            is_unverified = False
        b_idx = int(rng.integers(0, len(k_bins)))
        k_low, k_high = k_bins[b_idx]
        k = int(rng.integers(k_low, k_high + 1))
        if is_unverified:
            cur_fw = int(min(k, rng.integers(0, 4)))
            cur_cm = max(0, k - cur_fw)
            cascade_state = "未经证实个人转帖核实期"
        elif k == 0:
            cur_fw, cur_cm = (0, 0)
            cascade_state = "初始冷启动广播态"
        elif k <= 5:
            if rng.random() < 0.55:
                cur_fw = min(k, int(rng.integers(1, 5)))
                cur_cm = k - cur_fw
                cascade_state = "初始冷启动广播态"
            else:
                cur_fw = max(1, k - 1)
                cur_cm = k - cur_fw
                cascade_state = "公共热议评论态"
        elif rng.random() < 0.4:
            cur_fw = int(min(k, rng.integers(3, 12)))
            cur_cm = k - cur_fw
            cascade_state = "初始冷启动广播态"
        else:
            cur_fw = int(min(k, rng.integers(5, 18)))
            cur_cm = k - cur_fw
            cascade_state = "公共热议评论态"
        if rng.random() < 0.88:
            age = float(np.round(rng.uniform(0.1, 24.0), 1))
            if age < 1.0:
                freshness_state = "刚刚发布不到1小时，一手最新消息"
            elif age < 6.0:
                freshness_state = "正处于实时传播讨论期"
            else:
                freshness_state = "当日热点持续刷屏发酵讨论中"
            is_stale = False
        else:
            age = float(np.round(rng.uniform(30.5, 68.0), 1))
            freshness_state = "属于昨日旧闻，信息时效性已大幅下降"
            is_stale = k < 21
        author_attn = int(k + rng.integers(0, 45))
        p_txt = f"【{random.choice(post_texts)}】"
        if s_key == "silent":
            action = "IGNORE"
            reason = "作为潜水晶默浏览型用户，日常习惯只浏览资讯不参与转发或评论。"
            text_out = ""
        elif is_unverified:
            if tau_k == 0 and k == 0 and (not is_stale) and (rng.random() < 0.08):
                action = "COMMENT"
                reason = "对未认证传闻保持理性探讨，留言等待官宣核实。"
                text_out = random.choice(real_comments)
            else:
                action = "IGNORE"
                reason = "信源为未认证个人草根账号，缺乏权威证据背书，保持理性观望直接划过。"
                text_out = ""
        elif is_stale and rng.random() < 0.88:
            action = "IGNORE"
            reason = "该微博发布时间已较长，时效性下降，浏览后直接划过。"
            text_out = ""
        elif k < tau_k:
            action = "IGNORE"
            reason = (
                f"当前累计转评热度 K={k} 尚未达到个人从众激活阈值（τ_K={tau_k}），暂时保持观望。"
            )
            text_out = ""
        elif cascade_state == "初始冷启动广播态":
            action = "FORWARD"
            reason = f"信源权威可靠且当前热度 K={k} 已达个人激活阈值（τ_K={tau_k}），处于早期扩散期，立即转发扩散。"
            text_out = random.choice(real_forwards)
        else:
            action = "COMMENT"
            reason = f"信源权威且全网热度 K={k} 已超过个人阈值（τ_K={tau_k}），原帖已广泛传播，在评论区发表观点共鸣。"
            text_out = random.choice(real_comments)
        user_prompt = build_user_prompt(
            persona_label=persona_label,
            user_followers=u_foll,
            recent_load_int=recent_load,
            source_id=source_id,
            source_tier_label=source_tier_label,
            source_followers=source_followers,
            verified_label=verified_label,
            post_text=p_txt,
            age=age,
            freshness_state=freshness_state,
            k=k,
            cur_fw=cur_fw,
            cur_cm=cur_cm,
            cascade_state=cascade_state,
            author_attn=author_attn,
        )
        assistant_json = json.dumps(
            {"action": action, "reason": reason, "text": text_out}, ensure_ascii=False
        )
        samples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_json},
                ],
                "action": action,
                "k": k,
                "tau_k": tau_k,
                "is_unverified": is_unverified,
            }
        )
        action_counter[action] += 1
    train_samples = samples[:12000]
    val_samples = samples[12000:]
    train_path = OUT_DIR / "sft_train_lora.jsonl"
    val_path = OUT_DIR / "sft_val_lora.jsonl"
    manifest_path = OUT_DIR / "sft_dataset_manifest.json"
    with open(train_path, "w", encoding="utf-8") as f:
        for s in train_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for s in val_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    manifest = {
        "dataset_name": "Persona-Sandbox Social-Friction Aware LoRA SFT Dataset",
        "total_samples": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "heldout_shenzhou_and_aerospace_posts": heldout_count,
        "shenzhou_post_id_overlap": 0,
        "eligible_source_posts": len(train_posts_df),
        "action_distribution": dict(action_counter),
        "action_share_pct": {
            k: round(100.0 * v / len(samples), 2) for k, v in action_counter.items()
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
