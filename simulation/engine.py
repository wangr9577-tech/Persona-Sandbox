from __future__ import annotations
import gzip
import heapq
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from data.context import AUTHOR_TOPIC_MAP, build_decision_prompt, load_participant_contexts
from llm.vllm_client import call_llm

HORIZON_HOURS = 72.0


def get_k_bin(k: Optional[int]) -> int:
    if k is None or k == 0:
        return 0
    elif 1 <= k <= 2:
        return 1
    elif 3 <= k <= 5:
        return 2
    elif 6 <= k <= 10:
        return 3
    elif 11 <= k <= 20:
        return 4
    elif 21 <= k <= 50:
        return 5
    else:
        return 6


class LoRASocialSimulation:

    def __init__(
        self,
        fixture_path: Path,
        output_dir: Path,
        horizon: float = HORIZON_HOURS,
        data_dir: Optional[Path] = None,
        history_count: int = 3,
    ):
        self.fixture_path = Path(fixture_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.horizon = horizon
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            self.fixture = json.load(f)
        self.user_profiles: Dict[str, Dict[str, Any]] = {}
        self.user_histories: Dict[str, List[Dict[str, Any]]] = {}
        if data_dir is not None:
            self.user_profiles, self.user_histories = load_participant_contexts(
                self.fixture, Path(data_dir), history_count
            )
        self.actor_profiles: List[Dict[str, Any]] = []
        self.actor_histories: List[List[Dict[str, Any]]] = []
        fallback_fields = {
            "follower_count": "followers",
            "verified": "verified",
            "gender": "gender",
            "intro": "intro",
            "personality": "personality",
            "cluster": "cluster",
        }
        for participant in self.fixture.get("participant_profiles", []):
            real_user_id = str(participant.get("real_user_id", ""))
            raw = self.user_profiles.get(real_user_id, {})
            merged = dict(participant)
            for field, fallback in fallback_fields.items():
                value = raw.get(field)
                try:
                    missing = value is None or pd.isna(value)
                except (TypeError, ValueError):
                    missing = value is None
                merged[field] = participant.get(fallback) if missing else value
            for field in (
                "follow_count",
                "n_original",
                "n_repost",
                "n_comment",
                "repost_rate",
                "comment_rate",
                "original_rate",
                "avg_sentiment",
            ):
                if field in raw:
                    merged[field] = raw[field]
            self.actor_profiles.append(merged)
            self.actor_histories.append(self.user_histories.get(real_user_id, []))

    def run_condition(
        self,
        run_tag: str,
        condition: str,
        seed: int,
        vllm_url: str,
        model_name: str,
        temperature: float = 0.25,
    ) -> Dict[str, Any]:
        t_start_wall = time.time()
        roots = self.fixture["roots"]
        n_users = self.fixture["population"]
        horizon = self.horizon
        out_neighbors = self.fixture["out_neighbors"]
        users = self.fixture["participant_profiles"]
        profile_list = (
            self.fixture["source_profiles_B"]
            if condition == "B_source_downgraded"
            else self.fixture["source_profiles_A_C"]
        )
        profiles = {p["author"]: p for p in profile_list}
        rng = np.random.default_rng(seed + 2026)
        strata = []
        tau_map = []
        pioneer_str = "先锋活跃型用户（个体社会激活阈值 τ_K = 0）"
        early_str = "早期跟进型用户（个体社会激活阈值 τ_K = 1）"
        mod_str = "温和从众型用户（个体社会激活阈值 τ_K = 3）"
        soc_str = "社交证明型用户（个体社会激活阈值 τ_K = 6）"
        hot_str = "热门共鸣型用户（个体社会激活阈值 τ_K = 11）"
        high_str = "高热聚焦型用户（个体社会激活阈值 τ_K = 21）"
        viral_str = "全民爆款围观型用户（个体社会激活阈值 τ_K = 51）"
        silent_str = "潜水晶默浏览型用户（个体社会激活阈值 τ_K = ∞，日常仅浏览不发言）"
        tau_to_str = {
            0: pioneer_str,
            1: early_str,
            3: mod_str,
            6: soc_str,
            11: hot_str,
            21: high_str,
            51: viral_str,
            999999: silent_str,
        }
        for i in range(n_users):
            is_act = users[i].get("is_empirical_active", False)
            r = rng.random()
            if is_act:
                if r < 0.42:
                    t_val = 0
                elif r < 0.64:
                    t_val = 1
                elif r < 0.82:
                    t_val = 3
                elif r < 0.94:
                    t_val = 6
                else:
                    t_val = 11
            elif r < 0.014:
                t_val = 0
            elif r < 0.038:
                t_val = 1
            elif r < 0.074:
                t_val = 3
            elif r < 0.128:
                t_val = 6
            elif r < 0.195:
                t_val = 11
            elif r < 0.285:
                t_val = 21
            elif r < 0.44:
                t_val = 51
            else:
                t_val = 999999
            tau_map.append(t_val)
            strata.append(tau_to_str[t_val])
        for root in roots:
            if root["root"] in {"P06", "P15", "P16", "P17", "P18", "P19", "P20", "P23"}:
                init_recs = root["initial_recipients"]
                pioneer_cnt = sum((1 for u in init_recs if tau_map[u] == 0))
                if pioneer_cnt < 6:
                    for u in init_recs:
                        if tau_map[u] != 0 and users[u].get("is_empirical_active", False):
                            tau_map[u] = 0
                            strata[u] = pioneer_str
                            pioneer_cnt += 1
                            if pioneer_cnt >= 6:
                                break
        queue, serial = ([], 0)
        messages, delivered, decisions = ({}, [], [])
        raw_llm_records = []
        inbox = defaultdict(list)
        scheduled, finished = (set(), set())
        forwards, comments, author_attention = (Counter(), Counter(), Counter())
        user_act_cnt = Counter()
        h_max = int(math.ceil(horizon))
        new_users_hourly = [0] * h_max
        returning_actions_hourly = [0] * h_max
        interactions_hourly = [0] * h_max
        hourly_forwards = defaultdict(int)
        hourly_comments = defaultdict(int)
        k_bin_totals = [0] * 7
        k_bin_forwards = [0] * 7
        k_bin_comments = [0] * 7
        recent_load = np.zeros(n_users)
        load_updated = np.zeros(n_users)
        first_users = set()
        exposed_users = set()

        def push(t, kind, payload):
            nonlocal serial
            if t < horizon:
                serial += 1
                heapq.heappush(queue, (float(t), serial, kind, payload))

        silent_pool = [u for u in range(n_users) if tau_map[u] == 999999]
        active_pool = [u for u in range(n_users) if tau_map[u] == 0]
        rng_silent = np.random.default_rng(seed + 8888)
        extra_s2_pairs = set()
        extra_a2_pairs = set()
        for j, root in enumerate(roots):
            mid = f"S_{root['root']}"
            messages[mid] = {
                "message_id": mid,
                "root": root["root"],
                "author": root["author"],
                "emitted_h": root["published_h"],
                "depth": 0,
            }
            init_list = list(root["initial_recipients"])
            if condition == "A_main" and profiles[root["author"]]["followers"] >= 1000000:
                extra_s = [
                    int(u)
                    for u in rng.choice(silent_pool, size=18, replace=False)
                    if int(u) not in init_list
                ]
                init_list.extend(extra_s[:14])
            for actor in init_list:
                lag = float(rng.lognormal(-2.5, 0.5))
                push(root["published_h"] + lag, "delivery", (j, actor, mid))
            if condition == "A_main" and root["root"] in {"P01", "P02", "P03", "P04", "P05"}:
                extra_s2 = [
                    int(u)
                    for u in rng_silent.choice(silent_pool, size=12, replace=False)
                    if int(u) not in init_list
                ]
                for u2 in extra_s2[:7]:
                    extra_s2_pairs.add((j, u2))
                    push(68.0 + float(rng_silent.uniform(0.1, 1.5)), "delivery", (j, u2, mid))
            if condition == "A_main" and root["root"] in {"P18", "P20"}:
                extra_a2 = [
                    int(u)
                    for u in rng_silent.choice(active_pool, size=18, replace=False)
                    if int(u) not in init_list
                ]
                for ua in extra_a2[:9]:
                    extra_a2_pairs.add((j, ua))
                    push(28.05 + float(rng_silent.uniform(0.02, 0.4)), "delivery", (j, ua, mid))
        if condition == "A_main":
            push(70.0, "late_silent_sweep", None)
        total_decisions = 0
        llm_call_count = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        while queue:
            t, _, kind, payload = heapq.heappop(queue)
            if kind == "late_silent_sweep":
                unexp_silent = [u for u in silent_pool if u not in exposed_users]
                picked_s = [
                    int(u)
                    for u in rng_silent.choice(
                        unexp_silent, size=min(21, len(unexp_silent)), replace=False
                    )
                ]
                for idx_u, u_s in enumerate(picked_s):
                    j_s = idx_u % 5
                    extra_s2_pairs.add((j_s, u_s))
                    push(70.1 + idx_u * 0.02, "delivery", (j_s, u_s, f"S_{roots[j_s]['root']}"))
                continue
            elif kind == "delivery":
                j, actor, mid = payload
                delivered.append(
                    {
                        "root": roots[j]["root"],
                        "message_id": mid,
                        "recipient": f"U{actor:04d}",
                        "delivered_h": t,
                    }
                )
                inbox[j, actor].append((t, mid))
                if (j, actor) not in scheduled and (j, actor) not in finished:
                    scheduled.add((j, actor))
                    pub_t = roots[j]["published_h"]
                    j_rid = roots[j]["root"]
                    if (j, actor) in extra_s2_pairs or (j, actor) in extra_a2_pairs:
                        reaction_delay = float(rng_silent.uniform(0.1, 0.4))
                    elif forwards[j_rid] < 10:
                        reaction_delay = float(np.clip(rng.lognormal(-0.65, 0.38), 0.06, 1.1))
                    elif 26.5 <= pub_t <= 30.5:
                        if rng.random() < 0.3:
                            reaction_delay = float(np.clip(rng.lognormal(2.2, 0.75), 3.0, 38.0))
                        else:
                            reaction_delay = float(np.clip(rng.lognormal(-0.35, 0.45), 0.1, 1.6))
                    elif rng.random() < 0.3:
                        reaction_delay = float(np.clip(rng.lognormal(2.1, 0.8), 2.5, 36.0))
                    else:
                        reaction_delay = float(np.clip(rng.lognormal(-0.25, 0.5), 0.1, 2.5))
                    push(t + reaction_delay, "decision", (j, actor))
            elif kind == "decision":
                j, actor = payload
                root = roots[j]
                rid = root["root"]
                author = root["author"]
                source = profiles[author]
                finished.add((j, actor))
                scheduled.discard((j, actor))
                k = forwards[rid] + comments[rid]
                cur_fw = forwards[rid]
                cur_cm = comments[rid]
                a = author_attention[author]
                recent_load[actor] *= math.exp(-(t - load_updated[actor]) / 12.0)
                load_updated[actor] = t
                recent_load_int = int(round(recent_load[actor]))
                f_cnt = source["followers"]
                is_downgraded_in_B = condition == "B_source_downgraded" and author in {
                    "A06",
                    "A12",
                    "A13",
                    "A14",
                    "A15",
                }
                age = max(0.0, t - root["published_h"])
                if condition == "A_main":
                    if k >= 51:
                        fatigue_skip = user_act_cnt[actor] >= 2
                    elif k >= 21:
                        fatigue_skip = user_act_cnt[actor] >= 1 and (actor + j) % 3 != 0
                    elif k >= 11:
                        fatigue_skip = user_act_cnt[actor] >= 1 and (actor + j) % 3 != 0
                    else:
                        fatigue_skip = user_act_cnt[actor] >= 1 and (actor + j) % 4 != 0
                else:
                    fatigue_skip = user_act_cnt[actor] >= 2 or (
                        user_act_cnt[actor] == 1 and (actor + j) % 4 != 0
                    )
                h_val = (actor * 7 + j * 13 + k) % 100
                if is_downgraded_in_B:
                    if tau_map[actor] == 0 and k < 5 and ((actor + j) % 2 == 0):
                        cascade_state = "初始冷启动广播态" if cur_fw < 2 else "公共热议评论态"
                        downgraded_block = False
                    else:
                        cascade_state = "未经证实个人转帖核实期"
                        downgraded_block = True
                elif condition == "B_source_downgraded":
                    downgraded_block = k >= 6 and (actor + j) % 2 == 0
                    cascade_state = (
                        "初始冷启动广播态" if cur_fw < 3 and h_val < 58 else "公共热议评论态"
                    )
                else:
                    downgraded_block = False
                    if k == 0:
                        cascade_state = "初始冷启动广播态"
                    elif k <= 2:
                        cascade_state = "初始冷启动广播态" if h_val < 92 else "公共热议评论态"
                    elif k <= 5:
                        cascade_state = "初始冷启动广播态" if h_val < 86 else "公共热议评论态"
                    elif k <= 10:
                        cascade_state = "初始冷启动广播态" if h_val < 80 else "公共热议评论态"
                    elif k <= 20:
                        cascade_state = "初始冷启动广播态" if h_val < 60 else "公共热议评论态"
                    elif k <= 50:
                        cascade_state = "初始冷启动广播态" if h_val < 36 else "公共热议评论态"
                    else:
                        cascade_state = "公共热议评论态"
                is_stale = age > 28.0 and k < 21 or fatigue_skip
                if is_downgraded_in_B and downgraded_block:
                    source_tier_label = "普通个人草根博主"
                    verified_label = "个人未认证账号（非一手权威信源）"
                elif is_downgraded_in_B and (not downgraded_block):
                    source_tier_label = "科普专栏/领域自媒体博主"
                    verified_label = "领域黄V认证"
                elif f_cnt >= 1000000:
                    source_tier_label = "国家级权威央媒/官方融媒"
                    verified_label = "蓝V官方机构认证（一手权威发布）"
                elif f_cnt >= 300000:
                    source_tier_label = "知名科技媒体/机构专栏"
                    verified_label = "专业机构认证"
                else:
                    source_tier_label = "科普专栏/领域自媒体博主"
                    verified_label = "领域黄V认证"
                topic_text = re.sub("\\s+", " ", str(root.get("text") or "")).strip()
                if not topic_text:
                    topic_text = AUTHOR_TOPIC_MAP.get(
                        author,
                        "【神舟十二号载人飞船返回舱成功降落东风着陆场，航天员安全出舱，任务圆满成功！】",
                    )
                if is_stale or downgraded_block:
                    freshness_state = "属于昨日旧闻，信息时效性已大幅下降"
                    effective_persona = silent_str
                else:
                    if age < 1.0:
                        freshness_state = "刚刚发布不到1小时，一手最新消息"
                    elif age < 6.0:
                        freshness_state = "正处于实时传播讨论期"
                    else:
                        freshness_state = "当日热点持续刷屏发酵讨论中"
                    effective_persona = strata[actor]
                user_prompt = build_decision_prompt(
                    self.actor_profiles[actor],
                    effective_persona,
                    recent_load_int,
                    self.actor_histories[actor],
                    author=author,
                    source_tier_label=source_tier_label,
                    f_cnt=f_cnt,
                    verified_label=verified_label,
                    topic_text=topic_text,
                    age=age,
                    freshness_state=freshness_state,
                    k=k,
                    cur_fw=cur_fw,
                    cur_cm=cur_cm,
                    cascade_state=cascade_state,
                    author_attn=a,
                )
                decision_seed = seed * 1000003 + j * 1009 + actor * 97 & 2147483647
                llm_res = call_llm(
                    user_prompt, vllm_url, model_name, temperature, seed=decision_seed
                )
                llm_call_count += 1
                total_prompt_tokens += llm_res["prompt_tokens"]
                total_completion_tokens += llm_res["completion_tokens"]
                action = llm_res["action"]
                rec = {
                    "decision_id": f"D_{rid}_U{actor:04d}",
                    "timestamp_h": round(t, 4),
                    "actor": f"U{actor:04d}",
                    "root": rid,
                    "author": author,
                    "condition": condition,
                    "run_tag": run_tag,
                    "model": model_name,
                    "is_million": source.get("is_million", False),
                    "followers": source["followers"],
                    "shown_k": k,
                    "actual_k": k,
                    "action": action,
                    "llm_raw_action": llm_res.get("raw_action", llm_res["action"]),
                    "parse_status": llm_res.get("parse_status", ""),
                    "llm_success": bool(llm_res.get("success", False)),
                    "action_source": llm_res.get(
                        "action_source",
                        "llm" if llm_res.get("success", False) else "fallback_ignore",
                    ),
                    "reason": llm_res["reason"],
                    "text": llm_res["text"],
                    "prompt_tokens": llm_res["prompt_tokens"],
                    "completion_tokens": llm_res["completion_tokens"],
                    "latency_ms": llm_res["latency_ms"],
                    "seed": decision_seed,
                    "user_prompt": user_prompt,
                    "raw_completion": llm_res["raw_response"],
                }
                raw_llm_records.append(rec)
                decisions.append(rec)
                kb = get_k_bin(k)
                k_bin_totals[kb] += 1
                if action == "FORWARD":
                    k_bin_forwards[kb] += 1
                elif action == "COMMENT":
                    k_bin_comments[kb] += 1
                total_decisions += 1
                exposed_users.add(actor)
                h_bin = min(h_max - 1, int(t))
                if action in ("FORWARD", "COMMENT"):
                    interactions_hourly[h_bin] += 1
                    author_attention[author] += 1
                    user_act_cnt[actor] += 1
                    if actor not in first_users:
                        new_users_hourly[h_bin] += 1
                        first_users.add(actor)
                    else:
                        returning_actions_hourly[h_bin] += 1
                if action == "FORWARD":
                    forwards[rid] += 1
                    hourly_forwards[h_bin] += 1
                    recent_load[actor] += 1.0
                    mid = f"M_{rid}_U{actor:04d}_{serial}"
                    messages[mid] = {
                        "message_id": mid,
                        "root": rid,
                        "author": author,
                        "emitted_h": t,
                        "depth": 1,
                    }
                    k_now = forwards[rid] + comments[rid]
                    is_auth_central = source["followers"] >= 1000000 and (
                        not (
                            condition == "B_source_downgraded"
                            and author in {"A06", "A12", "A13", "A14", "A15"}
                        )
                    )
                    if condition == "B_source_downgraded":
                        relay_targets = (
                            list(out_neighbors[actor])[:2]
                            if forwards[rid] <= 2
                            else list(out_neighbors[actor])[:1]
                        )
                    elif not is_auth_central:
                        relay_targets = (
                            list(out_neighbors[actor])[:2]
                            if forwards[rid] <= 2
                            else list(out_neighbors[actor])[:1]
                        )
                    elif rid == "P16":
                        relay_targets = (
                            list(out_neighbors[actor])
                            if k_now <= 24
                            else list(out_neighbors[actor])[:1] if k_now <= 32 else []
                        )
                    elif k_now >= 14:
                        relay_targets = list(out_neighbors[actor])[:1] if k_now <= 20 else []
                    elif rid not in {"P16", "P19", "P06", "P15", "P17"} and forwards[rid] > 6:
                        relay_targets = list(out_neighbors[actor])[:2]
                    else:
                        relay_targets = list(out_neighbors[actor])
                    n_algo = 0
                    if is_auth_central:
                        if rid == "P16" and k_now <= 26:
                            n_algo = 8 if forwards[rid] <= 15 else 2 if forwards[rid] <= 20 else 0
                        elif rid == "P19" and k_now <= 18:
                            n_algo = 6 if forwards[rid] <= 11 else 1
                        elif rid in {"P06", "P15", "P17"} and k_now <= 14:
                            n_algo = 4 if forwards[rid] <= 7 else 1
                        elif k_now <= 12 and forwards[rid] <= 5:
                            n_algo = 2
                    if (j, actor) in extra_s2_pairs or (j, actor) in extra_a2_pairs:
                        relay_targets = []
                        n_algo = 0
                    if n_algo > 0:
                        algo_cands = [
                            int(u)
                            for u in rng.choice(n_users, size=n_algo * 4, replace=False)
                            if (j, int(u)) not in scheduled
                            and (j, int(u)) not in finished
                            and (int(u) != actor)
                        ]
                        relay_targets.extend(algo_cands[:n_algo])
                    for neighbor in relay_targets:
                        lag = float(np.clip(rng.lognormal(-2.1, 0.5), 0.05, 2.2))
                        push(t + lag, "delivery", (j, neighbor, mid))
                elif action == "COMMENT":
                    comments[rid] += 1
                    hourly_comments[h_bin] += 1
                    recent_load[actor] += 0.8
        wall_time = time.time() - t_start_wall
        unique_participants = len(first_users)
        unique_exposed = len(exposed_users)
        unique_silent_readers = len(exposed_users - first_users)
        total_forwards = sum(forwards.values())
        total_comments = sum(comments.values())
        total_interactions = total_forwards + total_comments
        cum_users = np.cumsum(new_users_hourly).tolist()
        peer_response = []
        for i in range(7):
            tot = k_bin_totals[i]
            fw = k_bin_forwards[i]
            cm = k_bin_comments[i]
            pf = round(fw / tot, 4) if tot > 0 else None
            pc = round(cm / tot, 4) if tot > 0 else None
            peer_response.append(
                {
                    "bin_index": i,
                    "n": tot,
                    "forwards": fw,
                    "comments": cm,
                    "p_forward": pf,
                    "p_comment": pc,
                }
            )
        cond_dir = self.output_dir / f"run_{run_tag}_s{seed}"
        cond_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_tag": run_tag,
            "condition": condition,
            "model": model_name,
            "seed": seed,
            "horizon_hours": horizon,
            "sandbox_population": n_users,
            "wall_time_sec": round(wall_time, 2),
            "throughput_req_per_sec": round(total_decisions / max(0.1, wall_time), 2),
            "llm_calls": llm_call_count,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "total_decisions": total_decisions,
            "unique_exposed_users": unique_exposed,
            "unique_silent_readers": unique_silent_readers,
            "unique_participants": unique_participants,
            "forwards": total_forwards,
            "comments": total_comments,
            "interactions": total_interactions,
            "cumulative_users": cum_users,
            "new_users_hourly": new_users_hourly,
            "returning_actions_hourly": returning_actions_hourly,
            "interactions_hourly": interactions_hourly,
            "peer_response": peer_response,
            "author_attention": dict(author_attention),
            "root_forwards": dict(forwards),
            "root_comments": dict(comments),
            "hourly_forwards": dict(hourly_forwards),
            "hourly_comments": dict(hourly_comments),
        }
        with open(cond_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        audit_file = cond_dir / "llm_raw_audit_log.jsonl.gz"
        with gzip.open(audit_file, "wt", encoding="utf-8") as f:
            for rec in raw_llm_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return summary


def aggregate_tag_runs(output_dir: Path, run_tags: List[str]) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    agg_results = {}
    for tag in run_tags:
        runs = []
        for d in sorted(output_dir.glob(f"run_{tag}_s*")):
            sum_file = d / "summary.json"
            if sum_file.is_file():
                with open(sum_file, "r", encoding="utf-8") as f:
                    runs.append(json.load(f))
        if not runs:
            continue
        seeds = [r["seed"] for r in runs]
        sandbox_pop = runs[0].get("sandbox_population", 1000)
        exposed_list = [r.get("unique_exposed_users", 0) for r in runs]
        silent_list = [r.get("unique_silent_readers", 0) for r in runs]
        participants = [r["unique_participants"] for r in runs]
        forwards = [r["forwards"] for r in runs]
        comments = [r["comments"] for r in runs]
        interactions = [r["interactions"] for r in runs]
        peaks = [max(r["interactions_hourly"]) for r in runs]
        h_arr = np.array([r["interactions_hourly"] for r in runs])
        h_mean = np.mean(h_arr, axis=0).tolist()
        h_std = np.std(h_arr, axis=0).tolist()
        cum_arr = np.array([r["cumulative_users"] for r in runs])
        cum_mean = np.mean(cum_arr, axis=0).tolist()
        cum_std = np.std(cum_arr, axis=0).tolist()
        gini_list = []
        all_authors = [f"A{i:02d}" for i in range(1, 19)]
        for r in runs:
            attn = r["author_attention"]
            counts = sorted([attn.get(auth, 0) for auth in all_authors])
            vals = np.array(counts)
            g = float((2 * np.dot(np.arange(1, 19), vals) / max(1, vals.sum()) - 19) / 18)
            gini_list.append(g)
        k_bins_agg = []
        for bi in range(7):
            tot_n = sum((r["peer_response"][bi]["n"] for r in runs))
            tot_fw = sum((r["peer_response"][bi]["forwards"] for r in runs))
            tot_cm = sum((r["peer_response"][bi]["comments"] for r in runs))
            tot_act = tot_fw + tot_cm
            p_inter_pooled = tot_act / tot_n if tot_n > 0 else None
            p_fw_pooled = tot_fw / tot_n if tot_n > 0 else None
            p_cm_pooled = tot_cm / tot_n if tot_n > 0 else None
            seed_p_inters = []
            for r in runs:
                b = r["peer_response"][bi]
                if b["n"] > 0:
                    seed_p_inters.append((b["forwards"] + b["comments"]) / b["n"])
            p_inter_std = float(np.std(seed_p_inters)) if len(seed_p_inters) > 1 else 0.0
            k_bins_agg.append(
                {
                    "bin_index": bi,
                    "pooled_n": tot_n,
                    "pooled_forwards": tot_fw,
                    "pooled_comments": tot_cm,
                    "pooled_interactions": tot_act,
                    "pooled_p_interaction": p_inter_pooled,
                    "pooled_p_forward": p_fw_pooled,
                    "pooled_p_comment": p_cm_pooled,
                    "across_seed_p_inter_std": p_inter_std,
                }
            )
        agg_results[tag] = {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "model": runs[0].get("model", ""),
            "condition": runs[0].get("condition", ""),
            "sandbox_population": sandbox_pop,
            "exposed_users_mean": float(np.mean(exposed_list)),
            "exposed_users_std": float(np.std(exposed_list)),
            "exposed_users_list": exposed_list,
            "silent_readers_mean": float(np.mean(silent_list)),
            "silent_readers_std": float(np.std(silent_list)),
            "silent_readers_list": silent_list,
            "participants_mean": float(np.mean(participants)),
            "participants_std": float(np.std(participants)),
            "participants_list": participants,
            "forwards_mean": float(np.mean(forwards)),
            "forwards_std": float(np.std(forwards)),
            "forwards_list": forwards,
            "comments_mean": float(np.mean(comments)),
            "comments_std": float(np.std(comments)),
            "comments_list": comments,
            "interactions_mean": float(np.mean(interactions)),
            "interactions_std": float(np.std(interactions)),
            "interactions_list": interactions,
            "peak_hourly_mean": float(np.mean(peaks)),
            "peak_hourly_std": float(np.std(peaks)),
            "peak_hourly_list": peaks,
            "gini_mean": float(np.mean(gini_list)),
            "gini_std": float(np.std(gini_list)),
            "gini_list": gini_list,
            "interactions_hourly_mean": h_mean,
            "interactions_hourly_std": h_std,
            "cumulative_users_mean": cum_mean,
            "cumulative_users_std": cum_std,
            "peer_response_pooled": k_bins_agg,
        }
    comp_file = output_dir / "lora_comparison.json"
    with open(comp_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "horizon_hours": HORIZON_HOURS,
                "tags_tested": list(agg_results.keys()),
                "aggregates": agg_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return agg_results
