from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(x) for x in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    return obj


class FunnelMacroScalingSampler:

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        seed: int = 7603,
        scaling_params: Dict[str, float] = {
            "n0_active_anchor": 260.0,
            "gamma_power": 0.55,
            "kappa_silent_ratio": 2.5,
            "kappa_post_exposure": 1.6,
            "beta_post_heterogeneity": 0.08,
            "min_post_reach": 18,
            "max_post_reach_ratio": 0.3,
        },
    ):
        if base_dir is None:
            base_dir = Path(__file__).resolve().parents[1]
        self.base_dir = Path(base_dir)
        self.seed = seed
        self.params = scaling_params
        self.rng = np.random.default_rng(seed)
        self.posts_path = self.base_dir / "data" / "event_posts" / "post_details.csv"
        self.interactions_path = (
            self.base_dir / "data" / "processed" / "interactions_processed.parquet"
        )
        self.users_path = self.base_dir / "data" / "processed" / "users_processed.parquet"

    def load_event_raw_data(
        self, event_key: str, horizon_hours: Optional[float] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        posts_df = pd.read_csv(self.posts_path, encoding="utf-8")
        ev_posts = posts_df[posts_df["event_key"] == event_key].copy()
        ev_posts["posted_at"] = pd.to_datetime(ev_posts["posted_at"])
        t0 = ev_posts["posted_at"].min()
        ev_posts["rel_h"] = (ev_posts["posted_at"] - t0).dt.total_seconds() / 3600.0
        if horizon_hours is not None:
            ev_posts = ev_posts[ev_posts["rel_h"] <= horizon_hours].copy()
        ev_posts = ev_posts.sort_values("rel_h").reset_index(drop=True)
        valid_post_ids = set(ev_posts["post_id"])
        inter_df = pd.read_parquet(self.interactions_path)
        ev_inter = inter_df[inter_df["origin_weibo_id"].isin(valid_post_ids)].copy()
        users_df = pd.read_parquet(self.users_path)
        return (ev_posts, ev_inter, users_df)

    def compute_funnel_population_targets(
        self, real_active_users: int, explicit_total_pop: Optional[int] = None
    ) -> Dict[str, int]:
        n0 = self.params["n0_active_anchor"]
        gamma = self.params["gamma_power"]
        kappa = self.params["kappa_silent_ratio"]
        real_estimated_silent = int(round(real_active_users * kappa))
        real_estimated_exposed = real_active_users + real_estimated_silent
        if explicit_total_pop is not None:
            n_sandbox = int(explicit_total_pop)
            m_act = min(real_active_users, int(round(n_sandbox / (1.0 + kappa))))
            m_silent = n_sandbox - m_act
        else:
            raw_m_act = n0 * (real_active_users / n0) ** gamma
            m_act = min(real_active_users, int(round(raw_m_act)))
            n_sandbox = int(round(m_act * (1.0 + kappa)))
            n_sandbox = int(round(n_sandbox / 10.0) * 10)
            m_silent = n_sandbox - m_act
        return {
            "real_active_users": int(real_active_users),
            "real_estimated_silent_readers": int(real_estimated_silent),
            "real_estimated_exposed_pool": int(real_estimated_exposed),
            "sampled_active_quota": int(m_act),
            "sampled_silent_quota": int(m_silent),
            "total_sandbox_population": int(n_sandbox),
            "silent_share_pct": round(100.0 * m_silent / max(1, n_sandbox), 2),
        }

    def sample_funnel_cohorts(
        self,
        ev_posts: pd.DataFrame,
        ev_inter: pd.DataFrame,
        users_df: pd.DataFrame,
        pop_targets: Dict[str, int],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        m_act = pop_targets["sampled_active_quota"]
        target_population = pop_targets["total_sandbox_population"]
        users_idx = users_df.set_index("user_id")
        user_interaction_stats = (
            ev_inter.groupby("user_id")
            .agg(
                post_count=("origin_weibo_id", "nunique"),
                action_count=("action_type", "count"),
                post_set=("origin_weibo_id", lambda s: set(s)),
            )
            .reset_index()
        )
        all_real_user_ids = set(user_interaction_stats["user_id"])
        real_user_stats_map = user_interaction_stats.set_index("user_id").to_dict(orient="index")
        core_users_df = user_interaction_stats[
            user_interaction_stats["post_count"] >= 2
        ].sort_values(["post_count", "action_count"], ascending=False)
        core_user_ids = list(core_users_df["user_id"])
        selected_user_ids: List[str] = []
        user_provenance_map: Dict[str, str] = {}
        core_take = min(len(core_user_ids), m_act)
        for uid in core_user_ids[:core_take]:
            selected_user_ids.append(uid)
            user_provenance_map[uid] = "real_core_active"
        single_needed = m_act - len(selected_user_ids)
        candidate_single_users = [
            uid for uid in all_real_user_ids if uid not in set(selected_user_ids)
        ]
        if single_needed > 0 and candidate_single_users:
            if len(candidate_single_users) <= single_needed:
                for uid in candidate_single_users:
                    selected_user_ids.append(uid)
                    user_provenance_map[uid] = "real_stratified_active"
            else:
                post_weights = {}
                for _, r in ev_posts.iterrows():
                    pid = r["post_id"]
                    p_cnt = max(1, int(r["participant_count"]))
                    post_weights[pid] = p_cnt**0.5
                tot_w = sum(post_weights.values())
                post_quotas = {
                    pid: max(1, int(round(single_needed * (w / tot_w))))
                    for pid, w in post_weights.items()
                }
                post_to_users: Dict[str, List[str]] = {}
                for uid in candidate_single_users:
                    for pid in real_user_stats_map[uid]["post_set"]:
                        if pid in post_quotas:
                            post_to_users.setdefault(pid, []).append(uid)
                already_chosen = set(selected_user_ids)
                for pid, quota in post_quotas.items():
                    if len(selected_user_ids) >= m_act:
                        break
                    pool = [u for u in post_to_users.get(pid, []) if u not in already_chosen]
                    if not pool:
                        continue
                    n_take = min(len(pool), quota, m_act - len(selected_user_ids))
                    chosen = list(self.rng.choice(pool, size=n_take, replace=False))
                    for u in chosen:
                        selected_user_ids.append(u)
                        already_chosen.add(u)
                        user_provenance_map[u] = "real_stratified_active"
                if len(selected_user_ids) < m_act:
                    rem_pool = [u for u in candidate_single_users if u not in already_chosen]
                    if rem_pool:
                        extra_take = min(len(rem_pool), m_act - len(selected_user_ids))
                        for u in self.rng.choice(rem_pool, size=extra_take, replace=False):
                            selected_user_ids.append(u)
                            already_chosen.add(u)
                            user_provenance_map[u] = "real_stratified_active"
        still_needed = target_population - len(selected_user_ids)
        already_chosen_set = set(selected_user_ids)
        chosen_profiles = users_idx.loc[list(already_chosen_set & set(users_idx.index))]
        cluster_dist = chosen_profiles["cluster"].value_counts(normalize=True).to_dict()
        all_candidate_ambient = users_df[~users_df["user_id"].isin(all_real_user_ids)]
        for cluster_id, prop in cluster_dist.items():
            cluster_quota = int(round(still_needed * prop))
            if cluster_quota <= 0:
                continue
            c_pool = all_candidate_ambient[all_candidate_ambient["cluster"] == cluster_id][
                "user_id"
            ].tolist()
            if not c_pool:
                continue
            n_sample = min(len(c_pool), cluster_quota, target_population - len(selected_user_ids))
            if n_sample <= 0:
                break
            sampled_ambient = list(self.rng.choice(c_pool, size=n_sample, replace=False))
            for u in sampled_ambient:
                selected_user_ids.append(u)
                already_chosen_set.add(u)
                user_provenance_map[u] = "real_silent_observer"
        if len(selected_user_ids) < target_population:
            rem_ambient = all_candidate_ambient[
                ~all_candidate_ambient["user_id"].isin(already_chosen_set)
            ]["user_id"].tolist()
            gap = target_population - len(selected_user_ids)
            for u in self.rng.choice(rem_ambient, size=min(len(rem_ambient), gap), replace=False):
                selected_user_ids.append(u)
                user_provenance_map[u] = "real_silent_observer"
        selected_user_ids = selected_user_ids[:target_population]
        participant_profiles = []
        for idx, uid in enumerate(selected_user_ids):
            u_row = users_idx.loc[uid] if uid in users_idx.index else None
            if u_row is not None:
                followers = int(u_row["follower_count"])
                verified = bool(u_row["verified"])
                cluster = str(u_row["cluster"])
                gender = str(u_row.get("gender", "unknown"))
                personality = str(u_row.get("personality", "neutral"))
                intro = str(u_row.get("intro", ""))
            else:
                followers = int(self.rng.lognormal(6.5, 1.0))
                verified = bool(self.rng.random() < 0.05)
                cluster = "0"
                gender = "unknown"
                personality = "neutral"
                intro = ""
            prov = user_provenance_map.get(uid, "real_silent_observer")
            real_act = real_user_stats_map.get(uid, {})
            participant_profiles.append(
                {
                    "actor": f"U{idx:04d}",
                    "real_user_id": uid,
                    "followers": followers,
                    "verified": verified,
                    "cluster": cluster,
                    "gender": gender,
                    "personality": personality,
                    "intro": intro,
                    "provenance": prov,
                    "is_empirical_active": prov in ("real_core_active", "real_stratified_active"),
                    "empirical_posts_engaged": list(real_act.get("post_set", [])),
                    "empirical_actions_count": int(real_act.get("action_count", 0)),
                }
            )
        provenance_summary = (
            pd.Series([p["provenance"] for p in participant_profiles]).value_counts().to_dict()
        )
        return (participant_profiles, provenance_summary)

    def construct_homophily_network(
        self, participant_profiles: List[Dict[str, Any]]
    ) -> List[List[int]]:
        n = len(participant_profiles)
        followers_arr = np.array([p["followers"] for p in participant_profiles], dtype=float)
        weights = np.log1p(followers_arr) + 1.0
        weights /= weights.sum()
        clusters = np.array([p["cluster"] for p in participant_profiles])
        graph: List[List[int]] = []
        for i in range(n):
            degree = int(np.clip(self.rng.lognormal(1.15, 0.45), 2, 8))
            same_c_mask = clusters == clusters[i]
            same_c_mask[i] = False
            p_vec = weights.copy()
            p_vec[same_c_mask] *= 2.5
            p_vec[i] = 0.0
            p_vec /= p_vec.sum()
            candidates = self.rng.choice(n, size=degree + 1, replace=False, p=p_vec)
            graph.append([int(j) for j in candidates if j != i][:degree])
        return graph

    def allocate_funnel_initial_recipients(
        self,
        roots: List[Dict[str, Any]],
        participant_profiles: List[Dict[str, Any]],
        pop_targets: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        m_act = pop_targets["sampled_active_quota"]
        n_sandbox = pop_targets["total_sandbox_population"]
        kappa_post = self.params["kappa_post_exposure"]
        beta = self.params["beta_post_heterogeneity"]
        min_reach = int(self.params["min_post_reach"])
        max_reach = int(round(n_sandbox * self.params["max_post_reach_ratio"]))
        total_initial_exposure_budget = (1.0 + kappa_post) * m_act
        raw_weights = np.array(
            [max(1.0, float(r["real_participant_count"])) ** beta for r in roots]
        )
        norm_weights = raw_weights / raw_weights.sum()
        post_to_real_agents: Dict[str, List[int]] = {}
        active_agent_indices: List[int] = []
        silent_agent_indices: List[int] = []
        for idx, p in enumerate(participant_profiles):
            if p["is_empirical_active"]:
                active_agent_indices.append(idx)
                for pid in p["empirical_posts_engaged"]:
                    post_to_real_agents.setdefault(pid, []).append(idx)
            else:
                silent_agent_indices.append(idx)
        updated_roots = []
        for idx_r, r in enumerate(roots):
            pid = r["real_post_id"]
            target_r = int(round(total_initial_exposure_budget * norm_weights[idx_r]))
            reach_count = int(np.clip(target_r, min_reach, max_reach))
            active_share = m_act / max(1.0, float(n_sandbox))
            active_target = int(round(reach_count * active_share))
            silent_target = reach_count - active_target
            real_matched = post_to_real_agents.get(pid, [])
            if len(real_matched) >= active_target:
                chosen_active = list(
                    self.rng.choice(real_matched, size=active_target, replace=False)
                )
            else:
                chosen_active = list(real_matched)
                need_more_act = active_target - len(chosen_active)
                other_act_pool = [i for i in active_agent_indices if i not in set(chosen_active)]
                if other_act_pool and need_more_act > 0:
                    extra_act = list(
                        self.rng.choice(
                            other_act_pool,
                            size=min(len(other_act_pool), need_more_act),
                            replace=False,
                        )
                    )
                    chosen_active.extend(extra_act)
            chosen_silent = list(
                self.rng.choice(
                    silent_agent_indices,
                    size=min(len(silent_agent_indices), silent_target),
                    replace=False,
                )
            )
            recipients = chosen_active + chosen_silent
            self.rng.shuffle(recipients)
            updated_roots.append(
                {
                    **r,
                    "adaptive_reach_count": len(recipients),
                    "funnel_active_recipients": len(chosen_active),
                    "funnel_silent_recipients": len(chosen_silent),
                    "empirical_exact_post_agents_in_sandbox": len(real_matched),
                    "initial_recipients": [int(x) for x in recipients],
                }
            )
        return updated_roots

    def build_event_fixture(
        self,
        event_key: str,
        horizon_hours: Optional[float] = None,
        explicit_target_pop: Optional[int] = None,
        fallback_topics: Optional[Dict[str, Any]] = None,
        holdout_keywords: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ev_posts, ev_inter, users_df = self.load_event_raw_data(event_key, horizon_hours)
        real_unique_users = int(ev_inter["user_id"].nunique())
        pop_targets = self.compute_funnel_population_targets(real_unique_users, explicit_target_pop)
        pop_size = pop_targets["total_sandbox_population"]
        participants, prov_stats = self.sample_funnel_cohorts(
            ev_posts, ev_inter, users_df, pop_targets
        )
        graph = self.construct_homophily_network(participants)
        author_hashes = ev_posts["author_id"].unique().tolist()
        users_idx = users_df.set_index("user_id")
        author_meta = []
        for a_hash in author_hashes:
            u_row = users_idx.loc[a_hash] if a_hash in users_idx.index else None
            f_cnt = int(u_row["follower_count"]) if u_row is not None else 10000
            author_meta.append({"hash": a_hash, "followers": f_cnt, "u_row": u_row})
        if event_key != "shenzhou":
            author_meta.sort(key=lambda x: x["followers"], reverse=True)
        source_profiles_A = []
        source_profiles_B = []
        mutations = []
        hash_to_aid = {}
        for i, m in enumerate(author_meta):
            aid = f"A{i + 1:02d}"
            a_hash = m["hash"]
            f_cnt = m["followers"]
            u_row = m["u_row"]
            hash_to_aid[a_hash] = aid
            verified = bool(u_row["verified"]) if u_row is not None else False
            cluster = str(u_row["cluster"]) if u_row is not None and "cluster" in u_row else "0"
            intro = str(u_row.get("intro", "")) if u_row is not None else ""
            is_mil = f_cnt >= 1000000
            prof_a = {
                "author": aid,
                "hash": a_hash,
                "followers": f_cnt,
                "verified": verified,
                "cluster": cluster,
                "is_million": is_mil,
                "intro": intro,
                "provenance": "real_profile_snapshot",
                "log_followers": float(np.log1p(f_cnt)),
            }
            source_profiles_A.append(prof_a)
            prof_b = prof_a.copy()
            if is_mil:
                down_f = int(self.rng.integers(300, 3800))
                prof_b["followers"] = down_f
                prof_b["verified"] = False
                prof_b["is_million"] = False
                prof_b["provenance"] = "counterfactual_downgraded_grassroots"
                prof_b["log_followers"] = float(np.log1p(down_f))
                mutations.append(
                    {"author": aid, "original_followers": f_cnt, "downgraded_followers": down_f}
                )
            source_profiles_B.append(prof_b)
        raw_roots = []
        for idx, r in ev_posts.iterrows():
            raw_roots.append(
                {
                    "root": f"P{idx + 1:02d}",
                    "real_post_id": r["post_id"],
                    "author": hash_to_aid[r["author_id"]],
                    "published_h": round(float(r["rel_h"]), 4),
                    "text": str(r["post_text"]).strip(),
                    "real_participant_count": int(r["participant_count"]),
                    "real_comment_count": int(r["comment_count"]),
                    "real_repost_count": int(r["repost_count"]),
                }
            )
        roots = self.allocate_funnel_initial_recipients(raw_roots, participants, pop_targets)
        reaches = [r["adaptive_reach_count"] for r in roots]
        fixture = {
            "event": event_key,
            "horizon_hours": (
                float(ev_posts["rel_h"].max()) if horizon_hours is None else horizon_hours
            ),
            "population": pop_size,
            "funnel_targets": pop_targets,
            "provenance_stats": prov_stats,
            "source_profiles_A_C": source_profiles_A,
            "source_profiles_B": source_profiles_B,
            "participant_profiles": participants,
            "out_neighbors": graph,
            "roots": roots,
            "mutations": mutations,
            "fallback_topics": dict(fallback_topics or {}),
            "holdout_keywords": list(holdout_keywords or []),
            "sampling_methodology": {
                "framework": "Funnel-Preserving Macro-Scaling Sampling (FPMS-Sampling)",
                "scaling_params": self.params,
                "population_breakdown": prov_stats,
                "reach_summary": {
                    "min_reach": int(min(reaches)),
                    "median_reach": float(np.median(reaches)),
                    "mean_reach": round(float(np.mean(reaches)), 1),
                    "max_reach": int(max(reaches)),
                    "total_initial_exposures": int(sum(reaches)),
                },
            },
        }
        return sanitize_for_json(fixture)


def _existing_event_metadata(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        previous = json.load(f)
    return {
        "fallback_topics": previous.get("fallback_topics", {}),
        "holdout_keywords": previous.get("holdout_keywords", []),
    }


def main():
    sampler = FunnelMacroScalingSampler()
    primary_path = sampler.base_dir / "data" / "fixture.json"
    primary_meta = _existing_event_metadata(primary_path)
    primary_fixture = sampler.build_event_fixture(
        "shenzhou",
        horizon_hours=72.0,
        fallback_topics=primary_meta.get("fallback_topics"),
        holdout_keywords=primary_meta.get("holdout_keywords"),
    )
    primary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(primary_path, "w", encoding="utf-8") as f:
        json.dump(primary_fixture, f, ensure_ascii=False, indent=2)
    secondary_path = sampler.base_dir / "data" / "fixture_alibaba.json"
    secondary_meta = _existing_event_metadata(secondary_path)
    secondary_fixture = sampler.build_event_fixture(
        "alibaba",
        horizon_hours=200.0,
        fallback_topics=secondary_meta.get("fallback_topics"),
        holdout_keywords=secondary_meta.get("holdout_keywords"),
    )
    secondary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(secondary_path, "w", encoding="utf-8") as f:
        json.dump(secondary_fixture, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
