import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
logger = logging.getLogger("persona_sandbox.topology")


@dataclass
class CascadeNode:
    user_id: str
    parent_id: Optional[str]
    children: List[str] = field(default_factory=list)
    depth: int = 0
    timestamp: pd.Timestamp = None
    text: str = ""
    sentiment: float = 0.0
    action_type: str = "repost"


@dataclass
class CascadeTree:
    event_id: str
    root_user_id: str
    nodes: Dict[str, CascadeNode] = field(default_factory=dict)
    max_depth: int = 0
    avg_out_degree: float = 0.0

    def add_node(self, node: CascadeNode):
        self.nodes[node.user_id] = node
        if node.parent_id and node.parent_id in self.nodes:
            parent = self.nodes[node.parent_id]
            parent.children.append(node.user_id)
            node.depth = parent.depth + 1
            self.max_depth = max(self.max_depth, node.depth)

    @property
    def size(self) -> int:
        return len(self.nodes)

    def compute_stats(self):
        out_degrees = [len(n.children) for n in self.nodes.values()]
        self.avg_out_degree = np.mean(out_degrees) if out_degrees else 0.0
        self.max_depth = max(n.depth for n in self.nodes.values())


class TopologyInferrer:
    def __init__(
        self,
        time_window_minutes: int = 5,
        semantic_threshold: float = 0.6,
        fallback_time_proximity: bool = True,
        embedding_model_name: str = "BAAI/bge-small-zh-v1.5",
    ):
        self.time_window = pd.Timedelta(minutes=time_window_minutes)
        self.semantic_threshold = semantic_threshold
        self.fallback_time_proximity = fallback_time_proximity
        self.embedding_model_name = embedding_model_name
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self.embedding_model_name)
            except Exception as e:
                logger.warning(f"Cannot load embedding model ({e}); using random embeddings")
                self._embedder = None
        return self._embedder

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        model = self._get_embedder()
        if model is not None:
            return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        else:
            rng = np.random.RandomState(42)
            return rng.randn(len(texts), 512).astype(np.float32)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def infer_cascades(
        self, interactions_df: pd.DataFrame, posts_df: pd.DataFrame
    ) -> Dict[str, CascadeTree]:
        event_groups = interactions_df.groupby("origin_weibo_id")
        cascades: Dict[str, CascadeTree] = {}
        for event_id, event_df in event_groups:
            root_info = posts_df[posts_df["weibo_id"] == event_id]
            if root_info.empty:
                continue
            root_user = str(root_info.iloc[0]["user_id"])
            tree = CascadeTree(event_id=event_id, root_user_id=root_user)
            root_ts = (
                event_df["timestamp"].min()
                if "timestamp" in event_df.columns
                else pd.Timestamp.now()
            )
            root_node = CascadeNode(user_id=root_user, parent_id=None, depth=0, timestamp=root_ts)
            tree.add_node(root_node)
            event_df = event_df.sort_values("timestamp")
            texts = event_df["text"].fillna("").tolist()
            embeddings = self._encode_texts(texts)
            text_to_emb = dict(zip(event_df.index, embeddings))
            for idx, row in event_df.iterrows():
                user_id = str(row["user_id"])
                ts = row["timestamp"]
                text = row.get("text", "")
                sentiment = row.get("sentiment", 0.0)
                action = row.get("action_type", "repost")
                candidates = []
                for nid, node in tree.nodes.items():
                    if node.timestamp is not None and ts >= node.timestamp:
                        if ts - node.timestamp <= self.time_window:
                            candidates.append((nid, node))
                if not candidates:
                    parent_id = root_user
                else:
                    current_emb = text_to_emb.get(idx)
                    if current_emb is not None and len(candidates) > 1:
                        best_parent, best_sim = None, -1.0
                        for pid, pnode in candidates:
                            pid_idx = None
                            for i, row2 in event_df.iterrows():
                                if str(row2["user_id"]) == pid:
                                    pid_idx = i
                                    break
                            if pid_idx is not None and pid_idx in text_to_emb:
                                sim = self._cosine_similarity(current_emb, text_to_emb[pid_idx])
                                if sim > best_sim:
                                    best_sim = sim
                                    best_parent = pid
                        if best_parent and best_sim >= self.semantic_threshold:
                            parent_id = best_parent
                        elif self.fallback_time_proximity:
                            parent_id = candidates[-1][0]
                        else:
                            parent_id = root_user
                    else:
                        parent_id = candidates[-1][0]
                node = CascadeNode(
                    user_id=user_id,
                    parent_id=parent_id,
                    timestamp=ts,
                    text=text,
                    sentiment=sentiment,
                    action_type=action,
                )
                tree.add_node(node)
            tree.compute_stats()
            cascades[event_id] = tree
        return cascades

    def build_adjacency_matrix(
        self, cascades: Dict[str, CascadeTree], user_ids: Set[str]
    ) -> np.ndarray:
        user_list = sorted(user_ids)
        user_idx = {u: i for i, u in enumerate(user_list)}
        n = len(user_list)
        adj = np.zeros((n, n), dtype=np.float32)
        for tree in cascades.values():
            for nid, node in tree.nodes.items():
                if node.parent_id and nid in user_idx and node.parent_id in user_idx:
                    adj[user_idx[node.parent_id], user_idx[nid]] += 1
        return adj, user_list

    def get_downstream_neighbors(
        self, cascades: Dict[str, CascadeTree], user_id: str
    ) -> Dict[str, List[str]]:
        downstream: Dict[str, List[str]] = defaultdict(list)
        for event_id, tree in cascades.items():
            for nid, node in tree.nodes.items():
                if node.parent_id == user_id:
                    downstream[event_id].append(nid)
        return dict(downstream)


if __name__ == "__main__":
    from preprocessing.data.preprocess import DataPreprocessor
    from preprocessing.utils import load_config

    config = load_config(BASE_DIR / "preprocessing" / "config.yaml")
    preprocessor = DataPreprocessor(config)
    _, posts, interactions = preprocessor.run_pipeline()
    inferrer = TopologyInferrer(
        time_window_minutes=config["topology"]["time_window_delta_minutes"],
        semantic_threshold=config["topology"]["semantic_similarity_threshold"],
        fallback_time_proximity=config["topology"]["fallback_to_time_proximity"],
        embedding_model_name=config["agent"]["embedding_model"],
    )
    cascades = inferrer.infer_cascades(interactions, posts)
    cascade_summary = {
        eid: {
            "size": t.size,
            "max_depth": t.max_depth,
            "avg_out_degree": float(t.avg_out_degree),
        }
        for eid, t in cascades.items()
    }
    with open(preprocessor.processed_dir / "cascade_summary.json", "w", encoding="utf-8") as f:
        json.dump(cascade_summary, f, ensure_ascii=False, indent=2)
