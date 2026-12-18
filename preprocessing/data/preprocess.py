from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DataPreprocessor:
    def __init__(self, config: Dict, data_dir: str | Path = None):
        self.config = config
        data_path = Path(data_dir) if data_dir is not None else Path("data") / "weibo_opinion"
        self.data_dir = data_path if data_path.is_absolute() else PROJECT_ROOT / data_path
        processed_cfg = config.get("data", {})
        processed_path = Path(processed_cfg.get("processed_dir", "data/processed/"))
        self.processed_dir = (
            processed_path if processed_path.is_absolute() else PROJECT_ROOT / processed_path
        )
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.user_df: Optional[pd.DataFrame] = None
        self.post_df: Optional[pd.DataFrame] = None
        self.repost_df: Optional[pd.DataFrame] = None

    @staticmethod
    def _resolve(raw: str | Path) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        cfg = self.config.get("data", {})
        user_path = self.data_dir / "user_profile.csv"
        post_path = self.data_dir / "train_origin_weibo.csv"
        repost_path = self.data_dir / "train_repost.csv"
        if not user_path.exists():
            user_path = self._resolve(
                cfg.get("user_profile", "data/weibo_opinion/user_profile.csv")
            )
        if not post_path.exists():
            post_path = self._resolve(
                cfg.get("origin_weibo", "data/weibo_opinion/train_origin_weibo.csv")
            )
        if not repost_path.exists():
            repost_path = self._resolve(
                cfg.get("repost_data", "data/weibo_opinion/train_repost.csv")
            )
        self.user_df = pd.read_csv(str(user_path))
        self.post_df = pd.read_csv(str(post_path))
        self.repost_df = pd.read_csv(str(repost_path))
        return self.user_df, self.post_df, self.repost_df

    def clean_users(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if df is None:
            df = self.user_df
        if df is None:
            raise ValueError("User data not loaded. Call load_all() first.")
        df = df.copy()
        col_map = {
            "UserId": "user_id",
            "Verified": "verified",
            "Gender": "gender",
            "Follow": "follow_count",
            "Follower": "follower_count",
            "Intro": "intro",
            "Personality": "personality",
            "Original_Count": "n_original",
            "Repost_Count": "n_repost",
            "Comment_Count": "n_comment",
        }
        rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
        df = df.rename(columns=rename_dict)
        for col in ["intro", "personality"]:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("").astype(str)
        for col in ["follow_count", "follower_count", "n_original", "n_repost", "n_comment"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        if "personality" in df.columns:
            df["cluster"] = df["personality"].apply(self._parse_cluster)
        self.user_df = df
        return df

    @staticmethod
    def _parse_cluster(personality_str: str) -> int:
        if isinstance(personality_str, str):
            for i in range(4):
                if f"Cluster_{i}" in personality_str:
                    return i
        return 3

    def clean_posts(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if df is None:
            df = self.post_df
        if df is None:
            raise ValueError("Post data not loaded.")
        df = df.copy()
        col_map = {
            "WeiboId": "weibo_id",
            "UserId": "user_id",
            "WeiboText": "text",
            "WeiboCreateTime": "created_at",
            "ForwordCount": "repost_count",
            "Sentiment": "sentiment",
            "Category": "topic",
        }
        rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
        df = df.rename(columns=rename_dict)
        if "text" in df.columns:
            df["text"] = df["text"].fillna("").astype(str)
        if "created_at" in df.columns:
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        topic_map = {
            "Entertainment": "entertainment",
            "News": "news",
            "Philosophy": "philosophy",
            "Technology": "technology",
        }
        if "topic" in df.columns:
            raw_topic = df["topic"].astype(str).str.strip()
            df["topic_en"] = raw_topic.map(topic_map).fillna("other")
        if "sentiment" in df.columns:
            df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce").fillna(0.0)
        if "repost_count" in df.columns:
            df["repost_count"] = (
                pd.to_numeric(df["repost_count"], errors="coerce").fillna(0).astype(int)
            )
        self.post_df = df
        return df

    def clean_interactions(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if df is None:
            df = self.repost_df
        if df is None:
            raise ValueError("Interaction data not loaded.")
        df = df.copy()
        col_map = {
            "OriginWeiboId": "origin_weibo_id",
            "OriginUserId": "origin_user_id",
            "RepostUserId": "user_id",
            "RepostDate": "timestamp",
            "RepostWeiboText": "text",
            "Sentiment": "sentiment",
        }
        rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
        df = df.rename(columns=rename_dict)
        if "text" in df.columns:
            df["text"] = df["text"].fillna("").astype(str)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if "sentiment" in df.columns:
            df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce").fillna(0.0)
        if "text" in df.columns:
            df["action_type"] = df["text"].apply(
                lambda x: "repost" if str(x).strip() == "转发微博" else "comment"
            )
        else:
            df["action_type"] = "repost"
        self.repost_df = df
        return df

    def compute_behavior_features(self) -> pd.DataFrame:
        if self.user_df is None:
            raise ValueError("User data not loaded.")
        df = self.user_df
        n_original = df.get("n_original", 0)
        n_repost = df.get("n_repost", 0)
        n_comment = df.get("n_comment", 0)
        total_interactions = n_original + n_repost + n_comment
        total_interactions = total_interactions.replace(0, 1)
        df["repost_rate"] = n_repost / total_interactions
        df["comment_rate"] = n_comment / total_interactions
        df["original_rate"] = n_original / total_interactions
        for col in ["follow_count", "follower_count"]:
            if col in df.columns:
                df[f"log_{col}"] = np.log1p(df[col].astype(float))
        df["avg_sentiment"] = 0.0
        self.user_df = df
        return df

    def save_processed(self) -> Dict[str, Path]:
        paths = {}
        dfs = {
            "users": self.user_df,
            "posts": self.post_df,
            "interactions": self.repost_df,
        }
        for name, df in dfs.items():
            if df is not None:
                p = self.processed_dir / f"{name}_processed.parquet"
                df.to_parquet(p, index=False)
                paths[name] = p
        return paths

    def run_pipeline(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        self.load_all()
        self.clean_users()
        self.clean_posts()
        self.clean_interactions()
        self.compute_behavior_features()
        self.save_processed()
        return self.user_df, self.post_df, self.repost_df


if __name__ == "__main__":
    from preprocessing.utils import load_config

    config = load_config(PROJECT_ROOT / "preprocessing" / "config.yaml")
    preprocessor = DataPreprocessor(config)
    preprocessor.run_pipeline()
