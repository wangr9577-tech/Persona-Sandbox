from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
CLUSTER_SEED = 1949


class UserClusterer:
    def __init__(
        self,
        config: Dict,
        n_clusters: int = 4,
        random_state: int = CLUSTER_SEED,
    ):
        self.config = config
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans: Optional[KMeans] = None
        self.scaler: Optional[StandardScaler] = None

    def prepare_features(self, user_df: pd.DataFrame) -> np.ndarray:
        feature_cols = []
        for col in [
            "repost_rate",
            "comment_rate",
            "original_rate",
            "follow_count",
            "follower_count",
            "log_follow_count",
            "log_follower_count",
        ]:
            if col in user_df.columns:
                feature_cols.append(col)
        for col in ["n_original", "n_repost", "n_comment"]:
            if col in user_df.columns:
                feature_cols.append(col)
        if not feature_cols:
            raise ValueError("No behavioral feature columns found in user data")
        features = user_df[feature_cols].copy()
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(0)
        return features.values

    def fit(self, user_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X = self.prepare_features(user_df)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=20,
            max_iter=500,
        )
        labels = self.kmeans.fit_predict(X_scaled)
        labels = self._remap_clusters(labels, user_df)
        return labels, self.kmeans.cluster_centers_

    def _remap_clusters(self, labels: np.ndarray, user_df: pd.DataFrame) -> np.ndarray:
        label_map = {}
        remapped = labels.copy()
        df = user_df.copy()
        df["cluster"] = labels
        cluster_stats = {}
        for c in range(self.n_clusters):
            mask = df["cluster"] == c
            cluster_stats[c] = {
                "follower_median": (
                    df.loc[mask, "follower_count"].median() if "follower_count" in df.columns else 0
                ),
                "comment_rate": (
                    df.loc[mask, "comment_rate"].mean() if "comment_rate" in df.columns else 0
                ),
                "repost_rate": (
                    df.loc[mask, "repost_rate"].mean() if "repost_rate" in df.columns else 0
                ),
                "total_activity": (
                    (
                        df.loc[mask, "n_original"].mean()
                        + df.loc[mask, "n_repost"].mean()
                        + df.loc[mask, "n_comment"].mean()
                    )
                    if all(c in df.columns for c in ["n_original", "n_repost", "n_comment"])
                    else 0
                ),
            }
        c0 = max(cluster_stats, key=lambda c: cluster_stats[c]["follower_median"])
        remaining = [c for c in range(self.n_clusters) if c != c0]
        c3 = min(remaining, key=lambda c: cluster_stats[c]["total_activity"])
        remaining = [c for c in remaining if c != c3]
        c2 = max(remaining, key=lambda c: cluster_stats[c]["repost_rate"])
        c1 = [c for c in remaining if c != c2][0]
        label_map = {c0: 0, c1: 1, c2: 2, c3: 3}
        for old, new in label_map.items():
            remapped[labels == old] = new
        return remapped

    def get_cluster_profiles(self, user_df: pd.DataFrame, labels: np.ndarray) -> Dict[int, Dict]:
        df = user_df.copy()
        df["cluster"] = labels
        profiles = {}
        for c in range(self.n_clusters):
            mask = df["cluster"] == c
            profiles[c] = {
                "count": int(mask.sum()),
                "follower_median": (
                    float(df.loc[mask, "follower_count"].median())
                    if "follower_count" in df.columns
                    else 0.0
                ),
                "repost_rate_mean": (
                    float(df.loc[mask, "repost_rate"].mean())
                    if "repost_rate" in df.columns
                    else 0.0
                ),
                "comment_rate_mean": (
                    float(df.loc[mask, "comment_rate"].mean())
                    if "comment_rate" in df.columns
                    else 0.0
                ),
            }
            sample = df.loc[mask].head(5)
            profiles[c]["sample_intros"] = sample["intro"].tolist() if "intro" in df.columns else []
            profiles[c]["sample_personalities"] = (
                sample["personality"].tolist() if "personality" in df.columns else []
            )
        return profiles

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kmeans": self.kmeans, "scaler": self.scaler}, path)

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.kmeans = data["kmeans"]
        self.scaler = data["scaler"]

    def predict(self, user_df: pd.DataFrame) -> np.ndarray:
        if self.kmeans is None or self.scaler is None:
            raise ValueError("Model not fitted. Call fit() or load() first.")
        X = self.prepare_features(user_df)
        X_scaled = self.scaler.transform(X)
        return self.kmeans.predict(X_scaled)


if __name__ == "__main__":
    from preprocessing.data.preprocess import DataPreprocessor
    from preprocessing.utils import load_config

    config = load_config(BASE_DIR / "preprocessing" / "config.yaml")
    preprocessor = DataPreprocessor(config)
    users, _, _ = preprocessor.run_pipeline()
    clusterer = UserClusterer(config)
    labels = clusterer.fit(users)
    clusterer.save(preprocessor.processed_dir / "cluster_model.joblib")
    users["cluster"] = labels
    users.to_parquet(preprocessor.processed_dir / "users_with_clusters.parquet", index=False)
    users.to_parquet(preprocessor.processed_dir / "users_processed.parquet", index=False)
