import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.content_based")


class ContentBasedModel:
    """Контент-модель: TF-IDF на тегах/описаниях + cosine similarity."""

    def __init__(self, config: dict):
        self.config = config
        self.vectorizer = TfidfVectorizer(max_features=500)
        self.material_vectors = None
        self.material_ids = None

    def fit(self, materials_df: pd.DataFrame):
        """Построение TF-IDF матрицы для всех материалов."""
        if materials_df.empty:
            self.material_vectors = None
            self.material_ids = []
            logger.warning("Content-Based: пустой каталог материалов")
            return
        texts = (materials_df["tags"] + " " + materials_df["description"]).tolist()
        self.material_vectors = self.vectorizer.fit_transform(texts)
        self.material_ids = materials_df["material_id"].tolist()
        logger.info("Content-Based: построена TF-IDF матрица (%d материалов)", len(self.material_ids))

    def build_cadet_profile(
        self,
        cadet_id: str,
        interactions_df: pd.DataFrame,
        materials_df: pd.DataFrame,
        score_threshold: float = 0.6,
    ) -> np.ndarray | None:
        """Построение профиля курсанта из позитивно оценённых материалов."""
        cadet_interactions = interactions_df[
            (interactions_df["cadet_id"] == cadet_id)
            & (interactions_df["score"] >= score_threshold)
        ]
        if cadet_interactions.empty:
            return None

        liked_ids = set(cadet_interactions["material_id"].tolist())
        indices = [i for i, mid in enumerate(self.material_ids) if mid in liked_ids]
        if not indices:
            return None

        profile = self.material_vectors[indices].mean(axis=0)
        return np.asarray(profile)

    def score(
        self,
        cadet_profile: np.ndarray | None,
        candidate_ids: list[str],
    ) -> dict[str, float]:
        """Scoring кандидатов по cosine similarity с профилем курсанта."""
        if cadet_profile is None:
            return {mid: 0.0 for mid in candidate_ids}

        candidate_indices = [
            i for i, mid in enumerate(self.material_ids) if mid in set(candidate_ids)
        ]
        if not candidate_indices:
            return {mid: 0.0 for mid in candidate_ids}

        candidate_vectors = self.material_vectors[candidate_indices]
        similarities = cosine_similarity(cadet_profile.reshape(1, -1), candidate_vectors)[0]

        scores = {}
        for idx, mat_idx in enumerate(candidate_indices):
            mid = self.material_ids[mat_idx]
            scores[mid] = float(np.clip(similarities[idx], 0.0, 1.0))

        # Для кандидатов без вектора — 0
        for mid in candidate_ids:
            if mid not in scores:
                scores[mid] = 0.0

        return scores
