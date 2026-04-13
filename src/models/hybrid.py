import networkx as nx
import pandas as pd

from src.models.content_based import ContentBasedModel
from src.models.rule_based import RuleBasedModel
from src.pipeline.preprocessor import (
    compute_mastery_scores,
    get_cadet_seen_materials,
    is_cold_start,
)
from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.hybrid")


class HybridRecommender:
    """Гибридная рекомендательная модель: Content-Based + Rule-Based."""

    def __init__(self, config: dict, prerequisites_graph: nx.DiGraph):
        self.config = config
        self.graph = prerequisites_graph
        self.cb_model = ContentBasedModel(config)
        self.rb_model = RuleBasedModel(config, prerequisites_graph)
        self.model_cfg = config.get("model", {})

    def fit(self, materials_df: pd.DataFrame):
        """Обучение content-based модели."""
        self.cb_model.fit(materials_df)

    def recommend_raw(
        self,
        cadet: pd.Series,
        interactions_df: pd.DataFrame,
        materials_df: pd.DataFrame,
    ) -> list[dict]:
        """Получение скоров для всех eligible материалов (без адаптации и top-K)."""
        cadet_id = cadet["cadet_id"]

        # Определяем cold start
        cold = is_cold_start(
            cadet_id, interactions_df,
            self.model_cfg.get("cold_start_threshold", 3),
        )
        if cold:
            w_cb = self.model_cfg.get("cold_start_content_weight", 0.1)
            w_rb = self.model_cfg.get("cold_start_rule_weight", 0.9)
            logger.info("Курсант %s: холодный старт (w_cb=%.1f, w_rb=%.1f)", cadet_id, w_cb, w_rb)
        else:
            w_cb = self.model_cfg.get("content_weight", 0.4)
            w_rb = self.model_cfg.get("rule_weight", 0.6)

        # Mastery-скоры
        mastery = compute_mastery_scores(cadet_id, interactions_df, materials_df)

        # Фильтр пререквизитов (жёсткий)
        eligible = self.rb_model.filter_prerequisites(materials_df, mastery)
        if eligible.empty:
            logger.warning("Курсант %s: нет доступных материалов после фильтра пререквизитов", cadet_id)
            return []

        candidate_ids = eligible["material_id"].tolist()
        seen = get_cadet_seen_materials(cadet_id, interactions_df)

        # Content-Based scoring
        cadet_profile = self.cb_model.build_cadet_profile(
            cadet_id, interactions_df, materials_df
        )
        cb_scores = self.cb_model.score(cadet_profile, candidate_ids)

        # Rule-Based scoring
        rb_scores = self.rb_model.score(cadet, eligible, mastery, seen)

        # Комбинация
        results = []
        for mid in candidate_ids:
            hybrid_score = w_cb * cb_scores.get(mid, 0.0) + w_rb * rb_scores.get(mid, 0.0)
            material_row = eligible[eligible["material_id"] == mid].iloc[0]
            results.append({
                "material_id": mid,
                "title": material_row["title"],
                "topic_id": material_row["topic_id"],
                "format": material_row["format"],
                "difficulty": material_row["difficulty"],
                "hybrid_score": round(hybrid_score, 4),
                "cb_score": round(cb_scores.get(mid, 0.0), 4),
                "rb_score": round(rb_scores.get(mid, 0.0), 4),
                "is_seen": mid in seen,
            })

        results.sort(key=lambda x: x["hybrid_score"], reverse=True)

        logger.info(
            "Курсант %s: %d eligible материалов, top score=%.3f",
            cadet_id, len(results),
            results[0]["hybrid_score"] if results else 0.0,
        )
        return results
