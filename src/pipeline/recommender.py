import os

import networkx as nx
import pandas as pd

from src.models.hybrid import HybridRecommender
from src.pipeline.adapter import ProgressAdapter
from src.pipeline.preprocessor import compute_mastery_scores, load_data
from src.utils.graph import get_frontier_topics, get_next_topics, load_prerequisites_graph
from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.recommender")


class RecommendationPipeline:
    """Оркестратор пайплайна рекомендаций."""

    def __init__(self, config: dict, prerequisites_graph: nx.DiGraph):
        self.config = config
        self.graph = prerequisites_graph
        self.hybrid = HybridRecommender(config, prerequisites_graph)
        self.adapter = ProgressAdapter(config)
        self.top_k = config.get("top_k", 5)
        self.style_weights = config.get("learning_styles", {})

    def fit(self, materials_df: pd.DataFrame):
        """Обучение моделей."""
        self.hybrid.fit(materials_df)
        logger.info("Пайплайн: модели обучены")

    def recommend(
        self,
        cadet: pd.Series,
        interactions_df: pd.DataFrame,
        materials_df: pd.DataFrame,
        top_k: int = None,
    ) -> list[dict]:
        """Полный пайплайн: score → filter → adapt → explain → top-K."""
        if top_k is None:
            top_k = self.top_k

        cadet_id = cadet["cadet_id"]
        logger.info("Пайплайн: генерация рекомендаций для курсанта %s", cadet_id)

        # 1. Получить raw-скоры от гибридной модели
        raw = self.hybrid.recommend_raw(cadet, interactions_df, materials_df)
        if not raw:
            logger.warning("Пайплайн: нет кандидатов для курсанта %s", cadet_id)
            return []

        # 2. Mastery-скоры для адаптера
        mastery = compute_mastery_scores(cadet_id, interactions_df, materials_df)

        # 3. Адаптация к прогрессу
        adapted = self.adapter.adapt(raw, cadet, mastery, interactions_df, materials_df)

        # 4. Top-K
        top = adapted[:top_k]

        # 5. Генерация объяснений
        result = []
        for rec in top:
            explanation = self._generate_explanation(rec, cadet, mastery)
            rec["explanation"] = explanation
            result.append(rec)

        logger.info(
            "Пайплайн: сгенерировано %d рекомендаций для курсанта %s, "
            "скоры [%.3f – %.3f]",
            len(result), cadet_id,
            result[-1]["adapted_score"] if result else 0.0,
            result[0]["adapted_score"] if result else 0.0,
        )
        return result

    def _generate_explanation(
        self,
        rec: dict,
        cadet: pd.Series,
        mastery: dict[str, float],
    ) -> dict:
        """Генерация объяснения для рекомендации."""
        topic = rec.get("topic_id", "")
        fmt = rec.get("format", "text")
        learning_style = cadet.get("learning_style", "visual")
        adaptation_reason = rec.get("adaptation_reason", "standard")
        mastery_threshold = self.config.get("adaptation", {}).get("mastery_threshold", 0.8)

        # Определяем причину
        frontier = get_frontier_topics(self.graph, mastery, mastery_threshold)
        if adaptation_reason == "remedial":
            reason = "remedial"
            detail = f"Вам рекомендован альтернативный формат для темы, которая вызывает затруднения"
        elif topic in frontier:
            reason = "prerequisite_unlocked"
            detail = f"Вы освоили пререквизиты — открыта новая тема для изучения"
        elif rec.get("is_seen", False):
            reason = "review"
            detail = "Повторение материала для закрепления знаний"
        else:
            reason = "next_in_path"
            detail = "Следующий шаг в вашем индивидуальном учебном плане"

        # Обоснование формата
        style_prefs = self.style_weights.get(learning_style, {})
        style_match = style_prefs.get(fmt, 0.3)
        if style_match >= 0.8:
            format_rationale = f"Формат '{fmt}' отлично подходит вашему стилю обучения ({learning_style})"
        elif style_match >= 0.5:
            format_rationale = f"Формат '{fmt}' хорошо дополняет ваш стиль обучения ({learning_style})"
        else:
            format_rationale = f"Формат '{fmt}' поможет развить навыки за пределами привычного стиля"

        # Ожидаемый эффект
        next_topics = get_next_topics(self.graph, topic)
        if next_topics:
            display_names = [
                self.graph.nodes[t].get("display_name", t) for t in next_topics[:2]
            ]
            expected = f"Освоение этой темы откроет доступ к: {', '.join(display_names)}"
        else:
            expected = "Углубление знаний и закрепление навыков по данной теме"

        display_name = self.graph.nodes.get(topic, {}).get("display_name", topic)

        return {
            "reason": reason,
            "detail": f"{detail}. Тема: {display_name}",
            "format_rationale": format_rationale,
            "expected_effect": expected,
        }


def create_pipeline(config: dict, base_dir: str = ".") -> tuple:
    """Создание пайплайна из конфигурации."""
    prereq_path = os.path.join(base_dir, "configs", "prerequisites.yaml")
    graph = load_prerequisites_graph(prereq_path)
    pipeline = RecommendationPipeline(config, graph)
    return pipeline, graph
