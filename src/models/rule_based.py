import networkx as nx
import pandas as pd

from src.utils.graph import get_available_topics, get_frontier_topics
from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.rule_based")


class RuleBasedModel:
    """Rule-Based модель: scoring по правилам + жёсткий фильтр пререквизитов."""

    def __init__(self, config: dict, prerequisites_graph: nx.DiGraph):
        self.config = config
        self.graph = prerequisites_graph
        self.style_weights = config.get("learning_styles", {})
        self.adaptation = config.get("adaptation", {})

    def filter_prerequisites(
        self,
        materials_df: pd.DataFrame,
        mastery_scores: dict[str, float],
    ) -> pd.DataFrame:
        """Жёсткий фильтр: удалить материалы с неосвоенными пререквизитами."""
        threshold = self.adaptation.get("mastery_threshold", 0.8)
        available_topics = get_available_topics(self.graph, mastery_scores, threshold)

        eligible = materials_df[materials_df["topic_id"].isin(available_topics)].copy()
        filtered_count = len(materials_df) - len(eligible)
        if filtered_count > 0:
            logger.info(
                "Rule-Based: отфильтровано %d материалов по пререквизитам (осталось %d)",
                filtered_count, len(eligible),
            )
        return eligible

    def score(
        self,
        cadet: pd.Series,
        candidate_materials: pd.DataFrame,
        mastery_scores: dict[str, float],
        seen_material_ids: set[str],
    ) -> dict[str, float]:
        """Scoring каждого материала по правилам."""
        threshold = self.adaptation.get("mastery_threshold", 0.8)
        frontier = get_frontier_topics(self.graph, mastery_scores, threshold)
        learning_style = cadet.get("learning_style", "visual")
        current_difficulty = cadet.get("current_difficulty", 2)
        style_prefs = self.style_weights.get(learning_style, {})

        scores = {}
        for _, material in candidate_materials.iterrows():
            mid = material["material_id"]
            s = 0.0

            # Правило 1: соответствие стиля обучения (0–0.3)
            fmt = material.get("format", "text")
            style_match = style_prefs.get(fmt, 0.3)
            s += 0.3 * style_match

            # Правило 2: близость сложности (0–0.3)
            diff_delta = abs(material.get("difficulty", 2) - current_difficulty)
            s += 0.3 * max(0.0, 1.0 - diff_delta / 4.0)

            # Правило 3: бонус за frontier-тему (0–0.25)
            if material.get("topic_id") in frontier:
                s += 0.25

            # Правило 4: бонус за новизну (0–0.15)
            if mid not in seen_material_ids:
                s += 0.15

            scores[mid] = round(s, 4)

        return scores
