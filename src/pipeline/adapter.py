import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.adapter")


class ProgressAdapter:
    """Адаптация рекомендаций на основе прогресса курсанта."""

    def __init__(self, config: dict):
        self.config = config
        self.adaptation = config.get("adaptation", {})
        self.style_weights = config.get("learning_styles", {})

    def adapt(
        self,
        recommendations: list[dict],
        cadet: pd.Series,
        mastery_scores: dict[str, float],
        interactions_df: pd.DataFrame,
        materials_df: pd.DataFrame,
    ) -> list[dict]:
        """Адаптировать рекомендации с учётом прогресса."""
        if not recommendations:
            return recommendations

        mastery_threshold = self.adaptation.get("mastery_threshold", 0.8)
        struggle_threshold = self.adaptation.get("struggle_threshold", 0.4)
        alt_format = self.adaptation.get("alternative_format_on_struggle", True)
        cadet_id = cadet["cadet_id"]
        learning_style = cadet.get("learning_style", "visual")
        style_prefs = self.style_weights.get(learning_style, {})

        # Определяем struggling и mastered темы
        struggling_topics = {
            t for t, s in mastery_scores.items() if s <= struggle_threshold
        }
        mastered_topics = {
            t for t, s in mastery_scores.items() if s >= mastery_threshold
        }

        # Определяем форматы, на которых курсант терпит неудачу
        failed_formats = self._get_failed_formats(cadet_id, interactions_df, materials_df)

        for rec in recommendations:
            boost = 0.0
            topic = rec.get("topic_id", "")
            fmt = rec.get("format", "text")

            # Struggling topic → boost альтернативный формат
            if topic in struggling_topics:
                if alt_format and fmt not in failed_formats.get(topic, set()):
                    boost += 0.1
                    rec["adaptation_reason"] = "remedial"
                else:
                    boost -= 0.05

            # Frontier после mastered → boost
            # (тема доступна, но ещё не освоена, при этом пререквизиты mastered)
            if topic not in mastered_topics and topic not in struggling_topics:
                if mastery_scores.get(topic, 0.0) > 0.0:
                    boost += 0.05
                    rec.setdefault("adaptation_reason", "next_in_path")

            # Формат, подходящий стилю обучения — дополнительный буст
            if style_prefs.get(fmt, 0.0) >= 0.7:
                boost += 0.03

            rec["adapted_score"] = round(rec["hybrid_score"] + boost, 4)
            rec.setdefault("adaptation_reason", "standard")

        recommendations.sort(key=lambda x: x["adapted_score"], reverse=True)

        adaptations = sum(1 for r in recommendations if r.get("adaptation_reason") != "standard")
        if adaptations > 0:
            logger.info("Адаптер: применено %d корректировок для курсанта %s", adaptations, cadet_id)

        return recommendations

    def _get_failed_formats(
        self,
        cadet_id: str,
        interactions_df: pd.DataFrame,
        materials_df: pd.DataFrame,
    ) -> dict[str, set[str]]:
        """Форматы, на которых курсант терпит неудачу, по темам."""
        struggle_threshold = self.adaptation.get("struggle_threshold", 0.4)
        repeat_count = self.adaptation.get("repeat_after_fail_count", 2)

        cadet_interactions = interactions_df[interactions_df["cadet_id"] == cadet_id]
        if cadet_interactions.empty:
            return {}

        merged = cadet_interactions.merge(
            materials_df[["material_id", "topic_id", "format"]],
            on="material_id", how="left",
        )

        failed_formats: dict[str, set[str]] = {}
        for (topic, fmt), group in merged.groupby(["topic_id", "format"]):
            low_scores = group[group["score"] <= struggle_threshold]
            if len(low_scores) >= repeat_count:
                failed_formats.setdefault(topic, set()).add(fmt)

        return failed_formats

    def adjust_difficulty(
        self,
        cadet: pd.Series,
        mastery_scores: dict[str, float],
    ) -> int:
        """Рекомендуемый уровень сложности для курсанта."""
        mastery_threshold = self.adaptation.get("mastery_threshold", 0.8)
        struggle_threshold = self.adaptation.get("struggle_threshold", 0.4)
        step_up = self.adaptation.get("difficulty_step_up", 1)
        step_down = self.adaptation.get("difficulty_step_down", 1)
        max_diff = self.adaptation.get("max_difficulty", 5)
        min_diff = self.adaptation.get("min_difficulty", 1)

        current = cadet.get("current_difficulty", 2)

        if not mastery_scores:
            return current

        avg_mastery = sum(mastery_scores.values()) / len(mastery_scores)

        if avg_mastery >= mastery_threshold:
            return min(current + step_up, max_diff)
        elif avg_mastery <= struggle_threshold:
            return max(current - step_down, min_diff)
        return current
