import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.metrics")


def precision_at_k(
    recommended_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Precision@K: доля релевантных среди рекомендованных."""
    if not recommended_ids:
        return 0.0
    hits = sum(1 for mid in recommended_ids if mid in relevant_ids)
    return hits / len(recommended_ids)


def recall_at_k(
    recommended_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Recall@K: доля найденных релевантных от общего числа релевантных."""
    if not relevant_ids:
        return 0.0
    hits = sum(1 for mid in recommended_ids if mid in relevant_ids)
    return hits / len(relevant_ids)


def catalog_coverage(
    all_recommendations: list[list[str]],
    total_materials: int,
) -> float:
    """Покрытие каталога: доля материалов, встретившихся хотя бы в одной рекомендации."""
    if total_materials == 0:
        return 0.0
    recommended = set()
    for recs in all_recommendations:
        recommended.update(recs)
    return len(recommended) / total_materials


def prerequisite_violation_rate(
    recommendations: list[dict],
    mastery_scores: dict[str, float],
    graph,
    threshold: float,
) -> float:
    """Доля рекомендаций с нарушением пререквизитов (должна быть 0.0)."""
    if not recommendations:
        return 0.0
    from src.utils.graph import get_all_prerequisites
    violations = 0
    for rec in recommendations:
        topic = rec.get("topic_id", "")
        prereqs = get_all_prerequisites(graph, topic)
        for p in prereqs:
            if mastery_scores.get(p, 0.0) < threshold:
                violations += 1
                break
    return violations / len(recommendations)


def difficulty_alignment(
    recommendations: list[dict],
    target_difficulty: int,
) -> float:
    """Средняя абсолютная разница между сложностью рекомендации и целевой сложностью курсанта."""
    if not recommendations:
        return 0.0
    diffs = [abs(r.get("difficulty", 2) - target_difficulty) for r in recommendations]
    return float(np.mean(diffs))


def format_style_match_rate(
    recommendations: list[dict],
    learning_style: str,
    style_weights: dict,
    match_threshold: float = 0.7,
) -> float:
    """Доля рекомендаций с форматом, хорошо подходящим стилю обучения."""
    if not recommendations:
        return 0.0
    prefs = style_weights.get(learning_style, {})
    matches = sum(
        1 for r in recommendations
        if prefs.get(r.get("format", "text"), 0.0) >= match_threshold
    )
    return matches / len(recommendations)


def evaluate_pipeline(
    pipeline,
    cadets_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    config: dict,
    graph,
) -> dict:
    """Полная оценка пайплайна по всем метрикам."""
    mastery_threshold = config.get("adaptation", {}).get("mastery_threshold", 0.8)
    style_weights = config.get("learning_styles", {})
    score_threshold = 0.6  # порог "релевантности" для precision/recall

    all_precisions = []
    all_recalls = []
    all_prereq_violations = []
    all_difficulty_alignments = []
    all_format_matches = []
    all_rec_ids = []

    from src.pipeline.preprocessor import compute_mastery_scores

    for _, cadet in cadets_df.iterrows():
        cadet_id = cadet["cadet_id"]
        recs = pipeline.recommend(cadet, interactions_df, materials_df)
        rec_ids = [r["material_id"] for r in recs]
        all_rec_ids.append(rec_ids)

        # Релевантные материалы: те, что курсант оценил >= score_threshold
        cadet_interactions = interactions_df[
            (interactions_df["cadet_id"] == cadet_id)
            & (interactions_df["score"] >= score_threshold)
        ]
        relevant = set(cadet_interactions["material_id"].tolist())

        all_precisions.append(precision_at_k(rec_ids, relevant))
        all_recalls.append(recall_at_k(rec_ids, relevant))

        mastery = compute_mastery_scores(cadet_id, interactions_df, materials_df)
        all_prereq_violations.append(
            prerequisite_violation_rate(recs, mastery, graph, mastery_threshold)
        )
        all_difficulty_alignments.append(
            difficulty_alignment(recs, cadet.get("current_difficulty", 2))
        )
        all_format_matches.append(
            format_style_match_rate(recs, cadet.get("learning_style", "visual"), style_weights)
        )

    results = {
        "precision_at_k": round(float(np.mean(all_precisions)), 4),
        "recall_at_k": round(float(np.mean(all_recalls)), 4),
        "catalog_coverage": round(catalog_coverage(all_rec_ids, len(materials_df)), 4),
        "prerequisite_violation_rate": round(float(np.mean(all_prereq_violations)), 4),
        "difficulty_alignment": round(float(np.mean(all_difficulty_alignments)), 4),
        "format_style_match_rate": round(float(np.mean(all_format_matches)), 4),
    }

    logger.info("Оценка пайплайна: %s", results)
    return results
