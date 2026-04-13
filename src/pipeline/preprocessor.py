import os

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("aviation_recsys.preprocessor")


def load_data(config: dict, base_dir: str = ".") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Загрузка CSV файлов с данными."""
    data_cfg = config.get("data", {})
    output_dir = os.path.join(base_dir, data_cfg.get("output_dir", "data/generated"))

    cadets = pd.read_csv(
        os.path.join(output_dir, data_cfg.get("cadets_file", "cadets.csv")),
        encoding="utf-8",
    )
    materials = pd.read_csv(
        os.path.join(output_dir, data_cfg.get("materials_file", "materials.csv")),
        encoding="utf-8",
    )
    interactions = pd.read_csv(
        os.path.join(output_dir, data_cfg.get("interactions_file", "interactions.csv")),
        encoding="utf-8",
    )

    logger.info(
        "Загружено: %d курсантов, %d материалов, %d взаимодействий",
        len(cadets), len(materials), len(interactions),
    )
    return cadets, materials, interactions


def compute_mastery_scores(
    cadet_id: str,
    interactions_df: pd.DataFrame,
    materials_df: pd.DataFrame,
) -> dict[str, float]:
    """Расчёт mastery-скоров по темам для курсанта.

    Взвешенное среднее оценок по теме с экспоненциальным затуханием
    (более поздние взаимодействия весят больше).
    """
    cadet_interactions = interactions_df[interactions_df["cadet_id"] == cadet_id].copy()
    if cadet_interactions.empty:
        return {}

    cadet_interactions = cadet_interactions.merge(
        materials_df[["material_id", "topic_id"]], on="material_id", how="left"
    )

    mastery: dict[str, float] = {}
    for topic_id, group in cadet_interactions.groupby("topic_id"):
        scores = group["score"].dropna().values
        if len(scores) == 0:
            continue
        # Экспоненциальные веса: последние взаимодействия важнее
        weights = np.exp(np.linspace(0, 1, len(scores)))
        mastery[topic_id] = float(np.average(scores, weights=weights))

    return mastery


def compute_all_mastery(
    cadets_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    materials_df: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Расчёт mastery-скоров для всех курсантов."""
    all_mastery = {}
    for cadet_id in cadets_df["cadet_id"]:
        all_mastery[cadet_id] = compute_mastery_scores(
            cadet_id, interactions_df, materials_df
        )
    logger.info("Рассчитаны mastery-скоры для %d курсантов", len(all_mastery))
    return all_mastery


def get_cadet_seen_materials(cadet_id: str, interactions_df: pd.DataFrame) -> set[str]:
    """Множество материалов, с которыми курсант уже взаимодействовал."""
    cadet_interactions = interactions_df[interactions_df["cadet_id"] == cadet_id]
    return set(cadet_interactions["material_id"].tolist())


def is_cold_start(cadet_id: str, interactions_df: pd.DataFrame, threshold: int = 3) -> bool:
    """Проверка, является ли курсант 'холодным' (мало взаимодействий)."""
    count = len(interactions_df[interactions_df["cadet_id"] == cadet_id])
    return count < threshold
