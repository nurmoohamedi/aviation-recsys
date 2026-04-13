"""Тесты обработки холодного старта."""
import pandas as pd

from src.utils.graph import get_root_topics


def test_new_cadet_gets_only_root_topics(pipeline, new_cadet, empty_interactions, materials, graph):
    """Новый курсант получает рекомендации только из root-тем."""
    recs = pipeline.recommend(new_cadet, empty_interactions, materials)
    root_topics = set(get_root_topics(graph))
    for r in recs:
        assert r["topic_id"] in root_topics, (
            f"Рекомендация '{r['title']}' из темы '{r['topic_id']}' "
            f"не является root-темой. Root: {root_topics}"
        )


def test_cold_start_returns_k_recommendations(pipeline, new_cadet, empty_interactions, materials, configs):
    """Холодный старт возвращает top_k рекомендаций."""
    top_k = configs["recsys"].get("top_k", 5)
    recs = pipeline.recommend(new_cadet, empty_interactions, materials)
    assert len(recs) == top_k, f"Ожидалось {top_k} рекомендаций, получено {len(recs)}"


def test_cold_start_diverse_domains(pipeline, new_cadet, empty_interactions, materials):
    """Рекомендации для нового курсанта охватывают несколько доменов."""
    recs = pipeline.recommend(new_cadet, empty_interactions, materials)
    domains = set()
    for r in recs:
        topic = r["topic_id"]
        # root topics have distinct domains
        domains.add(topic.split("_")[0])
    assert len(domains) >= 2, f"Ожидалось >= 2 доменов, получено {len(domains)}: {domains}"


def test_cold_start_respects_learning_style(pipeline, empty_interactions, materials):
    """Визуальный курсант получает больше видео/диаграмм."""
    visual_cadet = pd.Series({
        "cadet_id": "C_VIS",
        "name": "Визуал",
        "learning_style": "visual",
        "experience_level": 2,
        "enrollment_date": "2026-04-01",
        "current_difficulty": 1,
    })
    recs = pipeline.recommend(visual_cadet, empty_interactions, materials)
    visual_formats = {"video", "diagram", "simulation"}
    visual_count = sum(1 for r in recs if r["format"] in visual_formats)
    assert visual_count >= 2, (
        f"Визуальному курсанту рекомендовано мало визуальных форматов: {visual_count}/5"
    )
