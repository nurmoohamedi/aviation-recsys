"""Тесты выхода рекомендательной системы."""
import pandas as pd


def test_returns_exactly_k_items(pipeline, cadets, interactions, materials, configs):
    """Система возвращает ровно K рекомендаций."""
    top_k = configs["recsys"].get("top_k", 5)
    cadet = cadets.iloc[0]
    recs = pipeline.recommend(cadet, interactions, materials)
    assert len(recs) == top_k, f"Ожидалось {top_k} рекомендаций, получено {len(recs)}"


def test_no_duplicate_recommendations(pipeline, cadets, interactions, materials):
    """Все рекомендации уникальны."""
    cadet = cadets.iloc[0]
    recs = pipeline.recommend(cadet, interactions, materials)
    ids = [r["material_id"] for r in recs]
    assert len(ids) == len(set(ids)), f"Найдены дубликаты: {ids}"


def test_each_recommendation_has_explanation(pipeline, cadets, interactions, materials):
    """Каждая рекомендация содержит полное объяснение."""
    cadet = cadets.iloc[0]
    recs = pipeline.recommend(cadet, interactions, materials)
    required_fields = {"reason", "detail", "format_rationale", "expected_effect"}
    for r in recs:
        assert "explanation" in r, f"Отсутствует explanation для {r['material_id']}"
        explanation = r["explanation"]
        for field in required_fields:
            assert field in explanation, (
                f"Отсутствует поле '{field}' в explanation для {r['material_id']}"
            )
            assert explanation[field], (
                f"Пустое поле '{field}' в explanation для {r['material_id']}"
            )


def test_scores_within_bounds(pipeline, cadets, interactions, materials):
    """Все скоры в допустимых пределах."""
    cadet = cadets.iloc[0]
    recs = pipeline.recommend(cadet, interactions, materials)
    for r in recs:
        assert 0.0 <= r["adapted_score"] <= 2.0, (
            f"Скор {r['adapted_score']} вне допустимого диапазона для {r['material_id']}"
        )


def test_empty_catalog_returns_empty(pipeline, cadets, interactions):
    """Пустой каталог материалов → пустой результат."""
    empty_materials = pd.DataFrame(columns=[
        "material_id", "title", "topic_id", "format",
        "difficulty", "duration_minutes", "tags", "description",
    ])
    cadet = cadets.iloc[0]
    # Нужно переобучить модель на пустых данных
    from src.pipeline.recommender import RecommendationPipeline
    from src.utils.graph import load_prerequisites_graph
    import os
    graph = load_prerequisites_graph(
        os.path.join(os.path.dirname(__file__), "..", "configs", "prerequisites.yaml")
    )
    temp_pipeline = RecommendationPipeline(pipeline.config, graph)
    temp_pipeline.fit(empty_materials)
    recs = temp_pipeline.recommend(cadet, interactions, empty_materials)
    assert recs == [], f"Ожидался пустой список, получено {len(recs)} рекомендаций"


def test_missing_cadet_graceful(pipeline, materials):
    """Неизвестный курсант → cold-start путь (не падение)."""
    unknown_cadet = pd.Series({
        "cadet_id": "C_UNKNOWN",
        "name": "Неизвестный",
        "learning_style": "auditory",
        "experience_level": 1,
        "enrollment_date": "2026-04-01",
        "current_difficulty": 1,
    })
    empty = pd.DataFrame(columns=[
        "interaction_id", "cadet_id", "material_id", "timestamp",
        "score", "completed", "time_spent_minutes", "rating",
    ])
    recs = pipeline.recommend(unknown_cadet, empty, materials)
    assert len(recs) > 0, "Для неизвестного курсанта должен работать cold-start"
