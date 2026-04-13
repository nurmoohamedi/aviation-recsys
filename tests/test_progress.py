"""Тесты адаптации к прогрессу курсанта."""
import pandas as pd

from src.pipeline.preprocessor import compute_mastery_scores
from src.utils.graph import get_root_topics, get_all_prerequisites


def _make_interactions_with_mastery(cadet_id, materials_df, topic_id, score, count=5):
    """Создать взаимодействия для заданного уровня mastery на теме."""
    topic_materials = materials_df[materials_df["topic_id"] == topic_id]
    rows = []
    for i in range(min(count, len(topic_materials))):
        mat = topic_materials.iloc[i % len(topic_materials)]
        rows.append({
            "interaction_id": f"TEST_{i}",
            "cadet_id": cadet_id,
            "material_id": mat["material_id"],
            "timestamp": f"2026-04-{i+1:02d} 10:00",
            "score": score,
            "completed": True,
            "time_spent_minutes": 30,
            "rating": 4,
        })
    return pd.DataFrame(rows)


def test_mastery_unlocks_next_topic(pipeline, materials, graph):
    """Высокая mastery на базовой теме открывает продвинутую."""
    cadet = pd.Series({
        "cadet_id": "C_PROG1",
        "name": "Прогрессивный",
        "learning_style": "visual",
        "experience_level": 3,
        "enrollment_date": "2026-04-01",
        "current_difficulty": 2,
    })
    # Высокие оценки по аэродинамике
    interactions = _make_interactions_with_mastery("C_PROG1", materials, "aerodynamics_basics", 0.9, 5)
    recs = pipeline.recommend(cadet, interactions, materials)
    rec_topics = {r["topic_id"] for r in recs}
    # Должна появиться aerodynamics_advanced или другие темы, зависящие от aerodynamics_basics
    assert "aerodynamics_advanced" in rec_topics or "flight_basics" in rec_topics or "meteorology_aviation" in rec_topics, (
        f"Освоение aerodynamics_basics должно открывать зависимые темы. Получены: {rec_topics}"
    )


def test_prerequisite_never_violated(pipeline, materials, graph):
    """Пререквизиты никогда не нарушаются."""
    cadet = pd.Series({
        "cadet_id": "C_PREREQ",
        "name": "Тестовый",
        "learning_style": "reading",
        "experience_level": 1,
        "enrollment_date": "2026-04-01",
        "current_difficulty": 1,
    })
    # Пустая история — только root topics должны быть доступны
    empty = pd.DataFrame(columns=[
        "interaction_id", "cadet_id", "material_id", "timestamp",
        "score", "completed", "time_spent_minutes", "rating",
    ])
    recs = pipeline.recommend(cadet, empty, materials)
    mastery = compute_mastery_scores("C_PREREQ", empty, materials)
    threshold = pipeline.config.get("adaptation", {}).get("mastery_threshold", 0.8)

    for r in recs:
        prereqs = get_all_prerequisites(graph, r["topic_id"])
        for p in prereqs:
            assert mastery.get(p, 0.0) >= threshold, (
                f"Нарушение пререквизита: рекомендован '{r['title']}' (тема {r['topic_id']}), "
                f"но пререквизит '{p}' не освоен (mastery={mastery.get(p, 0.0):.2f} < {threshold})"
            )


def test_struggle_changes_format(pipeline, materials):
    """При низких оценках рекомендуется альтернативный формат."""
    cadet = pd.Series({
        "cadet_id": "C_STRUGGLE",
        "name": "Затруднения",
        "learning_style": "kinesthetic",
        "experience_level": 2,
        "enrollment_date": "2026-04-01",
        "current_difficulty": 1,
    })
    # Низкие оценки на text-формате навигации
    nav_text = materials[
        (materials["topic_id"] == "navigation_basics") & (materials["format"] == "text")
    ]
    if nav_text.empty:
        return  # skip if no text materials

    rows = []
    for i in range(3):
        mat = nav_text.iloc[0]
        rows.append({
            "interaction_id": f"FAIL_{i}",
            "cadet_id": "C_STRUGGLE",
            "material_id": mat["material_id"],
            "timestamp": f"2026-04-{i+1:02d} 10:00",
            "score": 0.2,
            "completed": False,
            "time_spent_minutes": 10,
            "rating": 1,
        })
    interactions = pd.DataFrame(rows)
    recs = pipeline.recommend(cadet, interactions, materials)

    # Среди рекомендаций по nav_basics должны быть не-text форматы
    nav_recs = [r for r in recs if r["topic_id"] == "navigation_basics"]
    if nav_recs:
        formats = {r["format"] for r in nav_recs}
        assert "text" not in formats or len(formats) > 1, (
            "При затруднениях на text-формате должны рекомендоваться альтернативные форматы"
        )


def test_difficulty_adaptation(pipeline, materials, configs):
    """Проверка корректировки сложности."""
    from src.pipeline.adapter import ProgressAdapter
    adapter = ProgressAdapter(configs["recsys"])

    cadet_high = pd.Series({
        "cadet_id": "C_HIGH", "current_difficulty": 2,
    })
    mastery_high = {"aerodynamics_basics": 0.9, "navigation_basics": 0.85}
    new_diff = adapter.adjust_difficulty(cadet_high, mastery_high)
    assert new_diff == 3, f"При высоком mastery сложность должна вырасти до 3, получено {new_diff}"

    cadet_low = pd.Series({
        "cadet_id": "C_LOW", "current_difficulty": 3,
    })
    mastery_low = {"aerodynamics_basics": 0.3, "navigation_basics": 0.2}
    new_diff = adapter.adjust_difficulty(cadet_low, mastery_low)
    assert new_diff == 2, f"При низком mastery сложность должна снизиться до 2, получено {new_diff}"
