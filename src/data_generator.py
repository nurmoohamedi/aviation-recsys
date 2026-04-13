import os

import numpy as np
import pandas as pd

from src.utils.config import load_config


LEARNING_STYLES = ["visual", "auditory", "kinesthetic", "reading"]

FORMATS = ["video", "text", "simulation", "test", "diagram", "practice_exercise", "lecture_audio"]

MATERIAL_TEMPLATES = {
    "aerodynamics_basics": [
        ("Подъёмная сила и принципы полёта", "video", "подъёмная сила крыло аэродинамика давление"),
        ("Аэродинамические силы: текстовый курс", "text", "сопротивление тяга вес подъёмная сила"),
        ("Профили крыла: интерактивная диаграмма", "diagram", "профиль крыла NACA обтекание"),
        ("Основы аэродинамики: симулятор обтекания", "simulation", "обтекание поток ламинарный турбулентный"),
        ("Тест: основы аэродинамики", "test", "аэродинамика основы проверка знаний"),
        ("Аэродинамика: практические задачи", "practice_exercise", "расчёт подъёмной силы задачи"),
        ("Лекция: введение в аэродинамику", "lecture_audio", "аэродинамика введение лекция"),
        ("Закон Бернулли в авиации", "video", "бернулли давление скорость поток"),
    ],
    "aerodynamics_advanced": [
        ("Сваливание и штопор: теория", "video", "сваливание штопор критический угол атаки"),
        ("Высотная аэродинамика", "text", "высота плотность число маха сжимаемость"),
        ("Симулятор: режимы обтекания крыла", "simulation", "обтекание срыв потока вихри"),
        ("Аэродинамика вертолёта", "text", "несущий винт авторотация вертолёт"),
        ("Тест: продвинутая аэродинамика", "test", "продвинутая аэродинамика расчёты"),
        ("Диаграмма: поляра крыла", "diagram", "поляра Cy Cx качество крыла"),
    ],
    "navigation_basics": [
        ("Основы воздушной навигации", "video", "навигация курс пеленг координаты"),
        ("Компас и магнитное склонение", "text", "компас магнитное склонение девиация"),
        ("Чтение аэронавигационных карт", "diagram", "карта масштаб условные обозначения"),
        ("Навигация: практика с картой", "practice_exercise", "прокладка маршрута карта расчёт"),
        ("Тест: основы навигации", "test", "навигация основы проверка"),
        ("Координатные системы в авиации", "lecture_audio", "координаты широта долгота"),
        ("Навигационный треугольник скоростей", "video", "путевая скорость ветер снос"),
    ],
    "navigation_instruments": [
        ("VOR и NDB навигация", "video", "VOR NDB радионавигация пеленг"),
        ("GPS в авиации", "text", "GPS GNSS спутниковая навигация точность"),
        ("Симулятор: работа с VOR", "simulation", "VOR индикатор курс радиал"),
        ("ILS: система посадки по приборам", "diagram", "ILS глиссада курсовой маяк"),
        ("Тест: навигационные приборы", "test", "приборы навигация VOR NDB GPS"),
        ("Практика: расчёт по VOR", "practice_exercise", "VOR расчёт пеленг расстояние"),
    ],
    "navigation_advanced": [
        ("RNAV и PBN навигация", "video", "RNAV PBN RNP зональная навигация"),
        ("Планирование маршрута: FPL", "text", "план полёта FPL маршрут эшелон"),
        ("Симулятор: маршрутный полёт", "simulation", "маршрут waypoints коррекция"),
        ("Навигация в особых условиях", "text", "полярная навигация океаническая MNPS"),
        ("Тест: маршрутное планирование", "test", "маршрут планирование навигация"),
        ("Практика: составление FPL", "practice_exercise", "FPL заполнение маршрут расчёт"),
    ],
    "meteorology_basics": [
        ("Атмосфера и её свойства", "video", "атмосфера давление температура высота"),
        ("Облака и осадки", "text", "облака кучевые слоистые осадки"),
        ("Чтение METAR и TAF", "diagram", "METAR TAF прогноз погода"),
        ("Ветер: образование и виды", "lecture_audio", "ветер бриз муссон турбулентность"),
        ("Тест: основы метеорологии", "test", "метеорология основы атмосфера"),
        ("Практика: декодирование METAR", "practice_exercise", "METAR декодирование погода"),
        ("Атмосферные фронты", "video", "фронт тёплый холодный окклюзия"),
    ],
    "meteorology_aviation": [
        ("Опасные метеоявления для авиации", "video", "обледенение сдвиг ветра гроза турбулентность"),
        ("Чтение карт особых явлений (SIGWX)", "diagram", "SIGWX карта струйное течение"),
        ("Симулятор: полёт в сложных метеоусловиях", "simulation", "IMC облачность обледенение"),
        ("Микроклимат аэродрома", "text", "аэродром видимость туман инверсия"),
        ("Тест: авиационная метеорология", "test", "авиаметеорология опасные явления"),
        ("Практика: анализ погоды для полёта", "practice_exercise", "брифинг погода принятие решения"),
    ],
    "atc_basics": [
        ("Воздушное пространство: классификация", "video", "воздушное пространство класс A B C D"),
        ("Правила визуальных полётов (VFR)", "text", "VFR правила минимумы видимость"),
        ("Правила полётов по приборам (IFR)", "text", "IFR правила эшелонирование"),
        ("Тест: основы ATC", "test", "ATC управление воздушным движением"),
        ("Схема: структура воздушного пространства", "diagram", "структура зоны районы"),
        ("Лекция: введение в УВД", "lecture_audio", "УВД диспетчер пилот взаимодействие"),
    ],
    "atc_radiotelephony": [
        ("Фразеология радиообмена", "video", "фразеология радиообмен позывной"),
        ("Стандартные фразы ICAO", "text", "ICAO фразеология affirm negative roger wilco"),
        ("Симулятор: радиообмен с диспетчером", "simulation", "радиообмен вышка подход разрешение"),
        ("Практика: ведение радиосвязи", "practice_exercise", "радиосвязь фразы разрешение запрос"),
        ("Тест: радиотелефонные процедуры", "test", "радиообмен фразеология процедуры"),
        ("Аудио-примеры радиообмена", "lecture_audio", "радиообмен примеры аудио реальные"),
    ],
    "atc_advanced": [
        ("Действия при потере связи", "video", "потеря связи аварийная процедура транспондер"),
        ("Нестандартные ситуации в УВД", "text", "конфликт эшелонов TCAS нарушение"),
        ("Симулятор: аварийные процедуры УВД", "simulation", "аварийная ситуация перехват отказ"),
        ("Координация между секторами УВД", "text", "координация передача сектор FIR"),
        ("Тест: нестандартные ситуации", "test", "нестандартные ситуации УВД аварийные"),
        ("Практика: принятие решений УВД", "practice_exercise", "решение конфликт приоритет"),
    ],
    "flight_basics": [
        ("Четыре силы полёта", "video", "тяга сопротивление подъёмная сила вес"),
        ("Управление самолётом: оси и рули", "text", "крен тангаж рыскание элерон руль"),
        ("Симулятор: прямолинейный полёт", "simulation", "прямолинейный полёт триммер высота"),
        ("Взлёт и посадка: основы", "video", "взлёт посадка глиссада выравнивание"),
        ("Тест: основы пилотирования", "test", "пилотирование основы управление"),
        ("Диаграмма: приборная панель", "diagram", "приборы высотомер вариометр авиагоризонт"),
        ("Практика: предполётная подготовка", "practice_exercise", "чек-лист осмотр подготовка"),
    ],
    "simulator_vfr": [
        ("VFR полёт по кругу", "simulation", "круг аэродром VFR визуальный заход"),
        ("Визуальная навигация по ориентирам", "video", "ориентиры визуальная навигация карта"),
        ("Симулятор: полёт по маршруту VFR", "simulation", "маршрут VFR контрольные точки"),
        ("Особенности VFR в горной местности", "text", "горы долина ветер VFR опасности"),
        ("Тест: визуальные полёты", "test", "VFR полёт визуальный правила"),
        ("Практика: планирование VFR полёта", "practice_exercise", "VFR план маршрут погода"),
    ],
    "simulator_ifr": [
        ("Полёт по приборам: базовые процедуры", "simulation", "IFR приборы сканирование"),
        ("Заход по ILS", "simulation", "ILS заход глиссада курс посадка"),
        ("Процедурный заход: NDB и VOR", "video", "процедурный заход NDB VOR схема"),
        ("Ожидание в зоне (holding)", "text", "holding зона ожидание вход схема"),
        ("Тест: полёты по приборам", "test", "IFR приборный полёт процедуры"),
        ("Практика: расчёт захода", "practice_exercise", "заход расчёт минимумы DA MDA"),
    ],
    "emergency_procedures": [
        ("Отказ двигателя: действия пилота", "video", "отказ двигатель вынужденная посадка"),
        ("Пожар на борту", "text", "пожар двигатель кабина действия тушение"),
        ("Симулятор: аварийные ситуации", "simulation", "аварийная ситуация отказ действия"),
        ("Разгерметизация кабины", "text", "разгерметизация кислород снижение"),
        ("Тест: аварийные процедуры", "test", "аварийные процедуры действия отказ"),
        ("Практика: принятие решений в аварийной ситуации", "practice_exercise", "решение аварийная CRM приоритет"),
    ],
    "crew_resource_management": [
        ("Основы CRM", "video", "CRM коммуникация лидерство ситуационная осведомлённость"),
        ("Человеческий фактор в авиации", "text", "человеческий фактор ошибки усталость стресс"),
        ("Модель SHELL", "diagram", "SHELL software hardware environment liveware"),
        ("Симулятор: работа в экипаже", "simulation", "экипаж координация распределение задач"),
        ("Тест: CRM", "test", "CRM экипаж управление ресурсами"),
        ("Анализ авиационных инцидентов", "lecture_audio", "инцидент расследование причины CRM"),
    ],
}

RUSSIAN_NAMES = [
    "Иванов Алексей", "Петров Дмитрий", "Сидоров Артём", "Козлов Михаил",
    "Новиков Сергей", "Морозов Андрей", "Волков Николай", "Соловьёв Павел",
    "Васильев Кирилл", "Зайцев Егор", "Смирнов Максим", "Кузнецов Данил",
    "Попов Илья", "Лебедев Роман", "Семёнов Владислав", "Голубев Тимур",
    "Виноградов Денис", "Богданов Антон", "Фёдоров Олег", "Михайлов Владимир",
    "Беляев Станислав", "Тарасов Юрий", "Белов Константин", "Комаров Геннадий",
    "Орлов Валерий", "Киселёв Марат", "Макаров Арсений", "Андреев Борис",
    "Ковалёв Эдуард", "Ильин Руслан", "Гусев Степан", "Титов Виталий",
    "Кудрявцев Леонид", "Баранов Игнат", "Куликов Вадим", "Алексеев Глеб",
    "Степанов Тимофей", "Яковлев Фёдор", "Сорокин Пётр", "Данилов Марк",
    "Королёв Захар", "Григорьев Георгий", "Романов Давид", "Захаров Лев",
    "Борисов Ярослав", "Герасимов Матвей", "Пономарёв Всеволод", "Крылов Никита",
    "Максимов Филипп", "Жуков Иван",
]


def generate_cadets(rng: np.random.Generator, num_cadets: int) -> pd.DataFrame:
    """Генерация синтетических данных курсантов."""
    cadets = []
    names = RUSSIAN_NAMES[:num_cadets]
    for i in range(num_cadets):
        cadets.append({
            "cadet_id": f"C{i+1:03d}",
            "name": names[i] if i < len(names) else f"Курсант_{i+1}",
            "learning_style": rng.choice(LEARNING_STYLES),
            "experience_level": int(rng.integers(1, 6)),
            "enrollment_date": f"2026-0{rng.integers(1, 4)}-{rng.integers(1, 29):02d}",
            "current_difficulty": int(rng.integers(1, 4)),
        })
    return pd.DataFrame(cadets)


def generate_materials(topic_templates: dict) -> pd.DataFrame:
    """Генерация учебных материалов из шаблонов."""
    materials = []
    mat_id = 1
    for topic_id, templates in topic_templates.items():
        for title, fmt, tags in templates:
            materials.append({
                "material_id": f"M{mat_id:03d}",
                "title": title,
                "topic_id": topic_id,
                "format": fmt,
                "difficulty": _topic_difficulty(topic_id),
                "duration_minutes": _format_duration(fmt),
                "tags": tags,
                "description": f"{title}. Тема: {topic_id.replace('_', ' ')}. Формат: {fmt}.",
            })
            mat_id += 1
    return pd.DataFrame(materials)


def _topic_difficulty(topic_id: str) -> int:
    """Базовая сложность темы на основе глубины в графе."""
    depth_map = {
        "aerodynamics_basics": 1, "navigation_basics": 1, "meteorology_basics": 1, "atc_basics": 1,
        "aerodynamics_advanced": 3, "navigation_instruments": 2, "meteorology_aviation": 3,
        "atc_radiotelephony": 2, "flight_basics": 2,
        "navigation_advanced": 4, "atc_advanced": 4, "simulator_vfr": 3,
        "crew_resource_management": 3, "emergency_procedures": 4,
        "simulator_ifr": 5,
    }
    return depth_map.get(topic_id, 2)


def _format_duration(fmt: str) -> int:
    """Типичная длительность для формата."""
    durations = {
        "video": 25, "text": 40, "simulation": 60, "test": 20,
        "diagram": 15, "practice_exercise": 45, "lecture_audio": 35,
    }
    return durations.get(fmt, 30)


def generate_interactions(
    rng: np.random.Generator,
    cadets_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    num_interactions: int,
    prerequisites_graph=None,
) -> pd.DataFrame:
    """Генерация синтетических взаимодействий курсантов с материалами."""
    interactions = []

    root_topic_materials = materials_df[
        materials_df["topic_id"].isin([
            "aerodynamics_basics", "navigation_basics",
            "meteorology_basics", "atc_basics",
        ])
    ]["material_id"].tolist()

    all_materials = materials_df["material_id"].tolist()

    for i in range(num_interactions):
        cadet = cadets_df.iloc[rng.integers(0, len(cadets_df))]

        # Большинство взаимодействий — с начальными темами
        if rng.random() < 0.6:
            material_id = rng.choice(root_topic_materials)
        else:
            material_id = rng.choice(all_materials)

        material = materials_df[materials_df["material_id"] == material_id].iloc[0]
        difficulty_gap = material["difficulty"] - cadet["experience_level"]
        base_score = max(0.1, min(1.0, 0.7 - difficulty_gap * 0.15 + rng.normal(0, 0.1)))
        score = round(float(np.clip(base_score, 0.0, 1.0)), 2)

        completed = score > 0.3 or rng.random() > 0.2

        day_offset = int(rng.integers(0, 60))
        timestamp = f"2026-01-{(day_offset % 28) + 1:02d} {rng.integers(8, 20):02d}:{rng.integers(0, 60):02d}"

        interactions.append({
            "interaction_id": f"I{i+1:04d}",
            "cadet_id": cadet["cadet_id"],
            "material_id": material_id,
            "timestamp": timestamp,
            "score": score,
            "completed": completed,
            "time_spent_minutes": int(material["duration_minutes"] * (0.5 + rng.random())),
            "rating": int(rng.integers(1, 6)) if rng.random() > 0.3 else None,
        })

    return pd.DataFrame(interactions)


def generate_all_data(config: dict, output_dir: str = None):
    """Генерация всех синтетических данных."""
    seed = config.get("random_seed", 42)
    data_cfg = config.get("data", {})
    rng = np.random.default_rng(seed)

    if output_dir is None:
        output_dir = data_cfg.get("output_dir", "data/generated")
    os.makedirs(output_dir, exist_ok=True)

    num_cadets = data_cfg.get("num_cadets", 50)
    num_interactions = data_cfg.get("num_interactions", 800)

    cadets_df = generate_cadets(rng, num_cadets)
    materials_df = generate_materials(MATERIAL_TEMPLATES)
    interactions_df = generate_interactions(rng, cadets_df, materials_df, num_interactions)

    cadets_path = os.path.join(output_dir, data_cfg.get("cadets_file", "cadets.csv"))
    materials_path = os.path.join(output_dir, data_cfg.get("materials_file", "materials.csv"))
    interactions_path = os.path.join(output_dir, data_cfg.get("interactions_file", "interactions.csv"))

    cadets_df.to_csv(cadets_path, index=False, encoding="utf-8")
    materials_df.to_csv(materials_path, index=False, encoding="utf-8")
    interactions_df.to_csv(interactions_path, index=False, encoding="utf-8")

    return cadets_df, materials_df, interactions_df


if __name__ == "__main__":
    from src.utils.config import load_all_configs
    configs = load_all_configs()
    cadets, materials, interactions = generate_all_data(configs["recsys"])
    print(f"Сгенерировано: {len(cadets)} курсантов, {len(materials)} материалов, {len(interactions)} взаимодействий")
