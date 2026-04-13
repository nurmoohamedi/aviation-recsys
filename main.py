"""Полный пайплайн: генерация данных → обучение → рекомендации → оценка."""
import json
import os

from src.data_generator import generate_all_data
from src.evaluation.metrics import evaluate_pipeline
from src.pipeline.preprocessor import load_data
from src.pipeline.recommender import create_pipeline
from src.utils.config import load_all_configs
from src.utils.logger import setup_logger


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    configs = load_all_configs(os.path.join(base_dir, "configs"))
    config = configs["recsys"]

    logger = setup_logger(config)
    logger.info("=" * 60)
    logger.info("Запуск полного пайплайна рекомендательной системы")
    logger.info("=" * 60)

    # 1. Генерация данных
    logger.info("Шаг 1: Генерация синтетических данных (seed=%d)", config.get("random_seed", 42))
    output_dir = os.path.join(base_dir, config["data"]["output_dir"])
    cadets_df, materials_df, interactions_df = generate_all_data(config, output_dir)
    print(f"\nДанные сгенерированы:")
    print(f"   Курсанты: {len(cadets_df)}")
    print(f"   Материалы: {len(materials_df)}")
    print(f"   Взаимодействия: {len(interactions_df)}")

    # 2. Загрузка и создание пайплайна
    logger.info("Шаг 2: Создание пайплайна рекомендаций")
    cadets_df, materials_df, interactions_df = load_data(config, base_dir)
    pipeline, graph = create_pipeline(config, base_dir)
    pipeline.fit(materials_df)
    print(f"\nПайплайн создан:")
    print(f"   Тем в графе: {graph.number_of_nodes()}")
    print(f"   Связей: {graph.number_of_edges()}")

    # 3. Пример рекомендаций
    print(f"\n{'='*60}")
    print("Пример рекомендаций для первых 3 курсантов:")
    print(f"{'='*60}")
    for i in range(min(3, len(cadets_df))):
        cadet = cadets_df.iloc[i]
        recs = pipeline.recommend(cadet, interactions_df, materials_df)
        print(f"\n{cadet['name']} (ID: {cadet['cadet_id']}, стиль: {cadet['learning_style']})")
        for j, r in enumerate(recs, 1):
            expl = r["explanation"]
            print(f"   {j}. {r['title']}")
            print(f"      Скор: {r['adapted_score']:.3f} | Формат: {r['format']} | Сложность: {r['difficulty']}")
            print(f"      Причина: {expl['detail']}")
            print(f"      Формат: {expl['format_rationale']}")
            print(f"      Эффект: {expl['expected_effect']}")

    # 4. Оценка
    logger.info("Шаг 3: Оценка пайплайна")
    metrics = evaluate_pipeline(pipeline, cadets_df, interactions_df, materials_df, config, graph)
    print(f"\n{'='*60}")
    print("Метрики оценки:")
    print(f"{'='*60}")
    for name, value in metrics.items():
        print(f"   {name:30s}: {value:.4f}")

    # Сохранение метрик
    metrics_path = os.path.join(base_dir, "data", "generated", "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nМетрики сохранены в {metrics_path}")

    logger.info("Пайплайн завершён успешно")
    print("\nПайплайн завершён успешно!")


if __name__ == "__main__":
    main()
