"""CLI демо рекомендательной системы для курсантов авиационного вуза."""
import argparse
import os
import sys

import pandas as pd

from src.data_generator import generate_all_data
from src.evaluation.metrics import evaluate_pipeline
from src.pipeline.preprocessor import load_data, compute_mastery_scores
from src.pipeline.recommender import create_pipeline
from src.utils.config import load_all_configs
from src.utils.graph import (
    get_root_topics,
    get_frontier_topics,
    topological_order,
    get_domains,
    load_prerequisites_graph,
)
from src.utils.logger import setup_logger


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_pipeline_and_data():
    """Инициализация пайплайна и загрузка данных."""
    configs = load_all_configs(os.path.join(BASE_DIR, "configs"))
    config = configs["recsys"]
    setup_logger(config)

    # Генерация данных если нет
    data_dir = os.path.join(BASE_DIR, config["data"]["output_dir"])
    if not os.path.exists(os.path.join(data_dir, "cadets.csv")):
        print("Генерация синтетических данных...")
        generate_all_data(config, data_dir)

    cadets, materials, interactions = load_data(config, BASE_DIR)
    pipeline, graph = create_pipeline(config, BASE_DIR)
    pipeline.fit(materials)
    return pipeline, graph, cadets, materials, interactions, config


def cmd_recommend_cadet(args):
    """Рекомендации для существующего курсанта."""
    pipeline, graph, cadets, materials, interactions, config = get_pipeline_and_data()

    cadet_row = cadets[cadets["cadet_id"] == args.cadet_id]
    if cadet_row.empty:
        print(f"Курсант {args.cadet_id} не найден. Доступные ID:")
        for cid in cadets["cadet_id"].head(10):
            print(f"  {cid}")
        return

    cadet = cadet_row.iloc[0]
    recs = pipeline.recommend(cadet, interactions, materials, top_k=args.top_k)

    print(f"\n{'='*60}")
    print(f"Рекомендации для: {cadet['name']} ({cadet['cadet_id']})")
    print(f"Стиль обучения: {cadet['learning_style']}")
    print(f"Уровень опыта: {cadet['experience_level']}")
    print(f"Текущая сложность: {cadet['current_difficulty']}")
    print(f"{'='*60}")

    mastery = compute_mastery_scores(cadet["cadet_id"], interactions, materials)
    if mastery:
        print("\nОсвоение тем:")
        for topic, score in sorted(mastery.items(), key=lambda x: -x[1]):
            bar = "#" * int(score * 20)
            print(f"  {topic:35s} [{bar:<20s}] {score:.2f}")

    print(f"\nТоп-{len(recs)} рекомендаций:")
    for i, r in enumerate(recs, 1):
        expl = r["explanation"]
        print(f"\n  {i}. {r['title']}")
        print(f"     Скор: {r['adapted_score']:.3f} | Формат: {r['format']} | Сложность: {r['difficulty']}")
        print(f"     Причина: {expl['reason']}")
        print(f"     {expl['detail']}")
        print(f"     {expl['format_rationale']}")
        print(f"     {expl['expected_effect']}")


def cmd_new_cadet(args):
    """Рекомендации для нового курсанта (холодный старт)."""
    pipeline, graph, cadets, materials, interactions, config = get_pipeline_and_data()

    cadet = pd.Series({
        "cadet_id": "C_NEW",
        "name": "Новый курсант",
        "learning_style": args.style,
        "experience_level": args.experience,
        "enrollment_date": "2026-04-12",
        "current_difficulty": max(1, args.experience - 1),
    })

    empty_interactions = pd.DataFrame(columns=interactions.columns)
    recs = pipeline.recommend(cadet, empty_interactions, materials, top_k=args.top_k)

    print(f"\n{'='*60}")
    print(f"Холодный старт: новый курсант")
    print(f"Стиль обучения: {args.style}")
    print(f"Уровень опыта: {args.experience}")
    print(f"{'='*60}")
    print(f"\nТоп-{len(recs)} рекомендаций:")
    for i, r in enumerate(recs, 1):
        expl = r["explanation"]
        print(f"\n  {i}. {r['title']}")
        print(f"     Скор: {r['adapted_score']:.3f} | Формат: {r['format']} | Сложность: {r['difficulty']}")
        print(f"     {expl['detail']}")
        print(f"     {expl['format_rationale']}")


def cmd_evaluate(args):
    """Оценка метрик пайплайна."""
    pipeline, graph, cadets, materials, interactions, config = get_pipeline_and_data()

    print("Выполняется оценка пайплайна...")
    metrics = evaluate_pipeline(pipeline, cadets, interactions, materials, config, graph)

    print(f"\n{'='*60}")
    print("Метрики рекомендательной системы")
    print(f"{'='*60}")
    for name, value in metrics.items():
        indicator = "+" if _is_good_metric(name, value) else "!"
        print(f"  [{indicator}] {name:35s}: {value:.4f}")

    print(f"\nОбщая оценка:")
    if metrics.get("prerequisite_violation_rate", 1) == 0.0:
        print("  Пререквизиты: НЕТ НАРУШЕНИЙ")
    else:
        print(f"  ВНИМАНИЕ: нарушения пререквизитов = {metrics['prerequisite_violation_rate']:.4f}")


def _is_good_metric(name, value):
    if name == "prerequisite_violation_rate":
        return value == 0.0
    if name == "difficulty_alignment":
        return value < 2.0
    return value > 0.1


def cmd_show_graph(args):
    """Визуализация графа пререквизитов."""
    prereq_path = os.path.join(BASE_DIR, "configs", "prerequisites.yaml")
    graph = load_prerequisites_graph(prereq_path)

    print(f"\n{'='*60}")
    print("Граф пререквизитов (топологический порядок)")
    print(f"{'='*60}")

    domains = get_domains(graph)
    for domain, topics in sorted(domains.items()):
        print(f"\n  [{domain.upper()}]")
        for topic in topics:
            node = graph.nodes[topic]
            prereqs = list(graph.predecessors(topic))
            successors = list(graph.successors(topic))
            prereq_str = f" <- {', '.join(prereqs)}" if prereqs else " (начальная тема)"
            print(f"    {node['display_name']}")
            print(f"      Пререквизиты:{prereq_str}")
            if successors:
                succ_names = [graph.nodes[s]["display_name"] for s in successors]
                print(f"      Открывает: {', '.join(succ_names)}")

    print(f"\n  Всего тем: {graph.number_of_nodes()}")
    print(f"  Связей: {graph.number_of_edges()}")
    print(f"  Root-темы: {', '.join(get_root_topics(graph))}")

    # Визуализация в файл
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx

        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        pos = nx.spring_layout(graph, seed=42, k=2)

        domain_colors = {
            "aerodynamics": "#FF6B6B",
            "navigation": "#4ECDC4",
            "meteorology": "#45B7D1",
            "atc": "#96CEB4",
            "flight": "#FFEAA7",
            "safety": "#DDA0DD",
        }
        colors = [domain_colors.get(graph.nodes[n].get("domain", ""), "#CCCCCC") for n in graph.nodes]
        labels = {n: graph.nodes[n].get("display_name", n) for n in graph.nodes}

        nx.draw(
            graph, pos, ax=ax,
            labels=labels, with_labels=True,
            node_color=colors, node_size=2000,
            font_size=7, font_family="sans-serif",
            edge_color="#888888", arrows=True, arrowsize=20,
        )
        ax.set_title("Граф пререквизитов: авиационное обучение", fontsize=14)

        output_path = os.path.join(BASE_DIR, "data", "generated", "prerequisites_graph.png")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n  Граф сохранён: {output_path}")
    except Exception as e:
        print(f"\n  (Визуализация недоступна: {e})")


def main():
    parser = argparse.ArgumentParser(
        description="Рекомендательная система для курсантов авиационного вуза"
    )
    subparsers = parser.add_subparsers(dest="command", help="Команда")

    # recommend
    p_rec = subparsers.add_parser("recommend", help="Рекомендации для курсанта")
    p_rec.add_argument("--cadet-id", required=True, help="ID курсанта (например, C001)")
    p_rec.add_argument("--top-k", type=int, default=5, help="Количество рекомендаций")

    # new-cadet
    p_new = subparsers.add_parser("new-cadet", help="Холодный старт: новый курсант")
    p_new.add_argument("--style", default="visual", choices=["visual", "auditory", "kinesthetic", "reading"])
    p_new.add_argument("--experience", type=int, default=2, choices=range(1, 6))
    p_new.add_argument("--top-k", type=int, default=5)

    # evaluate
    subparsers.add_parser("evaluate", help="Оценка метрик пайплайна")

    # show-graph
    subparsers.add_parser("show-graph", help="Показать граф пререквизитов")

    args = parser.parse_args()

    if args.command == "recommend":
        cmd_recommend_cadet(args)
    elif args.command == "new-cadet":
        cmd_new_cadet(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "show-graph":
        cmd_show_graph(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
