import networkx as nx

from src.utils.config import load_config


def load_prerequisites_graph(yaml_path: str) -> nx.DiGraph:
    """Загрузка графа пререквизитов из YAML и валидация DAG."""
    data = load_config(yaml_path)
    topics = data.get("topics", {})

    G = nx.DiGraph()
    for topic_id, info in topics.items():
        G.add_node(
            topic_id,
            display_name=info.get("display_name", topic_id),
            domain=info.get("domain", "unknown"),
        )

    for topic_id, info in topics.items():
        for prereq in info.get("prerequisites", []):
            if prereq not in topics:
                raise ValueError(
                    f"Пререквизит '{prereq}' для темы '{topic_id}' не найден в списке тем"
                )
            G.add_edge(prereq, topic_id)

    if not nx.is_directed_acyclic_graph(G):
        cycles = list(nx.simple_cycles(G))
        raise ValueError(f"Граф пререквизитов содержит циклы: {cycles}")

    return G


def get_root_topics(G: nx.DiGraph) -> list[str]:
    """Темы без пререквизитов (входные точки)."""
    return [n for n in G.nodes() if G.in_degree(n) == 0]


def get_all_prerequisites(G: nx.DiGraph, topic_id: str) -> set[str]:
    """Все транзитивные пререквизиты темы."""
    return nx.ancestors(G, topic_id)


def get_available_topics(
    G: nx.DiGraph, mastery_scores: dict[str, float], threshold: float
) -> set[str]:
    """Темы, для которых все пререквизиты освоены (mastery >= threshold)."""
    available = set()
    for topic_id in G.nodes():
        prereqs = get_all_prerequisites(G, topic_id)
        if all(mastery_scores.get(p, 0.0) >= threshold for p in prereqs):
            available.add(topic_id)
    return available


def get_frontier_topics(
    G: nx.DiGraph, mastery_scores: dict[str, float], threshold: float
) -> set[str]:
    """Доступные, но ещё не освоенные темы (граница обучения)."""
    available = get_available_topics(G, mastery_scores, threshold)
    return {t for t in available if mastery_scores.get(t, 0.0) < threshold}


def get_next_topics(G: nx.DiGraph, topic_id: str) -> list[str]:
    """Непосредственные последующие темы."""
    return list(G.successors(topic_id))


def topological_order(G: nx.DiGraph) -> list[str]:
    """Топологический порядок тем."""
    return list(nx.topological_sort(G))


def get_domains(G: nx.DiGraph) -> dict[str, list[str]]:
    """Группировка тем по доменам."""
    domains: dict[str, list[str]] = {}
    for node, data in G.nodes(data=True):
        domain = data.get("domain", "unknown")
        domains.setdefault(domain, []).append(node)
    return domains
