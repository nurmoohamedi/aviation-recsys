import os
import sys

import pandas as pd
import pytest

# Добавляем корень проекта в путь
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generator import generate_all_data, MATERIAL_TEMPLATES, generate_materials
from src.utils.config import load_all_configs
from src.utils.graph import load_prerequisites_graph
from src.pipeline.recommender import RecommendationPipeline


@pytest.fixture(scope="session")
def project_dir():
    return os.path.join(os.path.dirname(__file__), "..")


@pytest.fixture(scope="session")
def configs(project_dir):
    configs_dir = os.path.join(project_dir, "configs")
    return load_all_configs(configs_dir)


@pytest.fixture(scope="session")
def graph(project_dir):
    return load_prerequisites_graph(os.path.join(project_dir, "configs", "prerequisites.yaml"))


@pytest.fixture(scope="session")
def generated_data(configs, project_dir):
    output_dir = os.path.join(project_dir, "data", "generated")
    cadets, materials, interactions = generate_all_data(configs["recsys"], output_dir)
    return cadets, materials, interactions


@pytest.fixture(scope="session")
def cadets(generated_data):
    return generated_data[0]


@pytest.fixture(scope="session")
def materials(generated_data):
    return generated_data[1]


@pytest.fixture(scope="session")
def interactions(generated_data):
    return generated_data[2]


@pytest.fixture(scope="session")
def pipeline(configs, graph, materials):
    p = RecommendationPipeline(configs["recsys"], graph)
    p.fit(materials)
    return p


@pytest.fixture
def new_cadet():
    """Курсант без истории взаимодействий (холодный старт)."""
    return pd.Series({
        "cadet_id": "C_NEW",
        "name": "Новый Курсант",
        "learning_style": "visual",
        "experience_level": 2,
        "enrollment_date": "2026-04-01",
        "current_difficulty": 1,
    })


@pytest.fixture
def empty_interactions():
    return pd.DataFrame(columns=[
        "interaction_id", "cadet_id", "material_id", "timestamp",
        "score", "completed", "time_spent_minutes", "rating",
    ])
