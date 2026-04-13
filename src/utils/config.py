import os
import yaml


def load_config(config_path: str) -> dict:
    """Загрузка YAML конфигурации."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Конфигурационный файл не найден: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_all_configs(base_dir: str = None) -> dict:
    """Загрузка всех конфигов проекта."""
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "..", "..", "configs")
    base_dir = os.path.abspath(base_dir)

    recsys = load_config(os.path.join(base_dir, "recsys.yaml"))
    prerequisites = load_config(os.path.join(base_dir, "prerequisites.yaml"))

    return {"recsys": recsys, "prerequisites": prerequisites}
