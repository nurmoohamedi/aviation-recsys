import logging
import os


def setup_logger(config: dict) -> logging.Logger:
    """Настройка логирования пайплайна."""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"))
    fmt = log_cfg.get("format", "%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log_file = log_cfg.get("file", "logs/pipeline.log")

    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("aviation_recsys")
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(fmt)

        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    return logger


def get_logger(name: str = "aviation_recsys") -> logging.Logger:
    """Получить логгер по имени."""
    return logging.getLogger(name)
