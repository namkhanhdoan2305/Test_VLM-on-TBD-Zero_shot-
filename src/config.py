import json
import os
from pathlib import Path
from typing import Any


def load_dataset_config(path: str | Path = "configs/datasets.json") -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model_config(
    model_key: str,
    path: str | Path = "configs/models.json",
) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        models = json.load(f)
    if model_key not in models:
        available = ", ".join(sorted(models.keys()))
        raise ValueError(f"Unknown model key {model_key!r}. Available: {available}")
    return models[model_key]


def resolve_split(video_id: str, cfg: dict[str, Any]) -> str:
    if video_id in cfg.get("dev_clips", ()):
        return "dev"
    if video_id in cfg.get("test_clips", ()):
        return "test"
    if video_id in cfg.get("train_clips", ()):
        return "train"
    return "unknown"


def get_hf_token(explicit_token: str | None = None) -> str | None:
    if explicit_token:
        return explicit_token
    env_token = os.environ.get("HF_TOKEN")
    if env_token:
        return env_token
    try:
        from kaggle_secrets import UserSecretsClient

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret:
            return secret
    except Exception:
        return None
    return None
