"""Small, dependency-free configuration loader for CLI tools."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALES = ("1.5b", "3b", "7b")


def config(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def training(scale, method):
    spec = config(scale)
    if method not in spec["methods"]:
        raise ValueError(f"Choose a method for {scale} from {list(spec['methods'])}")
    return config("common") | spec["training"] | spec["methods"][method]
