"""Model inventory helpers."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .backends import RapidMLXBackend
from .paths import home


@dataclass
class InventoryItem:
    source: str
    name: str
    path: str
    size_bytes: Optional[int] = None
    target: Optional[str] = None


def collect_inventory() -> List[InventoryItem]:
    items: List[InventoryItem] = []
    items.extend(_hf_cache())
    items.extend(_lmstudio_cache())
    return items


def inventory_as_dicts() -> List[Dict]:
    return [asdict(item) for item in collect_inventory()]


def rapid_models_text(args: Optional[List[str]] = None) -> str:
    backend = RapidMLXBackend()
    result = backend.models(args)
    text = result.stdout + result.stderr
    if not _skip_models_footer(args or []):
        text += _models_fit_footer()
    return text


def _skip_models_footer(args: List[str]) -> bool:
    return any(arg in {"--cached", "-c", "--help", "-h"} for arg in args)


def _models_fit_footer() -> str:
    return """

  Will it fit on this machine?
  ---------------------------------------------------------------------
  No automatic filter. Rapid-mlx's `Suffix tier` field shows benchmark
  behavior, not RAM compatibility. Rule of thumb on M1 Max 64 GB:

    * Model weights ceiling: ~30 GB safe (leaves room for KV cache + OS + browser)
    * At MLX 4-bit (~0.5 bytes/param): safe up to ~60 B dense, or ~80 B MoE
    * At MLX 8-bit (~1 byte/param): safe up to ~30 B
    * At bf16 (~2 bytes/param): safe up to ~15 B
"""


def _hf_cache() -> List[InventoryItem]:
    root = Path(os.environ.get("HF_HOME", str(home() / ".cache" / "huggingface"))) / "hub"
    items: List[InventoryItem] = []
    if not root.exists():
        return items
    for path in sorted(root.glob("models--*")):
        name = path.name.replace("models--", "").replace("--", "/")
        items.append(InventoryItem("huggingface", name, str(path), _dir_size(path)))
    return items


def _lmstudio_cache() -> List[InventoryItem]:
    root = Path(os.environ.get("LMSTUDIO_MODELS_DIR", str(home() / ".cache" / "lm-studio" / "models")))
    items: List[InventoryItem] = []
    if not root.exists():
        return items
    for org in sorted(root.iterdir()):
        if not org.is_dir():
            continue
        for model in sorted(org.iterdir()):
            if not (model.is_dir() or model.is_symlink()):
                continue
            name = f"{org.name}/{model.name}"
            target = os.readlink(str(model)) if model.is_symlink() else None
            size = None if model.is_symlink() else _dir_size(model)
            items.append(InventoryItem("lmstudio", name, str(model), size, target))
    return items


def _dir_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total
