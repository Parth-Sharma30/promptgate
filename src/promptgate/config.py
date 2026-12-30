"""Configuration discovery and YAML validation for PromptGate."""

from __future__ import annotations

from pathlib import Path

import yaml

from promptgate.models import GatewayConfig


def resolve_default_config_path() -> Path:
    """Locate config/gateway.yaml relative to CWD or package root."""
    cwd_candidate = Path.cwd() / "config" / "gateway.yaml"
    if cwd_candidate.is_file():
        return cwd_candidate

    pkg_candidate = Path(__file__).resolve().parents[2] / "config" / "gateway.yaml"
    if pkg_candidate.is_file():
        return pkg_candidate

    return cwd_candidate


def load_config(path: Path | None = None) -> GatewayConfig:
    """Load and validate GatewayConfig from a YAML file."""
    target = path.expanduser().resolve() if path else resolve_default_config_path()
    if not target.is_file():
        raise FileNotFoundError(f"Gateway config file not found: {target}")

    with target.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)

    if not isinstance(raw_data, dict):
        raise TypeError(f"Gateway config file must contain a YAML mapping: {target}")

    return GatewayConfig.model_validate(raw_data)
