"""Shared pytest fixtures for nl-bess-coopt."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config_parser import AppConfig, load_all_configs

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return absolute path to the repository root."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def app_config() -> AppConfig:
    """Load validated application configs from the repository configs directory."""
    return load_all_configs(PROJECT_ROOT / "configs")
