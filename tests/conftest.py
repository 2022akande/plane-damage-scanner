"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from scanner.config import AppConfig

CONFIG_PATH = "configs/demo.yaml"


@pytest.fixture
def cfg() -> AppConfig:
    return AppConfig.load(CONFIG_PATH)


@pytest.fixture
def frame_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
