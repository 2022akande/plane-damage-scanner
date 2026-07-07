import pytest
from pydantic import ValidationError

from scanner.config import AppConfig


def test_demo_config_loads(cfg):
    assert cfg.model.classes[0] == "dent"
    assert 0 < cfg.model.conf_threshold < 1
    assert cfg.ingest.sample_fps == 2.0
    assert cfg.postprocess.severity.thresholds["high"] >= \
        cfg.postprocess.severity.thresholds["medium"]


def test_missing_config_raises():
    with pytest.raises(FileNotFoundError):
        AppConfig.load("configs/does-not-exist.yaml")


def test_duplicate_classes_rejected():
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"model": {"classes": ["dent", "dent"]}})


def test_empty_classes_rejected():
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"model": {"classes": []}})


def test_severity_high_below_medium_rejected():
    with pytest.raises(ValidationError):
        AppConfig.model_validate({
            "model": {"classes": ["dent"]},
            "postprocess": {"severity": {"thresholds": {"medium": 0.5, "high": 0.1}}},
        })


def test_severity_unknown_class_rejected():
    with pytest.raises(ValidationError):
        AppConfig.model_validate({
            "model": {"classes": ["dent"]},
            "postprocess": {"severity": {"class_weights": {"ghost": 1.0}}},
        })
