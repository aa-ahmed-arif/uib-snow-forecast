"""Tests for gee.ee_utils: config loading and EE initialisation."""

from __future__ import annotations

import sys
import types

from gee.ee_utils import init_ee, load_config


def test_load_config_has_expected_keys() -> None:
    """The default config loads and exposes the core project settings."""
    cfg = load_config()
    assert cfg["gee_project"] == "uib-snow-forecast"
    assert cfg["random_state"] == 42
    assert cfg["elevation_band_edges"] == [0, 3000, 4000, 5000, 6000, 9000]
    assert cfg["test_start"] == "2019-01"


def test_init_ee_calls_initialize_with_project(monkeypatch) -> None:
    """init_ee initialises Earth Engine with the configured project id.

    A stub ``ee`` module is injected so the test needs no network or credentials.
    """
    calls: dict[str, object] = {}

    stub_ee = types.ModuleType("ee")

    def fake_initialize(*, project: str) -> None:
        calls["project"] = project

    stub_ee.Initialize = fake_initialize  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ee", stub_ee)

    init_ee({"gee_project": "uib-snow-forecast"})

    assert calls["project"] == "uib-snow-forecast"
