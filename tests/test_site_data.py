"""Landing-page numbers (site/data.json) come from the results JSONs, never by hand."""

from __future__ import annotations

import json
from typing import Any

from synth import load_script

sd = load_script("make_site_data")


def _walk(x: Any) -> list[Any]:
    if isinstance(x, dict):
        return [v for val in x.values() for v in _walk(val)]
    if isinstance(x, list):
        return [v for val in x for v in _walk(val)]
    return [x]


def test_committed_data_json_is_current() -> None:
    """site/data.json equals a fresh build from reports/results (run the script if not)."""
    assert sd.OUT.read_text() == sd.render(sd.build())
    assert sd.main(["--check"]) == 0


def test_every_source_exists_and_every_value_is_set() -> None:
    data = json.loads(sd.OUT.read_text())
    assert None not in _walk(data)
    sources = (
        [s for block in data["numbers"].values() for s in block["sources"]]
        + [step["source"] for step in data["steps"]]
        + [c["source"] for c in data["charts"].values()]
    )
    for s in sources:
        assert (sd.RESULTS / f"{s['file']}.json").exists(), s


def test_values_match_their_source_paths() -> None:
    """Spot-check: each headline number is the value at its declared JSON path."""
    n = json.loads(sd.OUT.read_text())["numbers"]
    rg = n["residual_gain"]
    without, with_ = (sd.get(sd.load(s["file"]), s["path"]) for s in rg["sources"])
    assert rg["without"] == round(without, 2) and rg["with"] == round(with_, 2)
    assert rg["reduction_pct"] == round(100 * (without - with_) / without, 1)
    covs = [100 * sd.get(sd.load(s["file"]), s["path"]) for s in n["coverage"]["sources"]]
    assert n["coverage"]["min_pct"] == round(min(covs), 1)
    assert n["coverage"]["max_pct"] == round(max(covs), 1)
    for p, s in zip(n["failures"]["policies"], n["failures"]["sources"], strict=True):
        assert p["failures"] == round(sd.get(sd.load(s["file"]), s["path"]), 2)


def test_chart_series_match_the_results() -> None:
    """The re-plotted interlude charts use the results' own values."""
    c = json.loads(sd.OUT.read_text())["charts"]
    pooled = sd.load(sd.POOLED_CQR)["summary"]
    for row, key in zip(c["coverage"]["rows"], sd.COVERAGE_METHODS, strict=True):
        assert row["pct"] == round(100 * pooled[key]["0.10"]["coverage"]["mean"], 1)
    pol = sd.load(sd.POLICY)["results"]["test"]["policies"]
    for p in c["policy"]["points"]:
        assert p["failures"] == round(pol[p["key"]]["n_failures"]["mean"], 2)
        assert p["waste"] == round(pol[p["key"]]["mean_waste"]["mean"], 1)
    eda = sd.load(sd.EDA)["residual_drift"]
    for sensor in c["drift"]["sensors"]:
        for e in sensor["engines"]:
            assert e["last5"] == round(eda[sensor["code"]][str(e["unit"])]["last5_mean"], 3)
    # The chart's T50 range and the DETECT step figure are the same number, formatted once.
    t50 = next(s for s in c["drift"]["sensors"] if s["code"] == "T50")
    assert t50["range"] == json.loads(sd.OUT.read_text())["steps"][0]["figure"]


def test_display_drops_zero_fraction() -> None:
    assert sd.num(2.0, 2) == "2"
    assert sd.num(0.0, 2) == "0"
    assert sd.num(0.333, 2) == "0.33"
    assert sd.num(20.5, 1) == "20.5"


def test_check_flags_a_stale_file(tmp_path: Any, monkeypatch: Any) -> None:
    stale = tmp_path / "data.json"
    stale.write_text("{}\n")
    monkeypatch.setattr(sd, "OUT", stale)
    assert sd.main(["--check"]) == 1
