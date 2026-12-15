from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from robocheck.config import Config
from robocheck.report.readme import Renderer, prose_digits

REPO = Path(__file__).resolve().parents[1]


def test_prose_digit_guard():
    ok = "We split {{cfg:eval.tune_fraction|pct}} of episodes. Run `robocheck run --workers 8`."
    assert prose_digits(ok) == []
    assert prose_digits("Recall was 0.93 on mild faults.") == ["Recall was 0.93 on mild faults."]
    assert prose_digits("```\npip install -e .[dev]  # python 3.11\n```\nfine") == []
    assert prose_digits("see ![x](docs/figures/A/strip_1.png)") == []


def test_template_has_no_hardcoded_numbers():
    path = REPO / "docs" / "README.template.md"
    if not path.exists():
        pytest.skip("template not written yet")
    assert prose_digits(path.read_text(encoding="utf-8")) == []


def test_renderer_fills_values_and_tables(tmp_path):
    rep = tmp_path / "reports" / "x"
    (rep / "figures").mkdir(parents=True)
    (rep / "figures" / "f.png").write_bytes(b"png")
    res = {
        "dataset": "x",
        "n_episodes": 12,
        "hours_total": 0.25,
        "thresholds": {
            "blank": {"default": 0.0, "tuned": 0.01, "rule": "clean_fpr", "tune_flag_rate": 0.0}
        },
        "strips": [],
    }
    (rep / "results.json").write_text(json.dumps(res))
    cfg = Config({"eval": {"target_fpr": 0.02}}, tmp_path)
    r = Renderer(cfg, {"A": rep}, tmp_path / "docs")
    out = r.render(
        "{{A:n_episodes}} eps, {{A:hours_total|.2f}} h, budget "
        "{{cfg:eval.target_fpr|pct}}\n{{table:A:thresholds}}{{figure:A:f.png}}"
    )
    assert out.startswith("12 eps, 0.25 h, budget 2%")
    assert "| blank | 0 | 0.01 | clean_fpr | 0.000 |" in out
    assert (tmp_path / "docs" / "figures" / "A" / "f.png").exists()
    with pytest.raises(KeyError):
        r.render("{{Z:n_episodes}}")


def test_renderer_reads_the_cache_manifest(tmp_path):
    rep = tmp_path / "reports" / "x"
    rep.mkdir(parents=True)
    (rep / "results.json").write_text(json.dumps({"dataset": "x"}))
    cfg = Config({"paths": {"cache": "cache"}}, tmp_path)
    (cfg.cache_root / "x").mkdir(parents=True)
    (cfg.cache_root / "x" / "manifest.json").write_text(json.dumps({"decode_s": 522.0}))
    out = Renderer(cfg, {"A": rep}, tmp_path / "docs").render("{{cache:A:decode_s|min}}")
    assert out == "8.7 min"


def test_renderer_counts_verification_rows(tmp_path):
    rep = tmp_path / "reports" / "x"
    rep.mkdir(parents=True)
    (rep / "results.json").write_text(json.dumps({"dataset": "x"}))
    (tmp_path / "labels" / "x").mkdir(parents=True)
    pd.DataFrame(
        {"reward_flag": [0, 0, 1, 0], "confirmed": ["failure confirmed", "unclear", "x", "unclear"]}
    ).to_csv(tmp_path / "labels" / "x" / "verification.csv", index=False)
    r = Renderer(Config({}, tmp_path), {"A": rep}, tmp_path / "docs")
    assert (
        r.render("{{vcount:A:reward_flag=0}} {{vcount:A:reward_flag=0,confirmed=unclear}}") == "3 2"
    )


def test_renderer_reads_fitted_state(tmp_path):
    rep = tmp_path / "reports" / "x"
    rep.mkdir(parents=True)
    (rep / "results.json").write_text(json.dumps({"dataset": "x"}))
    state = {"timing": {"sync_tolerance_s": {"cam_low": 2.0}}}
    (rep / "fitted_state.json").write_text(json.dumps(state))
    r = Renderer(Config({}, tmp_path), {"A": rep}, tmp_path / "docs")
    assert r.render("{{fitted:A:timing.sync_tolerance_s.cam_low|.1f}}") == "2.0"


def test_renderer_subtracts_two_result_values(tmp_path):
    rep = tmp_path / "reports" / "x"
    rep.mkdir(parents=True)
    (rep / "results.json").write_text(json.dumps({"timings": {"total_s": 300, "cache_s": 120}}))
    r = Renderer(Config({}, tmp_path), {"A": rep}, tmp_path / "docs")
    assert r.render("{{A:timings.total_s - timings.cache_s|min}}") == "3.0 min"


def test_renderer_lists_top_real_episodes(tmp_path):
    rep = tmp_path / "reports" / "x"
    rep.mkdir(parents=True)
    (rep / "results.json").write_text(json.dumps({"dataset": "x"}))
    rows = [
        {
            "uid": f"e{i}",
            "kind": k,
            "check": "idle",
            "score": s,
            "split": "tune",
            "duration_s": 1.0,
            "threshold": 0.5,
            "flag": s > 0.5,
            "details": json.dumps({"a": i}),
        }
        for i, (k, s) in enumerate([("real", 0.2), ("real", 0.9), ("injected", 5.0)])
    ]
    pd.DataFrame(rows).to_csv(rep / "results_long.csv.gz", index=False)
    out = Renderer(Config({}, tmp_path), {"A": rep}, tmp_path / "docs").render("{{top:A:idle:1}}")
    assert "`e1`" in out and "`e2`" not in out and "| yes |" in out


def test_renderer_tables_recall_by_slice(tmp_path):
    rep = tmp_path / "reports" / "x"
    rep.mkdir(parents=True)
    (rep / "results.json").write_text(json.dumps({"dataset": "x"}))
    rows = [
        {
            "check": "blur",
            "strength": st,
            "metric": "recall",
            "slice_kind": "fault_camera",
            "slice": cam,
            "n": 10,
            "value": v,
            "low": v,
            "high": v,
            "overall": 0.5,
        }
        for st in ("mild", "medium", "severe")
        for cam, v in (("top", 1.0), ("wrist", 0.0))
    ]
    pd.DataFrame(rows).to_csv(rep / "slices.csv", index=False)
    r = Renderer(Config({}, tmp_path), {"A": rep}, tmp_path / "docs")
    out = r.render("{{slices:A:blur:fault_camera}}")
    assert "| wrist | 0.00 [0.00, 0.00], n=10 |" in out


def test_community_match_counts_rank_and_flags():
    from robocheck.report.readme import community_match

    rows = []
    for i, score in enumerate([0.9, 0.8, 0.1, 0.05]):
        uid = f"e{i}"
        rows.append(
            {
                "uid": uid,
                "kind": "real",
                "check": "idle",
                "score": score,
                "flag": False,
                "threshold": 1.0,
                "split": "tune" if i % 2 else "heldout",
            }
        )
    rows.append(
        {
            "uid": "e1",
            "kind": "real",
            "check": "camera_drift",
            "score": 9.0,
            "flag": True,
            "threshold": 5.0,
            "split": "tune",
        }
    )
    reports = pd.DataFrame(
        {"uid": ["e0", "e1"], "reported_issue": ["x", "y"], "source_url": ["u", "u"]}
    )
    table, s = community_match(pd.DataFrame(rows), reports, "idle")
    assert s["n_top"] == 2 and s["n_flagged_check"] == 0 and s["n_flagged_any"] == 1
    assert s["max_other_score"] == 0.1 and s["n_tune"] == 1 and s["n_heldout"] == 1
    assert list(table["flagged_by"]) == ["", "camera_drift"]
