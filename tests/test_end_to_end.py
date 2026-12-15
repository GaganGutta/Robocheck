"""Full `robocheck run` on a tiny synthetic LeRobot v3 dataset, then sampling for labels."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from robocheck.cli import main
from tests.fixtures import make_v3

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ws")
    n = 16
    tasks = ["stack"] * (n // 2) + ["wipe"] * (n // 2)
    make_v3(
        root / "data" / "raw" / "test" / "tiny",
        lengths=[60 + 3 * i for i in range(n)],
        fps=20,
        cams=("cam_high", "cam_left_wrist"),
        tasks=tasks,
    )
    (root / "data" / "raw" / "revisions.json").write_text(json.dumps({"test/tiny": "abc"}))
    cfg = yaml.safe_load((REPO / "checks.yaml").read_text())
    cfg["datasets"] = {"tiny": {"description": "tiny synthetic set", "repos": ["test/tiny"]}}
    cfg["cache"].update(width=64, thumb_width=32, workers=1)
    cfg["checks"]["camera_drift"]["embedder"] = "pixels"
    cfg["checks"]["camera_drift"]["min_group"] = 2
    cfg["checks"]["idle"]["min_group"] = 2
    cfg["faults"]["episodes_per_config"] = 3
    cfg["eval"]["bootstrap_resamples"] = 200
    cfg["labeling"].update(n_episodes=10, n_overlap=4)
    (root / "checks.yaml").write_text(yaml.safe_dump(cfg))
    return root


def test_run_writes_a_complete_report(workspace):
    cfg = str(workspace / "checks.yaml")
    main(["run", "--dataset", "tiny", "--config", cfg, "--workers", "2"])
    report = workspace / "reports" / "tiny"
    for name in (
        "results.json",
        "summary.md",
        "episodes.csv",
        "results_long.csv.gz",
        "injections.jsonl",
        "fitted_state.json",
        "figures/pr_curves.png",
    ):
        assert (report / name).exists(), name
    res = json.loads((report / "results.json").read_text())
    assert res["n_episodes"] == 16 and res["n_tune"] == 8
    assert set(res["synthetic"]) == {
        "blank",
        "frozen",
        "blur",
        "motion_mismatch",
        "timing",
        "camera_drift",
        "idle",
        "sensor",
    }
    rec = res["synthetic"]["idle"]["pooled"]["severe"]["recall"]
    assert 0.0 <= rec["low"] <= rec["value"] <= rec["high"] <= 1.0
    assert res["labeled"]["status"] == "no sample drawn yet"
    assert 3 <= len(res["strips"]) <= 5
    injections = [json.loads(x) for x in (report / "injections.jsonl").read_text().splitlines()]
    assert len(injections) == 14 * 3 * 3
    # the timing check sees the frame count of every video
    eps = pd.read_csv(report / "episodes.csv")
    assert len(eps) == 16 and "timing_score" in eps


def test_sample_leaves_label_files_empty(workspace):
    cfg = str(workspace / "checks.yaml")
    main(["sample", "--dataset", "tiny", "--config", cfg])
    label_dir = workspace / "labels" / "tiny"
    sample = pd.read_csv(label_dir / "sample.csv")
    assert len(sample) == 10 and sample["overlap"].sum() == 4
    assert (sample["pi"] > 0).all() and (sample["pi"] <= 1).all()
    assert set(sample["split"]) == {"tune", "heldout"}
    for name in ("labeler_a.csv", "labeler_b.csv"):
        labels = pd.read_csv(label_dir / name)
        assert labels.empty  # never invented


def test_labeling_app_renders(workspace):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = REPO / "src" / "robocheck" / "labeling" / "app.py"
    import sys

    argv = sys.argv
    sys.argv = ["app", "--config", str(workspace / "checks.yaml"), "--dataset", "tiny"]
    try:
        at = AppTest.from_file(str(app), default_timeout=60).run()
    finally:
        sys.argv = argv
    assert not at.exception, at.exception
    assert at.markdown[0].value.startswith("### ")


def test_bench_estimates_every_stage(workspace):
    cfg = str(workspace / "checks.yaml")
    main(
        [
            "bench",
            "--dataset",
            "tiny",
            "--config",
            cfg,
            "--workers-list",
            "2",
            "--decode-episodes",
            "4",
            "--episodes",
            "8",
        ]
    )
    out = json.loads((workspace / "reports" / "bench" / "tiny.json").read_text())
    assert out["decode"]["decode"][0]["camera_frames_per_s"] > 0
    est = out["pipeline"]["estimated_full_min"]
    assert set(est) == {
        "decode_and_stats",
        "robot_cache",
        "fit",
        "checks_and_injection",
        "evaluate",
        "report",
    }
    assert out["pipeline"]["sample_episodes"] == 8
    assert out["pipeline"]["estimated_total_min_excluding_download"] >= 0


def test_borderline_stratum_ignores_ties():
    import pandas as pd

    from robocheck.labeling.sample import assign_strata

    uids = [f"e{i}" for i in range(20)]
    rows = []
    for i, u in enumerate(uids):
        # check a: every episode has the same positive score; check b: one distinct score each
        rows.append({"uid": u, "check": "a", "score": 1.0, "flag": False})
        rows.append({"uid": u, "check": "b", "score": float(i), "flag": i == 19})
    res = pd.DataFrame(rows).assign(kind="real", applicable=True)
    strata = assign_strata(res, 0.9)
    assert strata["e19"] == "flagged"
    assert strata["e18"] == "borderline"
    assert (strata[uids[:17]] == "clean").all()


def test_run_on_a_single_arm_set_without_effort(tmp_path):
    """Shaped like SO-100: one static and one wrist camera, no effort channel."""
    n = 16
    make_v3(
        tmp_path / "data" / "raw" / "test" / "arm",
        lengths=[60 + 3 * i for i in range(n)],
        fps=30,
        cams=("top", "wrist"),
        tasks=["pick"] * (n // 2) + ["sort"] * (n // 2),
        effort=False,
    )
    (tmp_path / "data" / "raw" / "revisions.json").write_text(json.dumps({"test/arm": "abc"}))
    cfg = yaml.safe_load((REPO / "checks.yaml").read_text())
    cfg["datasets"] = {"arm": {"description": "single arm", "repos": ["test/arm"]}}
    cfg["cache"].update(width=64, thumb_width=32, workers=1)
    cfg["checks"]["camera_drift"]["embedder"] = "pixels"
    cfg["checks"]["camera_drift"]["min_group"] = 2
    cfg["checks"]["idle"]["min_group"] = 2
    cfg["faults"]["episodes_per_config"] = 3
    cfg["eval"]["bootstrap_resamples"] = 100
    (tmp_path / "checks.yaml").write_text(yaml.safe_dump(cfg))
    main(["run", "--dataset", "arm", "--config", str(tmp_path / "checks.yaml"), "--workers", "2"])
    res = json.loads((tmp_path / "reports" / "arm" / "results.json").read_text())
    assert res["n_episodes"] == n and "sensor" in res["synthetic"]
    swaps = [
        json.loads(line)
        for line in (tmp_path / "reports" / "arm" / "injections.jsonl").read_text().splitlines()
    ]
    # with one wrist and one static camera only the static_wrist swap can be made
    skipped = {r["strength"] for r in swaps if r["fault"] == "camera_swap" and "skipped" in r}
    assert skipped == {"mild", "medium"}
