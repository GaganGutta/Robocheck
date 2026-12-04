from __future__ import annotations

import cv2
import numpy as np
import pytest

from robocheck.checks.drift import CameraDriftCheck
from robocheck.checks.image import BlankCheck, BlurCheck, FrozenCheck
from robocheck.checks.motion import IdleCheck, MotionMismatchCheck
from robocheck.checks.sensor import SensorCheck
from robocheck.checks.signals import longest_run, runs
from robocheck.checks.timing import TimingCheck, best_lag, missing_frames
from tests.synth import fit, make_episode, pixel_embedder


@pytest.fixture(scope="module")
def tune():
    return [make_episode(seed=s) for s in range(8)]


def test_runs_helpers():
    m = np.array([0, 1, 1, 0, 1, 0, 1, 1, 1], bool)
    assert runs(m) == [(1, 3), (4, 5), (6, 9)]
    assert longest_run(m) == 3
    assert longest_run(np.zeros(4, bool)) == 0


def test_blank(tune):
    check = fit(BlankCheck({"threshold": 0.0}), tune)
    clean = make_episode(seed=20)
    assert check.run(clean).score == 0.0
    bad = clean.copy()
    bad.frames["cam_high"].gray[10:13] = 3
    r = check.run(bad)
    assert r.flag
    assert r.frame_flags["cam_high"][10:13].all()
    assert r.score == pytest.approx(3 / len(bad.frames["cam_high"].gray))


def test_frozen(tune):
    check = fit(FrozenCheck({"threshold": 0.3, "diff_max": 0.002}), tune)
    clean = make_episode(seed=21)
    assert check.run(clean).score < 0.3
    bad = clean.copy()
    g = bad.frames["cam_left_wrist"].gray
    g[30:45] = g[29]  # 15 cached frames = 1.5 s while the arm moves
    r = check.run(bad)
    assert r.flag and r.score == pytest.approx(1.5, abs=0.11)
    # the same freeze while the robot rests is not flagged
    rest = clean.copy()
    rest.frames["cam_high"].gray[0:7] = rest.frames["cam_high"].gray[0]
    assert check.run(rest).score < 0.3


def test_blur_uses_per_camera_baseline(tune):
    check = fit(BlurCheck({"threshold": 0.1, "z_max": 3.0, "min_baseline_frames": 50}), tune)
    assert set(check.baseline) == {"cam_high", "cam_left_wrist"}
    clean = make_episode(seed=22)
    assert check.run(clean).score < 0.05
    bad = clean.copy()
    g = bad.frames["cam_high"].gray
    for i in range(40):
        g[i] = cv2.GaussianBlur(g[i], (0, 0), 2.0)
    r = check.run(bad)
    assert r.flag and r.details["frac_cam_high"] >= 0.45
    assert r.details["frac_cam_left_wrist"] < 0.05


def test_motion_mismatch(tune):
    check = fit(MotionMismatchCheck({"threshold": 0.1}), tune)
    clean = make_episode(seed=23)
    assert check.run(clean).score < 0.1
    zeroed = clean.copy()
    zeroed.actions[:] = 0.0
    r = check.run(zeroed)
    assert r.flag and r.details["frac_action_still_image_moving"] > 0.3
    shuffled = clean.copy()
    shuffled.actions = shuffled.actions[np.random.default_rng(0).permutation(len(shuffled.actions))]
    assert check.run(shuffled).score > check.run(clean).score + 0.05


def test_timing_helpers():
    t = np.arange(20) / 10.0
    assert missing_frames(t, 10.0, 1.5)[0] == 0
    t_gap = np.delete(t, [5, 6, 7])
    n, mask = missing_frames(t_gap, 10.0, 1.5)
    assert n == 3 and mask[5]
    x = np.sin(np.linspace(0, 6, 80)) ** 2
    assert best_lag(x, np.roll(x, 4), 8)[0] == 4


def test_timing(tune):
    check = fit(TimingCheck({"threshold": 0.05, "sync_tolerance_s": 0.25}), tune)
    clean = make_episode(seed=24)
    assert check.run(clean).score < 0.05
    gap = clean.copy()
    keep = np.r_[0:100, 110 : gap.length]
    gap.timestamps, gap.actions, gap.states = (
        gap.timestamps[keep],
        gap.actions[keep],
        gap.states[keep],
    )
    r = check.run(gap)
    assert r.details["data_missing"] == 10 and r.flag
    desync = clean.copy()
    g = desync.frames["cam_high"].gray
    g[:] = np.concatenate([np.repeat(g[:1], 8, axis=0), g[:-8]])  # camera lags 0.8 s
    r = check.run(desync)
    assert r.details["lag_s_cam_high"] >= 0.6 and r.flag


def test_camera_drift(tune):
    check = fit(CameraDriftCheck({"threshold": 4.0}, embedder=pixel_embedder), tune)
    clean = make_episode(seed=25)
    assert check.run(clean).score < 4.0
    moved = clean.copy()
    th = moved.frames["cam_high"].thumbs
    th[:] = np.roll(th, (10, 14), axis=(1, 2))
    r = check.run(moved)
    assert r.flag and r.details["z_cam_high"] > r.details["z_cam_left_wrist"]


def test_idle(tune):
    check = fit(IdleCheck({"threshold": 0.5}), tune)
    clean = make_episode(seed=26)
    assert check.run(clean).score < 0.5
    short = clean.copy()
    n = int(0.25 * short.length)
    short.timestamps, short.actions, short.states = (
        short.timestamps[:n],
        short.actions[:n],
        short.states[:n],
    )
    short.effort = short.effort[:n]
    r = check.run(short)
    assert r.flag and r.details["ratio_duration"] == pytest.approx(0.25, abs=0.01)
    still = clean.copy()
    still.states[:] = still.states[0]
    assert check.run(still).details["worst"] == "motion"


def test_sensor(tune):
    check = fit(SensorCheck({"threshold": 0.0, "flat_min_s": 0.3}), tune)
    clean = make_episode(seed=27)
    assert check.run(clean).score == 0.0

    nan = clean.copy()
    nan.effort[50:55, 1] = np.nan
    r = check.run(nan)
    assert r.details["nonfinite"] == 5 and r.flag

    spike = clean.copy()
    spike.states[200, 0] += 3.0
    assert check.run(spike).details["spike"] >= 1

    flat = clean.copy()
    flat.effort[100:160, 0] = flat.effort[100, 0]
    assert check.run(flat).details["flatline"] >= 60

    stuck = clean.copy()
    stuck.states[150:200, 0] = stuck.states[150, 0]  # joint stops while its command moves
    assert check.run(stuck).details["flatline"] >= 50

    clip = clean.copy()
    level = np.percentile(clip.states[:, 0], 80)
    clip.states[:, 0] = np.minimum(clip.states[:, 0], level)
    assert check.run(clip).details["clip"] >= 5
