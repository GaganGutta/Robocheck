from __future__ import annotations

import numpy as np
import pytest

from robocheck.checks.drift import CameraDriftCheck
from robocheck.checks.image import BlankCheck, BlurCheck, FrozenCheck
from robocheck.checks.motion import IdleCheck, MotionMismatchCheck
from robocheck.checks.sensor import SensorCheck
from robocheck.checks.signals import longest_run, runs
from robocheck.checks.timing import TimingCheck, best_lag, missing_frames
from robocheck.faults.inject import black_stats, blur_stats, freeze_stats, inject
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
    black_stats(bad.frames["cam_high"], 100, 102, 4, np.random.default_rng(0), (1.5, 3.0, 6.0))
    r = check.run(bad)
    assert r.flag  # a two-frame burst is seen: every frame is checked
    assert r.frame_flags["cam_high"][100:102].all()
    assert r.score == pytest.approx(2 / bad.length)


def test_frozen(tune):
    check = fit(FrozenCheck({"threshold": 0.3, "diff_max": 0.002}), tune)
    clean = make_episode(seed=21)
    assert check.run(clean).score < 0.3
    bad = clean.copy()
    freeze_stats(bad.frames["cam_left_wrist"], 150, 225)  # 75 frames = 1.5 s while moving
    r = check.run(bad)
    # the arm slows near its turning points, so the flagged stretch is a little shorter
    assert r.flag and 1.0 <= r.score <= 1.5
    short = clean.copy()
    freeze_stats(short.frames["cam_left_wrist"], 150, 153)  # three frames
    assert check.run(short).details["longest_s_cam_left_wrist"] == pytest.approx(0.06)
    # the same freeze while the robot rests is not flagged
    rest = clean.copy()
    freeze_stats(rest.frames["cam_high"], 2, 35)
    assert check.run(rest).score < 0.3


def test_blur_uses_per_camera_baseline(tune):
    check = fit(BlurCheck({"threshold": 0.1, "z_max": 3.0, "min_baseline_frames": 50}), tune)
    assert set(check.baseline) == {"cam_high", "cam_left_wrist"}
    clean = make_episode(seed=22)
    assert check.run(clean).score < 0.05
    bad = clean.copy()
    blur_stats(bad.frames["cam_high"], 0, 200, 3.0)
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
    desync, rec = inject(clean, "camera_desync", "severe", {"offset_s": 0.8}, seed=0)
    r = check.run(desync)
    assert r.details[f"lag_s_{rec['camera']}"] >= 0.6 and r.flag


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
    assert r.details["nonfinite"] == 5 and r.flag and np.isinf(r.score)

    spike = clean.copy()
    spike.states[200, 0] += 3.0
    r = check.run(spike)
    assert r.details["spike"] >= 1 and r.score >= 1.0  # one spike is not outweighed by seconds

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


def test_prepare_unwraps_angle_channels():
    from robocheck.pipeline import prepare

    ep = make_episode(seed=31)
    angle = np.linspace(0, 4 * np.pi, ep.length)
    ep.states[:, 1] = np.angle(np.exp(1j * angle))  # wraps at +/- pi
    out = prepare(ep, {"unwrap_state": ["shoulder"]})
    assert np.allclose(out.states[:, 1], angle, atol=1e-5)
    assert np.abs(np.diff(out.states[:, 1])).max() < 0.1


def test_prepare_names_generic_channels():
    from robocheck.pipeline import prepare

    ep = make_episode(seed=32)
    named = ep.state_names
    ep.state_names = tuple(f"motor_{i}" for i in range(len(named)))
    ep.action_names = ep.state_names
    out = prepare(ep, {"channel_names": list(named)})
    assert out.state_names == named and out.action_names == named
    # names that are already meaningful are left alone
    out = prepare(make_episode(seed=32), {"channel_names": [f"x{i}" for i in range(len(named))]})
    assert out.state_names == named


def test_split_pools_tasks_with_few_episodes():
    import pandas as pd

    from robocheck.pipeline import split_episodes

    # 200 episodes with one task each (like DROID) and one task with 40 episodes
    tasks = [f"t{i}" for i in range(200)] + ["big"] * 40
    table = pd.DataFrame({"task": tasks}, index=[f"ep{i}" for i in range(len(tasks))])
    split = split_episodes(table, seed=0, tune_fraction=0.5, min_task_stratum=4)
    assert split.equals(split_episodes(table, seed=0, tune_fraction=0.5, min_task_stratum=4))
    assert (split[table["task"] == "big"] == "tune").sum() == 20
    assert 85 <= (split[table["task"] != "big"] == "tune").sum() <= 115
