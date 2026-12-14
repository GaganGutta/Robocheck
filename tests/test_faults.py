from __future__ import annotations

import numpy as np
import pytest

from robocheck.checks import REGISTRY
from robocheck.checks.drift import CameraDriftCheck
from robocheck.config import Config
from robocheck.faults.inject import FAULTS, STRENGTHS, inject
from tests.synth import fit, make_episode, pixel_embedder

CFG = Config.load("checks.yaml")
FAULT_CFG = CFG.section("faults")
CAMS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")


@pytest.fixture(scope="module")
def tune():
    return [make_episode(seed=s, cams=CAMS, length=500) for s in range(10)]


@pytest.fixture(scope="module")
def checks(tune):
    out = {}
    for name, cls in REGISTRY.items():
        settings = CFG.check(name)
        c = cls(settings, pixel_embedder) if cls is CameraDriftCheck else cls(settings)
        out[name] = fit(c, tune)
    return out


def test_every_fault_has_three_strengths_in_config():
    for name in FAULTS:
        assert set(FAULT_CFG[name]) == set(STRENGTHS), name


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_injection_is_logged_and_reproducible(fault):
    ep = make_episode(seed=40, cams=CAMS, length=500)
    params = FAULT_CFG[fault]["medium"]
    a, rec_a = inject(ep, fault, "medium", params, seed=7)
    b, rec_b = inject(ep, fault, "medium", params, seed=7)
    assert a is not None and b is not None
    assert rec_a == rec_b
    assert rec_a["base_uid"] == ep.uid and rec_a["uid"] == a.uid
    assert rec_a["target"] == FAULTS[fault].target
    # the original episode is untouched
    assert np.array_equal(ep.actions, make_episode(seed=40, cams=CAMS, length=500).actions)
    _, rec_c = inject(ep, fault, "medium", params, seed=8)
    if "start" in rec_a:
        assert (rec_a["start"], rec_a.get("camera")) != (rec_c["start"], rec_c.get("camera"))


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_severe_faults_are_caught_by_their_target_check(fault, checks):
    hits = 0
    for seed in range(50, 56):
        ep = make_episode(seed=seed, cams=CAMS, length=500)
        bad, rec = inject(ep, fault, "severe", FAULT_CFG[fault]["severe"], seed=1)
        assert bad is not None, rec
        check = checks[FAULTS[fault].target]
        clean_score = check.run(ep).score
        hits += check.run(bad).score > clean_score
    assert hits >= 5, f"{fault}: severe fault raised the target score in only {hits}/6 episodes"


def test_mild_black_hits_every_frame_of_the_burst():
    ep = make_episode(seed=3, cams=CAMS, length=500)
    for seed in range(10):
        bad, rec = inject(ep, "black", "mild", FAULT_CFG["black"]["mild"], seed=seed)
        fr = bad.frames[rec["camera"]]
        span = slice(rec["start"], rec["end"])
        assert rec["frames_affected"] == rec["end"] - rec["start"] == 3
        assert (fr.stat_mean[span] < 0.02).all() and (fr.stat_std[span] < 0.02).all()


def test_blur_uses_the_precomputed_sharpness():
    ep = make_episode(seed=5, cams=CAMS, length=500)
    bad, rec = inject(ep, "blur", "medium", FAULT_CFG["blur"]["medium"], seed=0)
    fr, orig = bad.frames[rec["camera"]], ep.frames[rec["camera"]]
    span = slice(rec["start"], rec["end"])
    k = list(orig.blur_sigmas).index(FAULT_CFG["blur"]["medium"]["sigma_native_px"])
    assert np.array_equal(fr.stat_lap[span], orig.stat_lap_blur[span, k])
    assert np.array_equal(fr.stat_lap[: rec["start"]], orig.stat_lap[: rec["start"]])


def test_freeze_zeroes_the_frame_difference():
    ep = make_episode(seed=6, cams=CAMS, length=500)
    bad, rec = inject(ep, "frozen", "medium", FAULT_CFG["frozen"]["medium"], seed=0)
    fr = bad.frames[rec["camera"]]
    assert (fr.stat_diff[rec["start"] : rec["end"]] == 0).all()
    assert fr.stat_mean[rec["start"]] == fr.stat_mean[rec["start"] - 1]


def test_truncation_shortens_everything():
    ep = make_episode(seed=4, cams=CAMS, length=500)
    bad, rec = inject(ep, "truncation", "medium", {"keep_fraction": 0.5}, seed=0)
    assert bad.length == 250 == rec["kept_frames"]
    for fr in bad.frames.values():
        assert fr.frame_idx.max() < 250
        assert len(fr.pts) == 250
        assert len(fr.stat_idx) == 250


def test_desync_shifts_one_camera_without_holding_frames():
    ep = make_episode(seed=41)
    bad, rec = inject(ep, "camera_desync", "severe", {"offset_s": 1.0}, seed=3)
    k, cam = rec["offset_frames"], rec["camera"]
    assert k == 50 and bad.length == ep.length - k
    assert np.allclose(bad.states, ep.states[k:])
    assert bad.timestamps[0] == ep.timestamps[0]
    for name, fr in bad.frames.items():
        src = 0 if name == cam else k  # the late camera shows what it saw k frames earlier
        orig = ep.frames[name]
        assert len(fr.stat_idx) == len(fr.pts) == bad.length
        assert np.allclose(fr.stat_mean, orig.stat_mean[src : src + bad.length])
        assert np.allclose(fr.stat_diff[1:], orig.stat_diff[src + 1 : src + bad.length])
        assert fr.frame_idx.max() < bad.length and fr.thumb_idx.max() < bad.length
