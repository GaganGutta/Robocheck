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


def test_mild_black_can_miss_every_cached_frame():
    ep = make_episode(seed=3, cams=CAMS, length=500)
    counts = []
    for seed in range(20):
        _, rec = inject(ep, "black", "mild", FAULT_CFG["black"]["mild"], seed=seed)
        counts.append(rec["cached_frames_affected"])
    # 3 native frames against a stride of 5: sometimes visible in the cache, sometimes not
    assert 0 in counts and max(counts) >= 1


def test_truncation_shortens_everything():
    ep = make_episode(seed=4, cams=CAMS, length=500)
    bad, rec = inject(ep, "truncation", "medium", {"keep_fraction": 0.5}, seed=0)
    assert bad.length == 250 == rec["kept_frames"]
    for fr in bad.frames.values():
        assert fr.frame_idx.max() < 250
        assert len(fr.pts) == 250
