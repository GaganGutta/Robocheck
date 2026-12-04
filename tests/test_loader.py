from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robocheck.data.cache import CacheParams, make_jobs, run_jobs, write_robot_cache
from robocheck.data.episode import iter_episodes
from robocheck.data.lerobot import load_meta
from tests.fixtures import frame_level, make_v2, make_v3

PARAMS = CacheParams(target_fps=5, width=64, thumbs_per_episode=4, thumb_width=32)


def build(root: Path, meta, params: CacheParams = PARAMS):
    cache = root / "cache"
    write_robot_cache([meta], "test", cache)
    run_jobs(make_jobs([meta], "test", cache, params), params, workers=1)
    return sorted(iter_episodes(cache, "test"), key=lambda e: e.episode_index)


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    root = tmp_path_factory.mktemp("v3")
    return make_v3(root / "ds", lengths=[23, 31, 17], fps=20)


def test_v3_meta(v3):
    meta = load_meta(v3, "test/ds")
    assert meta.version == "v3.0"
    assert meta.cameras == ("cam_a", "cam_b")
    assert [e.length for e in meta.episodes] == [23, 31, 17]
    seg = meta.episodes[1].videos["cam_a"]
    assert seg.from_ts == pytest.approx(23 / 20)
    assert seg.to_ts == pytest.approx(54 / 20)
    assert meta.action_names == ("j0", "j1", "gripper")
    assert meta.has_effort
    assert meta.episodes[0].task == "fold the towel"


def test_v3_cache_maps_frames_to_episodes(v3, tmp_path):
    meta = load_meta(v3, "test/ds")
    eps = build(tmp_path, meta)
    assert [e.length for e in eps] == [23, 31, 17]
    starts = [0, 23, 54]
    for ep, start in zip(eps, starts, strict=True):
        cam = ep.frames["cam_a"]
        stride = PARAMS.stride(20)
        assert list(cam.frame_idx) == list(range(0, ep.length, stride))
        # every video frame of the episode is accounted for, starting at t=0
        assert len(cam.pts) == ep.length
        assert cam.pts[0] == pytest.approx(0.0, abs=1e-6)
        # cached content matches the frame that was encoded at that index
        for img, idx in zip(cam.gray, cam.frame_idx, strict=True):
            assert abs(float(np.median(img)) - frame_level(start + idx)) < 6
        assert ep.effort is not None and ep.effort.shape == (ep.length, 3)
        assert cam.thumbs.shape[0] == 4 and cam.thumbs.shape[-1] == 3
        assert cam.thumb_idx[0] == 0 and cam.thumb_idx[-1] == ep.length - 1


def test_v3_keyframes_only(v3, tmp_path):
    meta = load_meta(v3, "test/ds")
    eps = build(tmp_path, meta, replace(PARAMS, keyframes_only=True))
    for ep in eps:
        idx = ep.frames["cam_b"].frame_idx
        stride = PARAMS.stride(20)
        assert len(np.unique(idx // stride)) == len(idx)  # at most one frame per stride bucket
        assert len(idx) >= ep.length // stride - 1
        assert len(ep.frames["cam_b"].pts) == ep.length  # PTS still covers every frame


def test_v2_layout(tmp_path):
    root = make_v2(tmp_path / "ds2", lengths=[12, 9], fps=15)
    meta = load_meta(root, "test/ds2")
    assert meta.version == "v2.0"
    assert not meta.has_effort
    eps = build(tmp_path, meta)
    assert [e.length for e in eps] == [12, 9]
    assert eps[1].effort is None
    cam = eps[1].frames["cam_a"]
    assert abs(float(np.median(cam.gray[0])) - frame_level(100)) < 6
    assert eps[0].task == "pick the cup"
