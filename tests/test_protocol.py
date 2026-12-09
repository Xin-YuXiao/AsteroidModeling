# PCGS: photometrically constrained Gaussian splatting. Copyright (c) 2026 Xin-Yu Xiao and Fei He.
# SPDX-License-Identifier: MIT
"""CPU checks of the evaluation protocol, the paper configurations and the fixed splits.

The geometry tests use analytic spheres in km, the unit of the body-fixed meshes, so the expected
distances in metres are known in closed form. No GPU and no mission data are needed.
"""
import importlib.util
import math
import os
import re
import shlex
import sys
from argparse import ArgumentParser

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CAMPAIGNS = ("itokawa", "ryugu_7deg", "ryugu_19deg", "ryugu_40deg", "bennu")


def _eval_mesh():
    pytest.importorskip("open3d")
    pytest.importorskip("trimesh")
    spec = importlib.util.spec_from_file_location("eval_mesh", os.path.join(ROOT, "evaluation", "eval_mesh.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sphere(radius_km, subdivisions=5):
    import trimesh
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius_km)


def _rotation(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def test_stats_m_converts_km_to_m():
    em = _eval_mesh()
    s = em.stats_m(np.array([0.001, 0.001, 0.002, 0.002]))
    assert s["mean"] == pytest.approx(1.5)
    assert s["rmse"] == pytest.approx(math.sqrt(2.5))
    assert s["max"] == pytest.approx(2.0)


def test_umeyama_recovers_a_similarity_transform():
    em = _eval_mesh()
    rng = np.random.default_rng(0)
    src = rng.normal(size=(500, 3))
    R, s, t = _rotation([1, 2, 3], 17.0), 1.03, np.array([0.2, -0.1, 0.05])
    dst = s * src @ R.T + t
    T = em.umeyama(src, dst, with_scale=True)
    assert np.allclose(T[:3, :3], s * R, atol=1e-9)
    assert np.allclose(T[:3, 3], t, atol=1e-9)
    T_rigid = em.umeyama(src, src @ R.T + t, with_scale=False)
    assert np.allclose(T_rigid[:3, :3], R, atol=1e-9)


def test_similarity_icp_undoes_a_small_misregistration():
    em = _eval_mesh()
    import trimesh
    ref = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    ref.apply_scale([0.30, 0.25, 0.20])               # km, a tri-axial body
    rec = ref.copy()
    T = np.eye(4)
    T[:3, :3] = 1.005 * _rotation([0, 0, 1], 1.0)
    T[:3, 3] = [0.004, -0.003, 0.002]                 # 4, -3, 2 m
    rec.apply_transform(T)
    scene = em.raycast_scene(ref)
    before, _ = em.closest(scene, np.asarray(rec.vertices))
    moved, info = em.register(rec, ref, "similarity", n=20_000)
    after, _ = em.closest(scene, np.asarray(moved.vertices))
    assert info["scale"] == pytest.approx(1 / 1.005, rel=2e-3)
    assert after.mean() * 1000 < 0.5                  # m, from several metres before registration
    assert after.mean() < 0.1 * before.mean()


def test_geometry_metrics_of_concentric_spheres():
    em = _eval_mesh()
    ref, rec = _sphere(0.200), _sphere(0.201)         # 1 m radial offset
    out = em.eval_geometry(rec, ref, n_samples=20_000)
    assert out["A_vertex"]["mean"] == pytest.approx(1.0, abs=0.05)
    assert out["B_chamfer_m"] == pytest.approx(1.0, abs=0.05)
    assert out["B_fscore"]["F@2m"]["f"] == pytest.approx(1.0)
    assert out["B_fscore"]["F@0.5m"]["f"] == pytest.approx(0.0)
    assert out["B_normal_angle_deg"]["mean"] < 1.0
    assert out["B_topology"]["watertight"] and out["B_topology"]["components"] == 1
    v = out["A_integral"]["volume_err_rel"]
    assert v == pytest.approx((0.201 / 0.200) ** 3 - 1, rel=0.02)


def test_geometry_metrics_vanish_for_identical_meshes():
    em = _eval_mesh()
    m = _sphere(0.2)
    out = em.eval_geometry(m, m.copy(), n_samples=20_000)
    assert out["B_chamfer_m"] < 1e-3
    assert out["B_fscore"]["F@0.25m"]["f"] == pytest.approx(1.0)


def _read(path):
    """Frame names without extension: frames.txt lists the archive files (.fit/.fits), the splits the
    converted images (.png)."""
    with open(path) as f:
        return [os.path.splitext(l.strip())[0] for l in f if l.strip() and not l.startswith("#")]


@pytest.mark.parametrize("campaign", CAMPAIGNS)
def test_paper_splits_are_held_out_subsets_of_the_frame_list(campaign):
    d = os.path.join(ROOT, "data", "lists", campaign)
    frames = _read(os.path.join(d, "frames.txt"))
    assert len(frames) == len(set(frames))
    splits = sorted(f for f in os.listdir(d) if re.fullmatch(r"test_split\d+\.txt", f))
    assert splits
    for name in splits:
        test = _read(os.path.join(d, name))
        assert len(test) == len(set(test))
        assert set(test) <= set(frames), name
        assert len(test) * 6 == len(frames), name    # 50/10 or 40/8 train/test


def _config_flags(campaign):
    text = open(os.path.join(ROOT, "configs", f"{campaign}.sh")).read()
    m = re.search(r'^FLAGS="([^"]*)"', text, re.M)
    assert m, campaign
    return m.group(1)


def test_paper_flags_are_identical_across_campaigns():
    flags = {c: _config_flags(c) for c in CAMPAIGNS}
    assert len(set(flags.values())) == 1, flags


def test_paper_flags_parse_with_the_training_arguments():
    from arguments import ModelParams, OptimizationParams, PipelineParams
    parser = ArgumentParser()
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    args = parser.parse_args(shlex.split(_config_flags("itokawa")))
    o = op.extract(args)
    assert lp.extract(args).sh_degree == 0
    assert o.sun_shading and o.cast_shadows and o.sil_night and o.limb_halfmax
    assert o.lambda_mv == pytest.approx(0.15) and o.tv_max_phase == pytest.approx(15)
    assert pp.extract(args) is not None


def test_readme_flag_table_matches_the_paper_configuration():
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    documented = set(re.findall(r"`(--[a-z_]+)`", readme))
    used = set(re.findall(r"--[a-z_]+", _config_flags("itokawa")))
    assert used <= documented, sorted(used - documented)
