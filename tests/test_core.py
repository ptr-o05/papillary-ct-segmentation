# Phantom tests for the Slicer-independent core of papillary_segmentation.py.
# Run with:  python -m pytest tests/

import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import papillary_segmentation as ps  

VOX = 0.75
N = 112


def _cylinder(grid, p0, p1, r_mm):
    zz, yy, xx = grid
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = np.linalg.norm(d)
    d /= length
    P = np.stack([zz - p0[0], yy - p0[1], xx - p0[2]], -1)
    t = P @ d
    perp = np.linalg.norm(P - t[..., None] * d, axis=-1)
    return (t >= 0) & (t <= length) & (perp * VOX <= r_mm)


def make_phantom(seed=0):
    # Ellipsoidal LV cavity with two papillary muscles, trabeculae and an RV
    rng = np.random.default_rng(seed)
    grid = np.mgrid[:N, :N, :N].astype(float)
    zz, yy, xx = grid
    c = N // 2
    lv = (((zz - c) * VOX / 32) ** 2 + ((yy - c) * VOX / 22) ** 2 + ((xx - c) * VOX / 22) ** 2) <= 1.0

    def wall_point(theta_deg, z=c, frac=1.0):
        th = np.radians(theta_deg)
        return np.array([z, c + frac * 22 / VOX * np.sin(th), c + frac * 22 / VOX * np.cos(th)])

    pm1 = _cylinder(grid, wall_point(200, frac=1.02), wall_point(200, frac=0.45), 4.5) & lv
    pm2 = _cylinder(grid, wall_point(320, frac=1.02), wall_point(320, frac=0.45), 4.0) & lv
    trab = np.zeros_like(lv)
    for _ in range(20):
        th, z0 = rng.uniform(0, 360), rng.uniform(c - 20, c + 20)
        a = wall_point(th, z=z0)
        b = wall_point(th + rng.uniform(-25, 25), z=z0 + rng.uniform(-12, 12), frac=0.8)
        trab |= _cylinder(grid, a, b, 1.0)
    trab &= lv
    img = np.full((N, N, N), 60.0)
    img[lv] = 380.0
    img[pm1 | pm2 | trab] = 90.0
    img += rng.normal(0, 8, img.shape)
    rv_center = np.array([c, c, c + 36 / VOX])
    rv = np.linalg.norm(np.stack([zz - rv_center[0], yy - rv_center[1], xx - rv_center[2]], -1), axis=-1) * VOX <= 14
    return img, lv, rv, pm1, pm2, trab


def _dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def test_split_recovers_both_muscles_and_labels_them():
    img, lv, rv, pm1, pm2, trab = make_phantom()
    lv_center = np.array(ndimage.center_of_mass(lv))
    septal = np.array(ndimage.center_of_mass(rv)) - lv_center

    tissue = ps.threshold_lv_tissue(img, lv)
    res = ps.split_papillary_muscles(tissue, lv, VOX, septal)

    assert res["split_method"] == "multiscale_opening"
    assert res["labelling_method"] == "septal_angle"
    # The muscle closer to the septal direction is the PPM
    ang = lambda m: ps._angle_deg(np.array(ndimage.center_of_mass(m)) - lv_center, septal)  # noqa: E731
    gt_ppm, gt_apm = (pm1, pm2) if ang(pm1) < ang(pm2) else (pm2, pm1)
    assert _dice(res["apm"], gt_apm) > 0.9
    assert _dice(res["ppm"], gt_ppm) > 0.9
    assert res["ppm_angle_to_septum_deg"] < res["apm_angle_to_septum_deg"]
    # Free trabeculae (not part of either muscle) contribute < 2 % of the muscle volume
    muscles = res["apm"] | res["ppm"]
    leak = (muscles & trab & ~(pm1 | pm2)).sum()
    assert leak < 0.02 * muscles.sum()


def test_fallback_path_and_missing_rv():
    img, lv, rv, pm1, pm2, trab = make_phantom()
    tissue = ps.threshold_lv_tissue(img, lv)
    saved = ps.find_papillary_cores
    try:
        ps.find_papillary_cores = lambda *a, **k: None
        res = ps.split_papillary_muscles(tissue, lv, VOX, None)
    finally:
        ps.find_papillary_cores = saved
    assert res["split_method"] == "distance_peaks_fallback"
    assert res["labelling_method"] == "image_axis_fallback"
    assert res["apm"].any() and res["ppm"].any()


def test_residual_blood_pool_is_detected():
    img, lv, *_ = make_phantom()
    tissue = ps.threshold_lv_tissue(img, lv, hu_max=1000)
    try:
        ps.split_papillary_muscles(tissue, lv, VOX, None)
    except ps.SplitError as e:
        assert "blood pool" in str(e)
    else:
        raise AssertionError("SplitError expected")


def test_threshold_bounds_are_inclusive():
    t = ps.threshold_lv_tissue(np.array([[-190, 242, 243, -191]]), np.ones((1, 4)), -190, 242)
    assert t.tolist() == [[True, True, False, False]]


# Semi-automated mode

def _setup(bridge_mm=0.0):
    img, lv, rv, pm1, pm2, _ = make_phantom()
    lv_center = np.array(ndimage.center_of_mass(lv))
    septal = np.array(ndimage.center_of_mass(rv)) - lv_center
    c1, c2 = (np.array(ndimage.center_of_mass(m)) for m in (pm1, pm2))
    tissue = ps.threshold_lv_tissue(img, lv)
    if bridge_mm:
        tissue = tissue | (_cylinder(np.mgrid[:N, :N, :N].astype(float), c1, c2, bridge_mm) & lv)
    # pm1 is the APM in this phantom (angularly farther from the septum)
    assert ps.classify_apm_ppm(c1, c2, lv_center, septal)[0] == "APM"
    return tissue, lv, septal, pm1, pm2, c1, c2


def test_clicks_on_the_right_cores_reproduce_the_automated_masks():
    tissue, lv, septal, _, _, c1, c2 = _setup()
    auto = ps.split_papillary_muscles(tissue, lv, VOX, septal)
    res = ps.split_papillary_muscles(tissue, lv, VOX, septal, clicks=[c1, c2])
    assert res["split_method"] == "click_cores"
    assert res["labelling_method"] == "operator_clicks"
    assert res["septal_rule_agrees"] is True and res["qc_flag"] == ""
    assert np.array_equal(auto["apm"], res["apm"]) and np.array_equal(auto["ppm"], res["ppm"])


def test_operator_decides_which_muscle_is_which():
    tissue, lv, septal, _, _, c1, c2 = _setup()
    a = ps.split_papillary_muscles(tissue, lv, VOX, septal, clicks=[c1, c2])
    b = ps.split_papillary_muscles(tissue, lv, VOX, septal, clicks=[c2, c1])
    assert np.array_equal(a["apm"], b["ppm"]) and np.array_equal(a["ppm"], b["apm"])
    assert b["septal_rule_agrees"] is False and b["qc_flag"] == "check"


def test_marks_separate_fused_muscles():
    # A bridge as thick as the muscles joins them; the automated mode mixes them up, any kind of mark restores both
    tissue, lv, septal, pm1, pm2, c1, c2 = _setup(bridge_mm=4.5)
    mid = (c1 + c2) / 2
    line = [(mid - [7, 0, 0], mid + [7, 0, 0])]

    def recovered(res):
        return (res["apm"] & pm1).sum() / pm1.sum(), (res["ppm"] & pm2).sum() / pm2.sum()

    assert min(recovered(ps.split_papillary_muscles(tissue, lv, VOX, septal))) < 0.1
    for kwargs in ({"clicks": [c1, c2]}, {"cut_lines": line}, {"clicks": [c1, c2], "cut_lines": line}):
        res = ps.split_papillary_muscles(tissue, lv, VOX, septal, **kwargs)
        assert min(recovered(res)) > 0.9
        assert not (res["apm"] & res["ppm"]).any()


def test_cut_tissue_is_given_back():
    tissue, lv, septal, _, _, c1, c2 = _setup(bridge_mm=3.0)
    mid = (c1 + c2) / 2
    line = [(mid - [7, 0, 0], mid + [7, 0, 0])]
    res = ps.split_papillary_muscles(tissue, lv, VOX, septal, cut_lines=line)
    tube = ps.cut_line_mask(tissue.shape, line, VOX) & tissue
    assert res["cut_voxels"] == tube.sum() > 0 and res["n_cut_lines"] == 1
    # Without the give-back step this would be 0; the clean-up may trim the thin middle of the bridge
    assert ((res["apm"] | res["ppm"]) & tube).sum() > 0.5 * tube.sum()


def test_far_click_and_wrong_number_of_clicks_are_rejected():
    tissue, lv, septal, _, _, c1, c2 = _setup()
    empty = np.array(ndimage.center_of_mass(lv))
    for clicks in ([empty, c2], [c1]):
        try:
            ps.split_papillary_muscles(tissue, lv, VOX, septal, clicks=clicks)
        except ps.SplitError:
            pass
        else:
            raise AssertionError("SplitError expected")


def test_variant_follows_from_the_marks():
    assert [ps.variant_from_marks(*m) for m in ((0, 0), (2, 0), (0, 1), (2, 3))] == list(ps.VARIANTS)
    assert ps.available_variants("clicks_cut") == ("clicks_cut", "auto", "clicks", "cut")