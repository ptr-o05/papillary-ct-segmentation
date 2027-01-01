"""
Automated and semi-automated 3D segmentation of the left ventricular papillary muscles (APM, PPM) and myocardium on contrast-enhanced cardiac CT, with PyRadiomics feature extraction — a 3D Slicer batch script.
Pipeline (see README.md and the Methods section of the accompanying paper):

  The CT volume is processed on its native voxel grid (no resampling before segmentation).
  Step 1  Chamber localization with TotalSegmentator (task ``heartchambers_highres``), then intensity windowing of the left ventricular (LV) cavity mask to
          -190 ... +242 HU. This removes contrast-enhanced blood pool and keeps papillary/trabecular tissue (fatty and lean).
  Step 2  Multi-scale morphological opening of the thresholded LV tissue with a spherical structuring element (radius 3.5 -> 1.0 mm, step 0.5 mm).
          Connected components are scored by volume x compactness x cavity depth; the two best components that are >= 45 deg apart about the LV centroid and >= 12 mm apart are taken as the papillary cores.
  Step 3  Re-growth of the two cores to the full thresholded tissue mask with a seeded (flat-cost) watershed, a light morphological clean-up, and anatomical labelling: the muscle whose centroid vector is angularly
          farther from the LV->RV (septal) direction is the anterolateral papillary muscle (APM), the closer one the posteromedial (PPM). The LV myocardium (TotalSegmentator) with both papillary masks removed is kept as a third region.
          In the semi-automated mode an operator can guide Steps 2-3 with two clicks (first APM, then PPM), with cut lines, or with both:
          * clicks choose the two cores and name the muscles;
          * a cut line removes a thin tube of tissue where a muscle is fused with trabeculae or with the other muscle; the tube is given back after the split.
          Everything else is identical to the automated mode.
  Step 4  PyRadiomics feature extraction (SlicerRadiomics) for APM, PPM and myocardium with the supplied parameter file, optionally repeated over several fixed bin widths.
          The image and masks are resampled to 0.75 mm isotropic spacing by PyRadiomics (resampledPixelSpacing in the parameter file).

The core algorithm (everything above the '---- 3D Slicer' marker) is pure NumPy / SciPy / scikit-image and can be imported and unit-tested outside 3D Slicer. The GUI and I/O section requires 3D Slicer with the TotalSegmentator and SlicerRadiomics extensions installed.

The mode is chosen in the window that opens. Usage inside 3D Slicer (Python console):

    p = r"/path/to/papillary_segmentation.py"
    exec(open(p).read(), {"__file__": p, "__name__": "__main__"})

or from the command line:

    Slicer --python-script /path/to/papillary_segmentation.py
"""

import csv
import glob
import json
import os
import re
import shutil
import tempfile
import time

import numpy as np
from scipy import ndimage

try:
    from skimage import morphology as skmorph
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
except ImportError:
    skmorph = peak_local_max = watershed = None

__version__ = "1.1.0"

# Segmentation parameters

TOTALSEGMENTATOR_TASK = "heartchambers_highres"

HU_MIN = -190                       # lower bound of the tissue window
HU_MAX_DEFAULT = 242                # upper bound of the tissue window
BLOOD_POOL_FRACTION_LIMIT = 0.70    # tissue/LV voxel ratio above which residual blood pool is assumed (triggers a warning)
OPENING_RADIUS_MAX_MM = 3.5         # multi-scale opening: start radius
OPENING_RADIUS_MIN_MM = 1.0         # multi-scale opening: end radius
OPENING_RADIUS_STEP_MM = 0.5        # multi-scale opening: decrement
MIN_CORE_VOLUME_ML = 0.10           # smallest component considered a papillary muscle core
N_CANDIDATES_TO_SCORE = 10          # largest components scored per radius
MAX_DEPTH_BONUS_VOX = 10.0          # cap of the cavity-depth bonus (voxels)
CONSOLIDATION_ITERATIONS = 2        # dilation used to attach satellites to cores
MIN_CORE_ANGLE_DEG = 45.0           # minimum angular separation of the 2 cores
MIN_CORE_DISTANCE_MM = 12.0         # minimum Euclidean separation of the 2 cores
CLEANUP_ITERATIONS = 2              # erosion/dilation of the final clean-up

# Fallback (distance-transform peaks), used only if no opening radius isolates two cores

FALLBACK_PEAK_MIN_DISTANCE_VOX = 3
FALLBACK_SAFE_MARGIN_MM = 10.0

# Semi-automated mode (operator clicks and cut lines)

CLICK_SNAP_MM = 5.0                 # a click at most this far from tissue is moved onto it
CLICK_SEED_MM = 3.0                 # seed radius when the clicks themselves are the watershed markers
CUT_RADIUS_MM = 1.5                 # radius of the tube removed along a cut line
CROP_MARGIN_VOX = 12                # margin around the LV bounding box (speed only, no effect on the masks)
QC_VOLUME_RATIO = 0.25              # smaller/larger muscle volume below which a case is flagged for review

VARIANTS = ("auto", "clicks", "cut", "clicks_cut")

SEGMENT_NAMES = {"apm": "APM", "ppm": "PPM", "myo": "Myocardium"}
SEGMENT_COLORS = {"apm": (0.75, 0.22, 0.17), "ppm": (0.14, 0.24, 0.55),
                  "myo": (0.85, 0.65, 0.55)}


class SplitError(ValueError):
    # Raised when APM/PPM separation fails for a recoverable reason
    pass

# Core algorithm

def threshold_lv_tissue(image_hu, lv_mask, hu_min=HU_MIN, hu_max=HU_MAX_DEFAULT):
    # Voxels of the LV cavity mask whose intensity lies in min-max HU range
    # Contrast-enhanced blood pool lies above max HU threshold; fatty (from -190 to -30 HU) and lean (from 0 to 242 HU) tissue is retained, bounds are inclusive

    return (lv_mask > 0) & (image_hu >= hu_min) & (image_hu <= hu_max)


def compactness_score(component_mask):
    # 1/elongation of a component, from the eigenvalues of the covariance matrix of its voxel coordinates; 1 for an isotropic blob; 0 for a thin bridge (trabecula)
    coords = np.argwhere(component_mask)
    if len(coords) < 4:
        return 0.0
    centered = coords - coords.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 1e-6, None)
    return float(eigvals.min() / eigvals.max())


def _angle_deg(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def find_papillary_cores(tissue_mask, voxel_mm, lv_depth_map, lv_center,
                         min_radius_mm=OPENING_RADIUS_MIN_MM,
                         max_radius_mm=OPENING_RADIUS_MAX_MM,
                         step_mm=OPENING_RADIUS_STEP_MM,
                         min_core_volume_ml=MIN_CORE_VOLUME_ML,
                         n_candidates_to_score=N_CANDIDATES_TO_SCORE,
                         max_depth_bonus_vox=MAX_DEPTH_BONUS_VOX,
                         consolidation_iterations=CONSOLIDATION_ITERATIONS,
                         min_angle_deg=MIN_CORE_ANGLE_DEG,
                         min_distance_mm=MIN_CORE_DISTANCE_MM):

    # Step 2: multi-scale morphological isolation of the two papillary cores
    # Returns '(core1, core2, discarded_components, radius_mm)' for the largest opening radius at which two admissible cores exist, or 'None' if no radius satisfies the criterion

    min_core_vox = (min_core_volume_ml * 1000.0) / (voxel_mm ** 3)
    r_mm = max_radius_mm

    while r_mm >= min_radius_mm - 1e-9:
        r_vox = max(1, int(round(r_mm / voxel_mm)))
        opened = ndimage.binary_opening(tissue_mask, structure=skmorph.ball(r_vox))
        labeled, n = ndimage.label(opened)

        if n >= 2:
            sizes = ndimage.sum(opened, labeled, range(1, n + 1))
            top_idx = np.argsort(sizes)[::-1][:n_candidates_to_score]

            scored = []
            for idx in top_idx:
                vol_vox = sizes[idx]
                if vol_vox < min_core_vox:
                    continue
                comp = labeled == (idx + 1)
                centroid = tuple(np.round(ndimage.center_of_mass(comp)).astype(int))
                depth = min(lv_depth_map[centroid], max_depth_bonus_vox)
                score = vol_vox * compactness_score(comp) * (1.0 + depth)
                scored.append({"score": score, "mask": comp, "centroid": np.array(centroid)})

            if len(scored) >= 2:
                scored.sort(key=lambda s: s["score"], reverse=True)
                core1 = scored[0]
                vec1 = core1["centroid"] - np.asarray(lv_center)

                core2_idx = -1
                for i in range(1, len(scored)):
                    cand = scored[i]
                    vec2 = cand["centroid"] - np.asarray(lv_center)
                    dist_mm = np.linalg.norm(cand["centroid"] - core1["centroid"]) * voxel_mm
                    if _angle_deg(vec1, vec2) >= min_angle_deg and dist_mm >= min_distance_mm:
                        core2_idx = i
                        break

                if core2_idx > 0:
                    core1_mask = core1["mask"].copy()
                    core2_mask = scored[core2_idx]["mask"].copy()
                    zone1 = ndimage.binary_dilation(core1_mask, iterations=consolidation_iterations) & tissue_mask
                    zone2 = ndimage.binary_dilation(core2_mask, iterations=consolidation_iterations) & tissue_mask

                    discarded = []
                    for i, cand in enumerate(scored):
                        if i in (0, core2_idx):
                            continue
                        if np.any(cand["mask"] & zone1):
                            core1_mask |= cand["mask"]
                        elif np.any(cand["mask"] & zone2):
                            core2_mask |= cand["mask"]
                        else:
                            discarded.append(cand["mask"])
                    return core1_mask, core2_mask, discarded, r_mm

        r_mm -= step_mm

    return None

# Step 3a: re-grow the eroded cores to the full thresholded tissue mask
# A watershed on a flat cost image seeded with the cores is a geodesic nearest-seed partition of the tissue mask
# Discarded components are entered as a third ('debris') label so that they do not get attached to either muscle; returns an integer label map (1 = core1, 2 = core2, 3 = debris)

def regrow_cores(tissue_mask, core1, core2, discarded):
    markers = np.zeros(tissue_mask.shape, dtype=np.int32)
    for d in discarded:
        markers[d] = 3
    markers[core1] = 1
    markers[core2] = 2
    flat_cost = np.zeros(tissue_mask.shape, dtype=np.float32)
    return watershed(flat_cost, markers=markers, mask=tissue_mask)

# Fallback for Step 2/3: seeded watershed on the negative distance transform of the tissue mask, with seeds at the two thickest, deepest, sufficiently separated local maxima
# Used only when find_papillary_cores() returns 'None'

def split_by_distance_peaks(tissue_mask, lv_depth_map, voxel_mm, lv_center,
                            min_angle_deg=MIN_CORE_ANGLE_DEG,
                            min_distance_mm=MIN_CORE_DISTANCE_MM):
    dist_map = ndimage.distance_transform_edt(tissue_mask)
    smooth = ndimage.gaussian_filter(dist_map, sigma=1.0)
    peaks = peak_local_max(smooth, min_distance=FALLBACK_PEAK_MIN_DISTANCE_VOX)
    if len(peaks) < 2:
        raise SplitError("Fewer than two tissue islands detected")

    scored = sorted(
        ({"coord": np.array(p), "score": dist_map[tuple(p)] * lv_depth_map[tuple(p)]} for p in peaks),
        key=lambda s: s["score"], reverse=True)

    m1 = scored[0]["coord"]
    vec1 = m1 - np.asarray(lv_center)
    m2_idx = -1
    for i in range(1, len(scored)):
        cand = scored[i]["coord"]
        vec2 = cand - np.asarray(lv_center)
        dist_mm = np.linalg.norm(cand - m1) * voxel_mm
        if _angle_deg(vec1, vec2) >= min_angle_deg and dist_mm >= min_distance_mm:
            m2_idx = i
            break
    if m2_idx < 0:
        raise SplitError("Second papillary muscle not found (separation failed)")
    m2 = scored[m2_idx]["coord"]

    markers = np.zeros(tissue_mask.shape, dtype=np.int32)
    markers[tuple(m1)] = 1
    markers[tuple(m2)] = 2
    safe_margin_vox = int(FALLBACK_SAFE_MARGIN_MM / voxel_mm)
    for i, s in enumerate(scored):
        if i in (0, m2_idx):
            continue
        p = s["coord"]
        if np.linalg.norm(p - m1) > safe_margin_vox and np.linalg.norm(p - m2) > safe_margin_vox:
            markers[tuple(p)] = 3
    return watershed(-dist_map, markers=markers, mask=tissue_mask)

# Semi-automated mode, clicks: same opening ladder as find_papillary_cores(), but the cores are the opened components under the two clicks
# The other large components are attached to a core or discarded exactly as in the automated mode
# Returns '(core1, core2, discarded_components, radius_mm, (snap1_mm, snap2_mm))' or 'None' if the clicks never fall into two separate components

def _snap_to_mask(point, mask, max_mm, voxel_mm):
    # Nearest mask voxel to a point (k, j, i); returns (index, distance_mm) or (None, distance_mm) if farther than max_mm
    p = tuple(int(round(v)) for v in point)
    if all(0 <= p[a] < mask.shape[a] for a in range(3)) and mask[p]:
        return p, 0.0
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return None, float("inf")
    d = np.linalg.norm(coords - np.asarray(point, float), axis=1) * voxel_mm
    i = int(np.argmin(d))
    if d[i] > max_mm:
        return None, float(d[i])
    return tuple(coords[i]), float(d[i])


def find_cores_from_clicks(tissue_mask, clicks, voxel_mm,
                           min_radius_mm=OPENING_RADIUS_MIN_MM,
                           max_radius_mm=OPENING_RADIUS_MAX_MM,
                           step_mm=OPENING_RADIUS_STEP_MM,
                           min_core_volume_ml=MIN_CORE_VOLUME_ML,
                           n_candidates=N_CANDIDATES_TO_SCORE,
                           consolidation_iterations=CONSOLIDATION_ITERATIONS):
    min_core_vox = (min_core_volume_ml * 1000.0) / (voxel_mm ** 3)
    r_mm = max_radius_mm
    while r_mm >= min_radius_mm - 1e-9:
        r_vox = max(1, int(round(r_mm / voxel_mm)))
        opened = ndimage.binary_opening(tissue_mask, structure=skmorph.ball(r_vox))
        labeled, n = ndimage.label(opened)
        if n >= 2:
            snaps = [_snap_to_mask(c, opened, CLICK_SNAP_MM, voxel_mm) for c in clicks]
            l1, l2 = (labeled[p] if p is not None else 0 for p, _ in snaps)
            if l1 > 0 and l2 > 0 and l1 != l2:
                sizes = ndimage.sum(opened, labeled, range(1, n + 1))
                if sizes[l1 - 1] >= min_core_vox and sizes[l2 - 1] >= min_core_vox:
                    core1, core2 = labeled == l1, labeled == l2
                    zone1 = ndimage.binary_dilation(core1, iterations=consolidation_iterations) & tissue_mask
                    zone2 = ndimage.binary_dilation(core2, iterations=consolidation_iterations) & tissue_mask
                    discarded = []
                    for idx in np.argsort(sizes)[::-1][:n_candidates]:
                        if idx + 1 in (l1, l2) or sizes[idx] < min_core_vox:
                            continue
                        comp = labeled == idx + 1
                        if np.any(comp & zone1):
                            core1 |= comp
                        elif np.any(comp & zone2):
                            core2 |= comp
                        else:
                            discarded.append(comp)
                    return core1, core2, discarded, r_mm, (snaps[0][1], snaps[1][1])
        r_mm -= step_mm
    return None

# Semi-automated mode, clicks, fallback for muscles that stay fused at every opening radius: small balls at the clicks seed a watershed on the negative distance transform

def split_by_click_seeds(tissue_mask, clicks, voxel_mm):
    dist_map = ndimage.distance_transform_edt(tissue_mask)
    markers = np.zeros(tissue_mask.shape, dtype=np.int32)
    zz, yy, xx = np.ogrid[tuple(slice(0, n) for n in tissue_mask.shape)]
    r_vox = CLICK_SEED_MM / voxel_mm
    snaps = []
    for label, (name, click) in enumerate(zip(("APM", "PPM"), clicks), start=1):
        p, d = _snap_to_mask(click, tissue_mask, CLICK_SNAP_MM, voxel_mm)
        if p is None:
            raise SplitError(f"The {name} click is more than {CLICK_SNAP_MM:.0f} mm from tissue")
        ball = ((zz - p[0]) ** 2 + (yy - p[1]) ** 2 + (xx - p[2]) ** 2) <= r_vox ** 2
        markers[ball & tissue_mask & (markers == 0)] = label
        snaps.append(d)
    return watershed(-dist_map, markers=markers, mask=tissue_mask), tuple(snaps)

# Semi-automated mode, cut lines: voxels closer than radius_mm to any line; lines are pairs of (k, j, i) end points

def cut_line_mask(shape, cut_lines, voxel_mm, radius_mm=CUT_RADIUS_MM):
    out = np.zeros(shape, dtype=bool)
    r = radius_mm / voxel_mm
    for p0, p1 in cut_lines:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        lo = np.maximum(np.floor(np.minimum(p0, p1) - r - 1).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(p0, p1) + r + 2).astype(int), shape)
        if np.any(hi <= lo):
            continue
        grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1).astype(float)
        d = p1 - p0
        length2 = float(d @ d)
        t = np.clip(((grid - p0) @ d) / length2, 0, 1) if length2 > 0 else np.zeros(grid.shape[:-1])
        dist = np.linalg.norm(grid - (p0 + t[..., None] * d), axis=-1)
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= dist <= r
    return out

# Step 3b: light clean-up: erode, keep the largest connected component, dilate back and intersect with the original mask
# Removes thin trabecular bridges left attached after the watershed; if erosion removes everything the mask is returned unchanged

def remove_trabecular_bridges(mask, iterations=CLEANUP_ITERATIONS):
    eroded = ndimage.binary_erosion(mask, iterations=iterations)
    labeled, n = ndimage.label(eroded)
    if n == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    main = labeled == sizes.argmax()
    return ndimage.binary_dilation(main, iterations=iterations) & mask

# Step 3c: anatomical labelling by angle to the septal (LV -> RV) vector
# Returns '(label_of_1, label_of_2, angle_1, angle_2)' or 'None' if no septal vector is available
# The muscle angularly farther from the septal direction is the APM (anterolateral), the closer one the PPM (posteromedial)

def classify_apm_ppm(center1, center2, lv_center, septal_vector):
    if septal_vector is None or np.linalg.norm(septal_vector) < 1e-6:
        return None
    a1 = _angle_deg(np.asarray(center1) - np.asarray(lv_center), septal_vector)
    a2 = _angle_deg(np.asarray(center2) - np.asarray(lv_center), septal_vector)
    if a1 < a2:
        return "PPM", "APM", a1, a2
    return "APM", "PPM", a1, a2

# Steps 2-3 end to end:
# :param tissue_mask: boolean array, thresholded LV tissue
# :param lv_mask: boolean array, full LV cavity mask (blood pool + tissue)
# :param voxel_mm: in-plane (x) voxel spacing in mm, used to convert the mm parameters to voxels
# :param septal_vector: LV-centroid -> RV-centroid vector in voxel index space, or 'None'
# :param check_blood_pool: raise :class:'SplitError' when the tissue mask occupies more than 'BLOOD_POOL_FRACTION_LIMIT' of the LV (residual contrast-enhanced blood); disabled after manual correction
# :param clicks: operator clicks '[(k, j, i) of the APM, (k, j, i) of the PPM]' in voxel indices, or 'None' (cores found automatically)
# :param cut_lines: list of '((k, j, i), (k, j, i))' line end points in voxel indices, or 'None'
# :returns: dict with boolean masks 'apm'/'ppm' (cleaned) and QC fields

def split_papillary_muscles(tissue_mask, lv_mask, voxel_mm, septal_vector=None,
                            check_blood_pool=True, clicks=None, cut_lines=None):
    full_tissue = np.asarray(tissue_mask).astype(bool)
    full_lv = np.asarray(lv_mask).astype(bool)
    if clicks is not None and len(clicks) != 2:
        raise SplitError("Exactly two clicks are needed (first APM, then PPM)")

    n_tissue, n_lv = int(full_tissue.sum()), int(full_lv.sum())
    tissue_fraction = n_tissue / n_lv if n_lv else float("nan")
    if check_blood_pool and n_lv and tissue_fraction > BLOOD_POOL_FRACTION_LIMIT:
        raise SplitError(
            f"Residual blood pool: thresholded tissue is {tissue_fraction * 100:.0f}% of the LV "
            f"cavity (> {BLOOD_POOL_FRACTION_LIMIT * 100:.0f}%), lower the upper HU threshold")
    if n_tissue == 0 or n_lv == 0:
        raise SplitError("Thresholded LV tissue mask is empty")

    # Work in the LV bounding box; this only saves time
    idx = np.argwhere(full_lv | full_tissue)
    lo = np.maximum(idx.min(axis=0) - CROP_MARGIN_VOX, 0)
    hi = np.minimum(idx.max(axis=0) + CROP_MARGIN_VOX + 1, full_lv.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    tissue_mask, lv_mask = full_tissue[box], full_lv[box]

    lv_center = np.array(ndimage.center_of_mass(lv_mask))
    lv_depth_map = ndimage.distance_transform_edt(lv_mask)

    # Cut lines are taken out of the tissue before the muscles are separated
    work = tissue_mask
    cut_voxels = 0
    if cut_lines:
        tube = cut_line_mask(tissue_mask.shape, [(np.asarray(a, float) - lo, np.asarray(b, float) - lo) for a, b in cut_lines],
                             voxel_mm)
        cut_voxels = int((tube & tissue_mask).sum())
        work = tissue_mask & ~tube

    radius_mm = float("nan")
    snaps = (float("nan"), float("nan"))
    if clicks is not None:
        local_clicks = [np.asarray(c, float) - lo for c in clicks]
        cores = find_cores_from_clicks(work, local_clicks, voxel_mm)
        if cores is not None:
            core1, core2, discarded, radius_mm, snaps = cores
            labels = regrow_cores(work, core1, core2, discarded)
            split_method = "click_cores"
        else:
            labels, snaps = split_by_click_seeds(work, local_clicks, voxel_mm)
            split_method = "click_seeds_fallback"
    else:
        cores = find_papillary_cores(work, voxel_mm, lv_depth_map, lv_center)
        if cores is not None:
            core1, core2, discarded, radius_mm = cores
            labels = regrow_cores(work, core1, core2, discarded)
            split_method = "multiscale_opening"
        else:
            labels = split_by_distance_peaks(work, lv_depth_map, voxel_mm, lv_center)
            split_method = "distance_peaks_fallback"

    if cut_lines:
        # Give the removed tube back to whichever region reaches it first
        labels = watershed(np.zeros(tissue_mask.shape, dtype=np.float32), markers=labels, mask=tissue_mask)

    mask1, mask2 = labels == 1, labels == 2
    if not mask1.any() or not mask2.any():
        raise SplitError("Watershed produced an empty muscle label")
    c1, c2 = ndimage.center_of_mass(mask1), ndimage.center_of_mass(mask2)

    classification = classify_apm_ppm(c1, c2, lv_center, septal_vector)
    septal_rule_agrees = ""
    if classification is not None:
        name1, name2, angle1, angle2 = classification
        labelling_method = "septal_angle"
    else:
        # Orientation-dependent fallback (no RV available): in the default
        # Slicer array layout (K, J, I) axis 1 runs anterior -> posterior, so the more anterior muscle is called APM
        name1, name2 = ("APM", "PPM") if c1[1] < c2[1] else ("PPM", "APM")
        angle1 = angle2 = float("nan")
        labelling_method = "image_axis_fallback"
    if clicks is not None:
        # The operator names the muscles; the septal rule is only recorded as a check
        if classification is not None:
            septal_rule_agrees = name1 == "APM"
        name1, name2 = "APM", "PPM"
        labelling_method = "operator_clicks"

    if name1 == "APM":
        apm, ppm, apm_angle, ppm_angle = mask1, mask2, angle1, angle2
    else:
        apm, ppm, apm_angle, ppm_angle = mask2, mask1, angle2, angle1

    full_apm, full_ppm = np.zeros(full_lv.shape, dtype=bool), np.zeros(full_lv.shape, dtype=bool)
    full_apm[box] = remove_trabecular_bridges(apm)
    full_ppm[box] = remove_trabecular_bridges(ppm)
    v_apm, v_ppm = int(full_apm.sum()), int(full_ppm.sum())
    suspicious = min(v_apm, v_ppm) < QC_VOLUME_RATIO * max(v_apm, v_ppm) or septal_rule_agrees is False

    return {
        "apm": full_apm,
        "ppm": full_ppm,
        "split_method": split_method,
        "opening_radius_mm": radius_mm,
        "labelling_method": labelling_method,
        "apm_angle_to_septum_deg": apm_angle,
        "ppm_angle_to_septum_deg": ppm_angle,
        "tissue_fraction_of_lv": tissue_fraction,
        "septal_rule_agrees": septal_rule_agrees,
        "click_snap_apm_mm": snaps[0],
        "click_snap_ppm_mm": snaps[1],
        "n_cut_lines": len(cut_lines) if cut_lines else 0,
        "cut_voxels": cut_voxels,
        "qc_flag": "check" if suspicious else "",
    }

# Operator marks -> variant. A mark file without clicks and lines means that the automated result is accepted

def variant_from_marks(n_clicks, n_lines):
    if n_clicks not in (0, 2):
        raise ValueError("Place both clicks (first APM, then PPM) or none")
    return {(False, False): "auto", (True, False): "clicks",
            (False, True): "cut", (True, True): "clicks_cut"}[(n_clicks == 2, n_lines > 0)]


def available_variants(main_variant):
    # The requested variant first, then the ones that can be computed from the same marks
    others = {"auto": (), "clicks": ("auto",), "cut": ("auto",), "clicks_cut": ("auto", "clicks", "cut")}
    return (main_variant,) + others[main_variant]


def read_threshold_overrides(path):
    # Optional CSV with the columns case_id,max_hu (patient_id is accepted as well)
    out = {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                out[(row.get("case_id") or row["patient_id"]).strip()] = int(float(row["max_hu"]))
    return out

# 3D Slicer batch application (GUI, I/O, TotalSegmentator, radiomics)

try:
    import slicer
    import qt
    import ctk
    import vtk
except ImportError:
    slicer = qt = ctk = vtk = None


LOG_COLUMNS = [
    "case_id", "variant", "status", "qc_flag", "voxel_spacing_mm", "upper_threshold_HU", "manual_correction",
    "tissue_fraction_of_lv", "split_method", "opening_radius_mm",
    "labelling_method", "apm_angle_to_septum_deg", "ppm_angle_to_septum_deg",
    "septal_rule_agrees", "click_snap_apm_mm", "click_snap_ppm_mm", "n_cut_lines", "cut_voxels",
    "apm_volume_ml", "ppm_volume_ml", "myocardium_volume_ml",
    "bin_widths_HU", "processing_time_s", "timestamp", "script_version",
]


def _ensure_scikit_image():
    # scikit-image is not bundled with 3D Slicer; offer to install it
    global skmorph, peak_local_max, watershed
    if skmorph is not None:
        return True
    if not slicer.util.confirmOkCancelDisplay(
            "This script requires the Python package 'scikit-image', which is not "
            "installed in this 3D Slicer. Install it now?"):
        return False
    slicer.util.pip_install("scikit-image")
    from skimage import morphology as skmorph
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    return True


def _find_segment_id(segmentation, *name_fragments):
    # First segment whose lower-case name contains all given fragments
    for i in range(segmentation.GetNumberOfSegments()):
        s_id = segmentation.GetNthSegmentID(i)
        name = segmentation.GetSegment(s_id).GetName().lower()
        if all(f in name for f in name_fragments):
            return s_id
    return ""


def _parameter_file_for_bin_width(base_param_path, bin_width, temp_dir):
    # Copy of the PyRadiomics parameter file with 'binWidth' replaced.
    # Uses a text substitution so that no YAML library is required. The file must already contain a 'binWidth:' entry.
    with open(base_param_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if not re.search(r"(?m)^\s*binWidth\s*:", text):
        raise ValueError("Parameter file has no 'binWidth' entry; cannot run a bin-width sweep")
    new_text = re.sub(r"(?m)^(\s*binWidth\s*:\s*)\S+", lambda m: f"{m.group(1)}{bin_width}", text)
    out_path = os.path.join(temp_dir, f"{os.path.splitext(os.path.basename(base_param_path))[0]}_bw{bin_width}.yaml")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(new_text)
    return out_path


def _case_id(path):
    return os.path.basename(path)[:-len(".nrrd")]


def _marks_path(output_dir, case_id):
    return os.path.join(output_dir, f"{case_id}_inputs.json")


def _load_marks(output_dir, case_id):
    # Operator marks of a case in RAS millimetres, or None if the case has not been marked
    path = _marks_path(output_dir, case_id)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _ras_to_kji(volume, ras):
    m = vtk.vtkMatrix4x4()
    volume.GetRASToIJKMatrix(m)
    i, j, k, _ = m.MultiplyPoint([ras[0], ras[1], ras[2], 1.0])
    return (k, j, i)


class MarkingWindow:
    # Step 1 of the semi-automated mode: the operator goes through the CT volumes and places clicks and cut lines
    # Nothing is computed here. Marks are saved in RAS millimetres to <id>_inputs.json, so the masks can be recomputed later without the operator

    WINDOW, LEVEL = 700, 150

    def __init__(self, files, output_dir, on_close):
        self.files, self.output_dir, self.on_close = files, output_dir, on_close
        self.index = 0
        self.volume = None
        self.clicks = None
        self._build_ui()
        unmarked = [i for i, f in enumerate(files) if _load_marks(output_dir, _case_id(f)) is None]
        self.go(unmarked[0] if unmarked else 0)

    def _build_ui(self):
        self.dialog = qt.QDialog(slicer.util.mainWindow())
        self.dialog.setWindowTitle("Mark papillary muscles")
        self.dialog.setWindowFlags(self.dialog.windowFlags() | qt.Qt.WindowStaysOnTopHint)
        layout = qt.QVBoxLayout(self.dialog)
        self.title = qt.QLabel("")
        self.title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(self.title)
        help_label = qt.QLabel(
            "Clicks: first the APM, then the PPM, in the thick belly of each muscle\n"
            "(not at the base, not at the tip, not at a junction with another structure).\n"
            "Cut line: two points across the place where a muscle is fused with trabeculae\n"
            "or with the other muscle. Add as many lines as needed.\n"
            "Use clicks, cut lines, or both. With no marks the automated result is used.")
        help_label.setStyleSheet("color: #555;")
        layout.addWidget(help_label)

        def button_row(*buttons):
            row = qt.QHBoxLayout()
            for text, slot in buttons:
                b = qt.QPushButton(text)
                b.connect("clicked()", slot)
                row.addWidget(b)
            layout.addLayout(row)

        button_row(("Place APM, PPM", self.place_clicks), ("Clear clicks", self.clear_clicks))
        button_row(("Add cut line", self.place_line), ("Delete cut lines", self.clear_lines))
        self.info = qt.QLabel("")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        button_row(("<< Back", lambda: self.go(self.index - 1)), ("Skip (do not save)", lambda: self.go(self.index + 1)),
                   ("Save and next >>", self.save_and_next))
        button_row(("Close", self.close))
        self.dialog.connect("rejected()", self.close)
        self.dialog.show()

    def say(self, text):
        self.info.setText(text)
        slicer.app.processEvents()

    # markups
    def _place(self, node, persistent):
        selection = slicer.app.applicationLogic().GetSelectionNode()
        selection.SetReferenceActivePlaceNodeClassName(node.GetClassName())
        selection.SetActivePlaceNodeID(node.GetID())
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(1 if persistent else 0)
        interaction.SetCurrentInteractionMode(interaction.Place)

    def _end_place(self):
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetCurrentInteractionMode(interaction.ViewTransform)

    def _new_click_node(self):
        self.clicks = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "APM_PPM_clicks")
        self.clicks.SetMaximumNumberOfControlPoints(2)
        self.clicks.AddObserver(slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self._on_click)

    def _on_click(self, caller, event):
        for i in range(min(caller.GetNumberOfControlPoints(), 2)):
            caller.SetNthControlPointLabel(i, ("APM", "PPM")[i])
        if caller.GetNumberOfDefinedControlPoints() >= 2:
            self._end_place()

    def place_clicks(self):
        if self.clicks is None:
            return
        if self.clicks.GetNumberOfDefinedControlPoints() >= 2:
            self.say("Both clicks are already placed. Drag them, or clear them to place them again.")
            return
        self._place(self.clicks, True)

    def clear_clicks(self):
        if self.clicks is not None:
            self.clicks.RemoveAllControlPoints()

    def _add_line_node(self):
        line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "cut")
        line.CreateDefaultDisplayNodes()
        line.GetDisplayNode().SetSelectedColor(1.0, 0.85, 0.0)
        return line

    def place_line(self):
        if self.volume is not None:
            self._place(self._add_line_node(), False)

    def _line_nodes(self):
        return list(slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode"))

    def clear_lines(self):
        for node in self._line_nodes():
            slicer.mrmlScene.RemoveNode(node)

    @staticmethod
    def _points(node):
        points = []
        for i in range(node.GetNumberOfDefinedControlPoints()):
            p = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(i, p)
            points.append(p)
        return points

    # navigation
    def go(self, index):
        self._end_place()
        if index < 0:
            return
        slicer.mrmlScene.Clear(0)
        self.volume = self.clicks = None
        self.index = min(index, len(self.files))
        if self.index >= len(self.files):
            self.title.setText("All cases shown")
            self.say("Close this window and press 'Start batch' to compute the masks.")
            return
        path = self.files[self.index]
        case_id = _case_id(path)
        self.title.setText(f"{case_id}   ({self.index + 1} / {len(self.files)})")
        self.say("Loading...")
        try:
            self.volume = slicer.util.loadVolume(path)
        except Exception as e:
            self.say(f"Could not load this volume: {e}")
            return
        display = self.volume.GetDisplayNode()
        display.SetAutoWindowLevel(False)
        display.SetWindowLevel(self.WINDOW, self.LEVEL)
        slicer.util.setSliceViewerLayers(background=self.volume, foreground=None, label=None, fit=True)
        self._new_click_node()
        marks = _load_marks(self.output_dir, case_id)
        if marks is None:
            self.say("Not marked yet.")
            return
        for i, p in enumerate(marks.get("clicks_ras_APM_PPM", [])):
            self.clicks.AddControlPointWorld(vtk.vtkVector3d(*p), ("APM", "PPM")[i])
        for a, b in marks.get("cut_lines_ras", []):
            line = self._add_line_node()
            line.AddControlPointWorld(vtk.vtkVector3d(*a))
            line.AddControlPointWorld(vtk.vtkVector3d(*b))
        self.say("Saved marks loaded; you can change them and save again.")

    def save_and_next(self):
        if self.volume is None:
            return
        self._end_place()
        clicks = self._points(self.clicks)
        lines = [pts for pts in (self._points(n) for n in self._line_nodes()) if len(pts) == 2]
        try:
            variant = variant_from_marks(len(clicks), len(lines))
        except ValueError as e:
            self.say(str(e))
            return
        case_id = _case_id(self.files[self.index])
        record = {"case_id": case_id, "variant": variant, "clicks_ras_APM_PPM": clicks, "cut_lines_ras": lines,
                  "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "script_version": __version__}
        with open(_marks_path(self.output_dir, case_id), "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1)
        self.go(self.index + 1)

    def close(self):
        if self.dialog is None:
            return
        dialog, self.dialog = self.dialog, None
        self._end_place()
        slicer.mrmlScene.Clear(0)
        dialog.hide()
        self.on_close()


class PapillaryMuscleSegmentationWidget(qt.QWidget if qt else object):
    # Batch GUI: iterates over all *.nrrd CT volumes in an input folder

    def __init__(self):
        super().__init__()
        script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        self.default_param_file = os.path.join(script_dir, "params", "pm_radiomics_bin16.yaml")

        self.files = []
        self.current_index = 0
        self.is_running = False
        self.threshold_overrides = {}

        # per-case state
        self.case_id = None
        self.case_t0 = None
        self.volume = None
        self.ts_node = None
        self.seg_node = None
        self.lv_arr = self.rv_arr = self.myo_arr = None
        self.variant = "auto"               # variant being saved / logged
        self.variant_queue = []             # [(variant, split result or None, error message), ...]
        self.marking_window = None
        self.split_result = None
        self.manual_correction = False
        self.radiomics_jobs = []
        self.radiomics_logic = None
        self.radiomics_table = None
        self.marks = None
        self.completed = {}
        self.temp_dir = tempfile.mkdtemp(prefix="pm_seg_")

        self._build_ui()

    # UI
    def _build_ui(self):
        layout = qt.QFormLayout()

        self.mode_combo = qt.QComboBox()
        self.mode_combo.addItem("Fully automated (no user input)")
        self.mode_combo.addItem("Semi-automated (operator clicks and/or cut lines)")
        self.mode_combo.connect("currentIndexChanged(int)", self._on_mode_changed)
        layout.addRow("Segmentation mode:", self.mode_combo)

        self.input_dir_edit = ctk.ctkPathLineEdit()
        self.input_dir_edit.filters = ctk.ctkPathLineEdit.Dirs
        self.input_dir_edit.setToolTip("Folder with contrast-enhanced cardiac CT volumes (*.nrrd). "
                                       "Files ending in .seg.nrrd are ignored.")
        self.input_dir_edit.connect("currentPathChanged(QString)", self._refresh_file_list)
        layout.addRow("Input folder (CT *.nrrd):", self.input_dir_edit)

        self.output_dir_edit = ctk.ctkPathLineEdit()
        self.output_dir_edit.filters = ctk.ctkPathLineEdit.Dirs
        self.output_dir_edit.currentPath = os.path.join(os.path.expanduser("~"), "papillary_segmentation_output")
        layout.addRow("Output folder:", self.output_dir_edit)

        self.param_file_edit = ctk.ctkPathLineEdit()
        self.param_file_edit.filters = ctk.ctkPathLineEdit.Files
        self.param_file_edit.nameFilters = ["PyRadiomics parameter file (*.yaml *.yml)"]
        self.param_file_edit.currentPath = self.default_param_file
        layout.addRow("PyRadiomics parameter file:", self.param_file_edit)

        self.bin_widths_edit = qt.QLineEdit("16")
        self.bin_widths_edit.setToolTip("Comma-separated fixed bin widths in HU, e.g. 16 or 2,4,8,16,32. The main "
                                        "analysis of the paper used 16 HU. "
                                        "Each value overrides 'binWidth' in the parameter file.")
        layout.addRow("Bin widths (HU):", self.bin_widths_edit)

        self.hu_max_spin = qt.QSpinBox()
        self.hu_max_spin.setRange(HU_MIN, 1000)
        self.hu_max_spin.setValue(HU_MAX_DEFAULT)
        self.hu_max_spin.setToolTip("Upper bound of the tissue window inside the LV cavity. Lower it when "
                                    "contrast-enhanced blood remains in the segmented tissue.")
        layout.addRow(f"Upper HU threshold (lower = {HU_MIN} HU):", self.hu_max_spin)

        self.reuse_ts_check = qt.QCheckBox("Reuse saved chamber segmentations from the output folder")
        self.reuse_ts_check.setToolTip("Loads <id>_TotalSegmentator.seg.nrrd instead of running TotalSegmentator again. "
                                       "Use it only when the CT volumes have not changed.")
        self.reuse_ts_check.setChecked(True)
        layout.addRow(self.reuse_ts_check)

        self.save_ts_check = qt.QCheckBox("Save TotalSegmentator chamber segmentation")
        self.save_ts_check.setChecked(True)
        layout.addRow(self.save_ts_check)

        self.run_radiomics_check = qt.QCheckBox("Extract radiomic features (SlicerRadiomics)")
        self.run_radiomics_check.setChecked(True)
        layout.addRow(self.run_radiomics_check)

        self.all_variants_check = qt.QCheckBox("Semi-automated mode: also save the other variants (auto, clicks only, cut only)")
        self.all_variants_check.setToolTip("For comparing the variants of the same case.")
        layout.addRow(self.all_variants_check)

        self.skip_done_check = qt.QCheckBox("Skip cases already completed in this mode (processing_log.csv)")
        layout.addRow(self.skip_done_check)

        self.ask_check = qt.QCheckBox("Ask what to do when a case fails (off = log it and continue unattended)")
        self.ask_check.setChecked(True)
        layout.addRow(self.ask_check)

        self.status_label = qt.QLabel("Select an input folder.")
        self.status_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        self.status_label.setWordWrap(True)
        layout.addRow(self.status_label)

        self.btn_mark = qt.QPushButton("Mark muscles (clicks / cut lines)")
        self.btn_mark.setStyleSheet("background-color: #2196F3; color: white; padding: 10px; font-weight: bold;")
        self.btn_mark.clicked.connect(lambda: self.open_marking())
        layout.addRow(self.btn_mark)

        self.btn_start = qt.QPushButton("Start batch")
        self.btn_start.setStyleSheet("background-color: #4CAF50; color: white; padding: 10px; font-weight: bold;")
        self.btn_start.clicked.connect(lambda: self.start_batch())
        layout.addRow(self.btn_start)

        self.btn_stop = qt.QPushButton("Stop after current case")
        self.btn_stop.setStyleSheet("background-color: #f44336; color: white; padding: 6px; font-weight: bold;")
        self.btn_stop.clicked.connect(lambda: self.stop_batch())
        self.btn_stop.setEnabled(False)
        layout.addRow(self.btn_stop)

        self._on_mode_changed()
        self.setLayout(layout)
        self.setWindowTitle("Papillary muscle segmentation and radiomics (APM / PPM / myocardium)")
        self.resize(680, 520)
        self.setWindowFlags(qt.Qt.WindowStaysOnTopHint)
        self.show()

    def _semi_automated(self):
        return self.mode_combo.currentIndex == 1

    def _on_mode_changed(self, *_):
        semi = self._semi_automated()
        self.btn_mark.setEnabled(semi)
        self.all_variants_check.setEnabled(semi)
        self.current_index = 0

    def open_marking(self):
        if not self.files:
            self._refresh_file_list()
        if not self.files:
            self.update_status("No CT volumes in the input folder.")
            return
        os.makedirs(self.output_dir_edit.currentPath, exist_ok=True)
        for w in (self.btn_mark, self.btn_start, self.mode_combo):
            w.setEnabled(False)
        self.marking_window = MarkingWindow(self.files, self.output_dir_edit.currentPath, self._marking_closed)

    def _marking_closed(self):
        self.marking_window = None
        for w in (self.btn_mark, self.btn_start, self.mode_combo):
            w.setEnabled(True)
        n = sum(_load_marks(self.output_dir_edit.currentPath, _case_id(f)) is not None for f in self.files)
        self.current_index = 0
        self.update_status(f"{n} of {len(self.files)} case(s) marked. Press 'Start batch' to compute the masks.")

    def _completed(self):
        # Time stamps of the (case_id, variant) pairs with status ok in the log
        log_path = os.path.join(self.output_dir_edit.currentPath, "processing_log.csv")
        if not os.path.isfile(log_path):
            return {}
        with open(log_path, newline="", encoding="utf-8") as fh:
            return {(r["case_id"], r.get("variant") or "auto"): r["timestamp"] for r in csv.DictReader(fh) if r["status"] == "ok"}

    def update_status(self, text):
        self.status_label.setText(text)
        slicer.app.processEvents()

    def _refresh_file_list(self, *_):
        input_dir = self.input_dir_edit.currentPath
        files = [f for f in glob.glob(os.path.join(input_dir, "*.nrrd")) if not f.endswith(".seg.nrrd")]

        def sort_key(path):
            numbers = re.findall(r"\d+", os.path.basename(path))
            return (int(numbers[0]) if numbers else 0, os.path.basename(path))

        self.files = sorted(files, key=sort_key)
        self.current_index = 0
        self.update_status(f"Found {len(self.files)} CT volume(s). Ready.")

    # batch control
    def _parse_bin_widths(self):
        values = [v.strip() for v in self.bin_widths_edit.text.split(",") if v.strip()]
        bin_widths = sorted({int(v) for v in values})
        if not bin_widths or any(b <= 0 for b in bin_widths):
            raise ValueError("Bin widths must be positive integers, e.g. '16' or '2,4,8,16,32'")
        return bin_widths

    def start_batch(self):
        if not self.files:
            self._refresh_file_list()
        if self.current_index >= len(self.files):
            self.update_status("No CT volumes left to process.")
            return
        if not _ensure_scikit_image():
            return
        for module_name in ("TotalSegmentator", "SlicerRadiomics"):
            if module_name == "SlicerRadiomics" and not self.run_radiomics_check.checked:
                continue
            if not hasattr(slicer.modules, module_name.lower()):
                self.update_status(f"ERROR: the {module_name} extension is not installed.")
                return
        if self.run_radiomics_check.checked:
            if not os.path.isfile(self.param_file_edit.currentPath):
                self.update_status("ERROR: PyRadiomics parameter file not found.")
                return
            try:
                self._parse_bin_widths()
            except ValueError as e:
                self.update_status(f"ERROR: {e}")
                return
        os.makedirs(self.output_dir_edit.currentPath, exist_ok=True)

        if self._semi_automated() and not any(
                _load_marks(self.output_dir_edit.currentPath, _case_id(f)) is not None for f in self.files):
            self.update_status("No marked cases in the output folder. Press 'Mark muscles' first.")
            return
        try:
            self.threshold_overrides.update(
                read_threshold_overrides(os.path.join(self.input_dir_edit.currentPath, "threshold_overrides.csv")))
        except (KeyError, ValueError, AttributeError) as e:
            self.update_status(f"ERROR: threshold_overrides.csv needs the columns case_id,max_hu ({e}).")
            return
        self.completed = self._completed() if self.skip_done_check.checked else {}

        self.is_running = True
        self.btn_mark.setEnabled(False)
        self.mode_combo.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.process_case()

    def stop_batch(self, message=None):
        self.is_running = False
        self.btn_stop.setEnabled(False)
        self.update_status(message or "Finishing the current case, then stopping.")

    def _batch_ended(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.mode_combo.setEnabled(True)
        self.btn_mark.setEnabled(self._semi_automated())

    def _next_case(self):
        self.current_index += 1
        if self.is_running:
            qt.QTimer.singleShot(500, self.process_case)
        else:
            self.update_status(f"Stopped. Next case would be file #{self.current_index + 1}.")
            self._batch_ended()

    def _fail_case(self, message):
        """Log a failed case and continue with the next one."""
        self._write_log_row(status=f"failed: {message}")
        self.update_status(f"{self.case_id}: FAILED - {message}")
        print(f"[papillary_segmentation] {self.case_id}: FAILED - {message}")
        self._next_case()

    # per case
    def process_case(self):
        if not self.is_running:
            self._batch_ended()
            self.update_status(f"Stopped. Next case would be file #{self.current_index + 1}.")
            return
        if self.current_index >= len(self.files):
            self.is_running = False
            self._batch_ended()
            self.btn_stop.setEnabled(False)
            self.update_status("All CT volumes processed.")
            return

        path = self.files[self.current_index]
        self.case_id = _case_id(path)
        self.case_t0 = time.time()
        self.split_result = None
        self.manual_correction = False
        self.variant = "auto"
        self.marks = None
        if self._semi_automated():
            try:
                self.marks = _load_marks(self.output_dir_edit.currentPath, self.case_id)
                if self.marks is None:      # not marked by the operator: nothing to compute, nothing to log
                    print(f"[papillary_segmentation] {self.case_id}: no marks, skipped")
                    self._next_case()
                    return
                self.variant = variant_from_marks(len(self.marks.get("clicks_ras_APM_PPM", [])),
                                                  len(self.marks.get("cut_lines_ras", [])))
            except (ValueError, AttributeError) as e:
                self._fail_case(f"marks file: {e}")
                return
        done_at = self.completed.get((self.case_id, self.variant))
        if done_at and (self.marks is None or self.marks.get("timestamp", "") <= done_at):   # marks edited later are recomputed
            self._next_case()
            return

        slicer.mrmlScene.Clear(0)
        # Segmentation runs on the native voxel grid; resampling to 0.75 mm is done by PyRadiomics at feature extraction
        try:
            self.volume = slicer.util.loadVolume(path)
        except Exception as e:
            self._fail_case(f"could not load volume: {e}")
            return

        # Step 1a: chamber localization
        self.update_status(f"{self.case_id}\nStep 1/3: TotalSegmentator ({TOTALSEGMENTATOR_TASK})")
        try:
            ts_path = os.path.join(self.output_dir_edit.currentPath, f"{self.case_id}_TotalSegmentator.seg.nrrd")
            ts_loaded = self.reuse_ts_check.checked and os.path.isfile(ts_path)
            if ts_loaded:
                self.ts_node = slicer.util.loadSegmentation(ts_path)
            else:
                import TotalSegmentator
                self.ts_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{self.case_id}_chambers")
                # Only 'task' is passed so that the call works with both the older (fast=) and the current (quality=) signature of the extension
                TotalSegmentator.TotalSegmentatorLogic().process(self.volume, self.ts_node, task=TOTALSEGMENTATOR_TASK)
        except Exception as e:
            self._fail_case(f"TotalSegmentator: {e}")
            return

        segmentation = self.ts_node.GetSegmentation()
        lv_id = _find_segment_id(segmentation, "left ventricle") or _find_segment_id(segmentation, "ventricle_left")
        rv_id = _find_segment_id(segmentation, "right ventricle") or _find_segment_id(segmentation, "ventricle_right")
        myo_id = _find_segment_id(segmentation, "myocardium")
        if not lv_id:
            self._fail_case("no left ventricle segment in TotalSegmentator output")
            return
        if not myo_id:
            self._fail_case("no myocardium segment in TotalSegmentator output")
            return

        self.lv_arr = slicer.util.arrayFromSegmentBinaryLabelmap(self.ts_node, lv_id, self.volume) > 0
        self.myo_arr = slicer.util.arrayFromSegmentBinaryLabelmap(self.ts_node, myo_id, self.volume) > 0
        self.rv_arr = (slicer.util.arrayFromSegmentBinaryLabelmap(self.ts_node, rv_id, self.volume) > 0) if rv_id else None
        if self.rv_arr is not None and not self.rv_arr.any():
            self.rv_arr = None

        if not self.lv_arr.any():
            self._fail_case("empty left ventricle in TotalSegmentator output")
            return

        if self.save_ts_check.checked and not ts_loaded:
            slicer.util.saveNode(self.ts_node, ts_path)

        self.run_split_step()

    def run_split_step(self):
        # Steps 1b-3: thresholding, APM/PPM separation, interactive recovery
        spacing = self.volume.GetSpacing()   # (x, y, z) in mm
        voxel_mm = spacing[0]                # in-plane spacing, as in the published analysis
        image = slicer.util.arrayFromVolume(self.volume)

        septal_vector = None
        if self.rv_arr is not None:
            septal_vector = (np.array(ndimage.center_of_mass(self.rv_arr))
                             - np.array(ndimage.center_of_mass(self.lv_arr)))

        clicks = cut_lines = None
        if self.marks is not None:
            clicks = [_ras_to_kji(self.volume, p) for p in self.marks.get("clicks_ras_APM_PPM", [])] or None
            cut_lines = [(_ras_to_kji(self.volume, a), _ras_to_kji(self.volume, b))
                         for a, b in self.marks.get("cut_lines_ras", [])] or None
        variants = (self.variant,)
        if self._semi_automated() and self.all_variants_check.checked:
            variants = available_variants(self.variant)

        def split_all(tissue, check_blood_pool=True):
            # All requested variants use the same tissue mask; returns [(variant, result or None, error)]
            out = []
            for variant in variants:
                self.update_status(f"{self.case_id}\nStep 2/3: papillary muscle separation ({variant})")
                try:
                    out.append((variant, split_papillary_muscles(
                        tissue, self.lv_arr, voxel_mm, septal_vector, check_blood_pool,
                        clicks=clicks if variant in ("clicks", "clicks_cut") else None,
                        cut_lines=cut_lines if variant in ("cut", "clicks_cut") else None), ""))
                except SplitError as e:
                    out.append((variant, None, str(e)))
                except Exception as e:
                    out.append((variant, None, f"unexpected error: {e}"))
            return out

        hu_max = self.threshold_overrides.get(self.case_id, self.hu_max_spin.value)
        while True:
            self.update_status(f"{self.case_id}\nStep 1/3: thresholding LV cavity to [{HU_MIN}, {hu_max}] HU")
            tissue = threshold_lv_tissue(image, self.lv_arr, HU_MIN, hu_max)
            results = split_all(tissue)
            # Only a failure of the requested variant needs a decision; failed comparison variants are just logged
            if results[0][1] is not None or not self.ask_check.checked:
                break
            action = self._ask_on_failure(results[0][2], hu_max)
            if action == "retry":
                hu_max = self.threshold_overrides[self.case_id]
                continue
            if action == "manual":
                results = split_all(self._manual_correction(tissue), check_blood_pool=False)
                self.manual_correction = True
                break
            if action == "skip":
                self._fail_case("skipped by user")
                return
            self.stop_batch(f"Batch aborted at {self.case_id}.")
            self._batch_ended()
            return

        for _, result, _ in results:
            if result is not None:
                result["upper_threshold_HU"] = hu_max
                result["voxel_spacing_mm"] = "x".join(f"{v:.3f}" for v in spacing)
        slicer.mrmlScene.RemoveNode(self.ts_node)
        self.ts_node = None
        self.variant_queue = results
        self._next_variant()

    def _next_variant(self):
        # Save, extract features and log the variants of the current case one after another
        while self.variant_queue:
            self.variant, self.split_result, error = self.variant_queue.pop(0)
            if self.split_result is not None:
                try:
                    self.build_segmentation_node()
                except Exception as e:
                    self._fail_variant(f"saving segmentation: {e}")
                return
            self._write_log_row(status=f"failed: {error}")
            print(f"[papillary_segmentation] {self.case_id} ({self.variant}): FAILED - {error}")
        self._next_case()

    def _fail_variant(self, message):
        self._write_log_row(status=f"failed: {message}")
        print(f"[papillary_segmentation] {self.case_id} ({self.variant}): FAILED - {message}")
        self._next_variant()

    def _output_stem(self):
        # The automated result keeps the file names of version 1.0.0; the other variants carry the variant name
        return self.case_id if self.variant == "auto" else f"{self.case_id}_{self.variant}"

    def _ask_on_failure(self, error_msg, hu_max):
        msg = qt.QMessageBox()
        msg.setIcon(qt.QMessageBox.Warning)
        msg.setWindowTitle(f"APM/PPM separation failed: {self.case_id}")
        msg.setText(f"{error_msg}\n\nCurrent upper HU threshold: {hu_max} HU\n\nWhat would you like to do?")
        btn_retry = msg.addButton("Retry with another HU threshold", qt.QMessageBox.ActionRole)
        btn_manual = msg.addButton("Correct manually in Segment Editor", qt.QMessageBox.ActionRole)
        btn_skip = msg.addButton("Skip this case", qt.QMessageBox.ActionRole)
        msg.addButton("Abort batch", qt.QMessageBox.RejectRole)
        msg.exec_()
        clicked = msg.clickedButton()
        if clicked == btn_retry:
            dlg = qt.QInputDialog()
            dlg.setWindowTitle("New upper HU threshold")
            dlg.setLabelText("Upper bound of the tissue window (a lower value removes more\n"
                             "weakly enhanced blood from the LV cavity):")
            dlg.setInputMode(qt.QInputDialog.IntInput)
            dlg.setIntRange(HU_MIN, 1000)
            dlg.setIntStep(1)
            dlg.setIntValue(max(HU_MIN, hu_max - 20))
            if dlg.exec_() == qt.QDialog.Accepted:
                self.threshold_overrides[self.case_id] = dlg.intValue()
                return "retry"
            return "abort"
        if clicked == btn_manual:
            return "manual"
        if clicked == btn_skip:
            return "skip"
        return "abort"

    def _manual_correction(self, tissue):
        # Let the user edit the thresholded tissue mask in Segment Editor
        work_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{self.case_id}_manual")
        work_node.SetReferenceImageGeometryParameterFromVolumeNode(self.volume)
        seg_id = work_node.GetSegmentation().AddEmptySegment("", "LV_tissue")
        slicer.util.updateSegmentBinaryLabelmapFromArray(tissue.astype(np.uint8), work_node, seg_id, self.volume)

        slicer.util.selectModule("SegmentEditor")
        editor = slicer.modules.segmenteditor.widgetRepresentation().self().editor
        editor.setMRMLScene(slicer.mrmlScene)
        editor.setSegmentationNode(work_node)
        editor.setSourceVolumeNode(self.volume)
        editor.setCurrentSegmentID(seg_id)

        msg = qt.QMessageBox()
        msg.setWindowTitle("Manual correction")
        msg.setText(f"Edit the segment 'LV_tissue' of case {self.case_id} with the Threshold / Paint / "
                    "Scissors / Islands tools in the Segment Editor (main window).\n\n"
                    "Click OK to resume the automatic APM/PPM separation on the corrected mask.")
        msg.setStandardButtons(qt.QMessageBox.Ok)
        msg.exec_()

        corrected = slicer.util.arrayFromSegmentBinaryLabelmap(work_node, seg_id, self.volume) > 0
        slicer.mrmlScene.RemoveNode(work_node)
        return corrected & self.lv_arr

    def build_segmentation_node(self):
        # Assemble APM, PPM and myocardium (minus papillary muscles) segments
        apm, ppm = self.split_result["apm"], self.split_result["ppm"]
        myo = self.myo_arr & ~apm & ~ppm   # TotalSegmentator labels are disjoint; explicit for safety

        voxel_ml = float(np.prod(self.volume.GetSpacing())) / 1000.0
        self.split_result["apm_volume_ml"] = apm.sum() * voxel_ml
        self.split_result["ppm_volume_ml"] = ppm.sum() * voxel_ml
        self.split_result["myocardium_volume_ml"] = myo.sum() * voxel_ml

        self.seg_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", self._output_stem())
        self.seg_node.SetReferenceImageGeometryParameterFromVolumeNode(self.volume)
        segmentation = self.seg_node.GetSegmentation()
        for key, mask in (("apm", apm), ("ppm", ppm), ("myo", myo)):
            seg_id = segmentation.AddEmptySegment("", SEGMENT_NAMES[key])
            segmentation.GetSegment(seg_id).SetColor(*SEGMENT_COLORS[key])
            slicer.util.updateSegmentBinaryLabelmapFromArray(mask.astype(np.uint8), self.seg_node, seg_id, self.volume)

        slicer.util.saveNode(self.seg_node, os.path.join(self.output_dir_edit.currentPath,
                                                         f"{self._output_stem()}_segmentation.seg.nrrd"))

        if self.run_radiomics_check.checked:
            self.start_radiomics()
        else:
            self.finish_case()

    # radiomics
    def start_radiomics(self):
        base = self.param_file_edit.currentPath
        self.radiomics_jobs = []
        try:
            for bw in self._parse_bin_widths():
                param_path = _parameter_file_for_bin_width(base, bw, self.temp_dir)
                out_path = os.path.join(self.output_dir_edit.currentPath, f"{self._output_stem()}_radiomics_bw{bw}.tsv")
                self.radiomics_jobs.append((bw, param_path, out_path))
        except Exception as e:
            self._fail_variant(f"radiomics parameter file: {e}")
            return
        self._run_next_radiomics_job()

    def _run_next_radiomics_job(self):
        if not self.radiomics_jobs:
            self.finish_case()
            return
        bw, param_path, out_path = self.radiomics_jobs[0]
        self.update_status(f"{self.case_id} ({self.variant})\nStep 3/3: radiomics (bin width {bw} HU), "
                           f"{len(self.radiomics_jobs)} job(s) left")
        try:
            import SlicerRadiomics
            self.radiomics_logic = SlicerRadiomics.SlicerRadiomicsLogic()
            self.radiomics_table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode",
                                                                      f"{self._output_stem()}_radiomics_bw{bw}")
            self.radiomics_logic.runCLIWithParameterFile(self.volume, self.seg_node, self.radiomics_table,
                                                         param_path, self._on_radiomics_job_finished)
        except Exception as e:
            self._fail_variant(f"radiomics: {e}")

    def _on_radiomics_job_finished(self):
        bw, param_path, out_path = self.radiomics_jobs.pop(0)
        slicer.util.saveNode(self.radiomics_table, out_path)
        slicer.mrmlScene.RemoveNode(self.radiomics_table)
        self.radiomics_table = None
        self._run_next_radiomics_job()

    # finalize
    def _write_log_row(self, status="ok"):
        log_path = os.path.join(self.output_dir_edit.currentPath, "processing_log.csv")
        if os.path.isfile(log_path):
            # A log written by another version has other columns: keep it under a new name
            with open(log_path, newline="", encoding="utf-8") as fh:
                header = next(csv.reader(fh), [])
            if header != LOG_COLUMNS:
                os.replace(log_path, log_path[:-len(".csv")] + time.strftime("_older_%Y%m%d_%H%M%S.csv"))
        r = self.split_result or {}
        row = {
            "case_id": self.case_id,
            "variant": self.variant,
            "status": status,
            "qc_flag": r.get("qc_flag", ""),
            "voxel_spacing_mm": r.get("voxel_spacing_mm", ""),
            "upper_threshold_HU": r.get("upper_threshold_HU", self.threshold_overrides.get(self.case_id, self.hu_max_spin.value)),
            "manual_correction": self.manual_correction,
            "tissue_fraction_of_lv": r.get("tissue_fraction_of_lv", ""),
            "split_method": r.get("split_method", ""),
            "opening_radius_mm": r.get("opening_radius_mm", ""),
            "labelling_method": r.get("labelling_method", ""),
            "apm_angle_to_septum_deg": r.get("apm_angle_to_septum_deg", ""),
            "ppm_angle_to_septum_deg": r.get("ppm_angle_to_septum_deg", ""),
            "septal_rule_agrees": r.get("septal_rule_agrees", ""),
            "click_snap_apm_mm": r.get("click_snap_apm_mm", ""),
            "click_snap_ppm_mm": r.get("click_snap_ppm_mm", ""),
            "n_cut_lines": r.get("n_cut_lines", ""),
            "cut_voxels": r.get("cut_voxels", ""),
            "apm_volume_ml": r.get("apm_volume_ml", ""),
            "ppm_volume_ml": r.get("ppm_volume_ml", ""),
            "myocardium_volume_ml": r.get("myocardium_volume_ml", ""),
            "bin_widths_HU": self.bin_widths_edit.text if self.run_radiomics_check.checked else "",
            "processing_time_s": round(time.time() - self.case_t0, 1) if self.case_t0 else "",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script_version": __version__,
        }
        write_header = not os.path.isfile(log_path)
        with open(log_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def finish_case(self):
        self._write_log_row(status="ok")
        if self.seg_node is not None:
            slicer.mrmlScene.RemoveNode(self.seg_node)
            self.seg_node = None
        self.update_status(f"{self.case_id} ({self.variant}): done ({self.split_result['split_method']}, "
                           f"{self.split_result['labelling_method']}).")
        self._next_variant()

    def closeEvent(self, event):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        event.accept()


if slicer is not None:
    slicer.modules.papillary_segmentation_widget = PapillaryMuscleSegmentationWidget()