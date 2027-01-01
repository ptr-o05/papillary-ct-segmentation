# papillary-ct-segmentation

**Automated and semi-automated CT segmentation and phenotyping of the left ventricular papillary muscles**

3D segmentation of the left ventricular papillary muscles (anterolateral, **APM**;
posteromedial, **PPM**) and of the left ventricular myocardium on
contrast-enhanced cardiac CT, followed by PyRadiomics feature extraction.
Implemented as a batch script for [3D Slicer](https://www.slicer.org/).

Two modes are available and are chosen in the window of the script:

* **Fully automated**: no user input.
* **Semi-automated**: an operator marks each case with two clicks (APM, PPM),
  with cut lines, or with both. The same algorithm then computes the masks.

Author of the code: Piotr Olbryś. The accompanying article is in submission.

The segmentation is rule based. Apart from the localization of the cardiac
chambers, which uses the open-source TotalSegmentator model, no model was
trained for this task; the papillary muscles are isolated by deterministic
morphological image processing. Any other method that yields a left
ventricular cavity mask that still contains the papillary muscles and
trabeculae can replace the localization step.

---

## Pipeline

| Step | Operation | Key parameters |
|---|---|---|
| 0 | Segmentation is performed on the native voxel grid of the CT (no resampling) | — |
| 1 | Chamber localization with TotalSegmentator (`heartchambers_highres`); intensity window applied inside the LV cavity mask to remove contrast-enhanced blood pool while keeping fatty and lean tissue | −190 … +242 HU (upper bound adjustable per case) |
| 2 | Multi-scale morphological opening of the thresholded LV tissue with a spherical structuring element; connected components scored by *volume × compactness × cavity depth*; the two best components that are angularly and spatially separated are the papillary cores. The scan stops at the largest radius that yields two cores (least aggressive erosion). | radius 3.5 → 1.0 mm, step 0.5 mm; min. core volume 0.10 mL; ≥ 45° about the LV centroid; ≥ 12 mm apart |
| 3 | Re-growth of the cores to the full thresholded tissue mask by a seeded watershed (discarded components enter as a third "debris" label); light clean-up (2-iteration erosion → largest component → 2-iteration dilation ∩ mask); anatomical labelling by the angle between each muscle's centroid vector and the LV→RV (septal) direction: the angularly farther muscle is the APM, the closer one the PPM. The LV myocardium minus both papillary masks is kept as a third region. | — |
| 4 | PyRadiomics feature extraction (SlicerRadiomics) for APM, PPM and myocardium: image and masks resampled to 0.75 mm isotropic (B-spline for the image), re-segmentation to −190 … +242 HU; first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM (shape is computed but was not analysed in the paper); optional sweep over several fixed bin widths | `params/pm_radiomics_bin16.yaml`; bin width 16 HU by default, adjustable |

Millimetre parameters of Steps 2–3 are converted to voxels with the in-plane voxel spacing, and the
morphological operations use structuring elements that are isotropic in voxel units. This is exactly how
the masks of the published analysis were produced. On scans whose slice spacing differs from the in-plane
spacing, the effective size of these parameters along the scanner z axis scales with the slice spacing
(e.g. 0.43 mm in-plane / 0.20 mm slices: a 3.5 mm opening radius corresponds to about 1.6 mm along z).

### Semi-automated mode

The marks change only how the two muscles are found and named. The threshold,
regrowth, clean-up and feature extraction are the same as in the automated mode.

| Marks | Variant | Effect |
|---|---|---|
| none | `auto` | the automated result is accepted |
| two clicks | `clicks` | The cores are the opened components under the clicks (a click may lie up to 5 mm from the component). The first click names the APM, the second the PPM. If the clicks never fall into two separate components, balls of 3 mm radius at the clicks seed a watershed on the distance transform (`split_method = click_seeds_fallback`). |
| cut line(s) | `cut` | A tube of 1.5 mm radius along each line is removed from the tissue before the cores are found automatically, and is given back to the adjacent region after the split (before the clean-up). |
| both | `clicks_cut` | both of the above |

Typical uses: clicks when the automated mode swapped the two muscles or chose a
wrong structure; a cut line when a muscle is fused with trabeculae or with the
other muscle. The marks do not limit regrowth, so a muscle that is broadly
connected to dense trabeculae may still need editing in the Segment Editor.

Fallbacks of the automated mode, both recorded per case in `processing_log.csv`:

* If no opening radius isolates two admissible cores, the muscles are split by
  a seeded watershed on the negative distance transform of the tissue mask
  (`split_method = distance_peaks_fallback`).
* If TotalSegmentator returns no right ventricle, APM/PPM are assigned by the
  anterior–posterior image axis (`labelling_method = image_axis_fallback`).
  This fallback is orientation dependent; check such cases visually.

If more than 70 % of the LV cavity survives the intensity window, residual
contrast-enhanced blood is assumed and the script asks whether to lower the
upper HU threshold, to correct the tissue mask manually in the Segment Editor,
to skip the case, or to abort the batch. With *Ask what to do when a case fails*
switched off, the failure is only logged and the batch continues.

---

## Requirements

* 3D Slicer 5.x (the study used 5.12.3) with the extensions
  **TotalSegmentator** and **SlicerRadiomics** installed from the Extensions Manager.
* The TotalSegmentator task `heartchambers_highres` requires a free
  non-commercial licence key from the TotalSegmentator authors
  (see the TotalSegmentator module in Slicer → *Set license*). Without it the
  chamber localization step fails.
* Python packages inside Slicer: `numpy` and `scipy` are bundled;
  `scikit-image` is not — the script offers to install it on first start
  (`slicer.util.pip_install("scikit-image")`).
* A CUDA GPU is strongly recommended for TotalSegmentator; CPU execution works
  but takes several minutes per case.

## Usage

1. Export each CT study as a single `.nrrd` volume (Hounsfield units, contrast-enhanced, e.g. via Slicer's DICOM module) into one input folder.
2. In Slicer's Python console:

   ```python
   p = r"/path/to/papillary_segmentation.py"
   exec(open(p).read(), {"__file__": p, "__name__": "__main__"})
   ```

   or start Slicer with `Slicer --python-script /path/to/papillary_segmentation.py`.
3. In the window that opens, set
   * **Segmentation mode** – fully automated or semi-automated,
   * **Input folder** – the `.nrrd` volumes (files ending in `.seg.nrrd` are ignored; cases are processed in the numeric order of the first number in the file name),
   * **Output folder**,
   * **PyRadiomics parameter file** – defaults to `params/pm_radiomics_bin16.yaml`,
   * **Bin widths (HU)** – one or more comma-separated values, e.g. `16` (used in the main analysis of the paper) or `2,4,8,16,32`; each value overrides `binWidth` in the parameter file and gives its own output file. All other radiomic settings can be changed in the parameter file,
   * **Upper HU threshold** – default 242 HU. For single cases it can be set in an optional file `threshold_overrides.csv` in the input folder, with the columns `case_id,max_hu`,
   * the options below these fields (reuse or save chamber segmentations, extract features, save all variants, skip completed cases, ask on failure).
4. Semi-automated mode only: press **Mark muscles**. For each CT place the APM click and then the PPM click in the thick belly of the muscle, add cut lines where needed, and press **Save and next**. Nothing is computed at this stage, so all cases can be marked in one session. **Back** reopens a case with its saved marks.
5. Press **Start batch**. In the semi-automated mode only marked cases are processed. **Stop after current case** interrupts the loop cleanly; the batch can be resumed later.

## Outputs (per case `<id>`)

| File | Content |
|---|---|
| `<id>_segmentation.seg.nrrd` | Automated mode: segments `APM`, `PPM`, `Myocardium` on the native CT grid |
| `<id>_<variant>_segmentation.seg.nrrd` | Semi-automated mode: the same segments; variant = `clicks`, `cut` or `clicks_cut` |
| `<id>_radiomics_bw<B>.tsv`, `<id>_<variant>_radiomics_bw<B>.tsv` | PyRadiomics features, one column per segment, one file per bin width *B* |
| `<id>_inputs.json` | Semi-automated mode: clicks and cut lines in RAS millimetres. With this file the masks can be recomputed without the operator |
| `<id>_TotalSegmentator.seg.nrrd` | (optional) raw chamber segmentation, reused in later runs |
| `processing_log.csv` | One row per case and variant: status, QC flag, voxel spacing, upper HU threshold used, manual correction flag, thresholded-tissue fraction of the LV, split method, opening radius, labelling method, APM/PPM angle to the septal vector, agreement of the clicks with the septal rule, click and cut-line details, volumes, bin widths, processing time, script version |

A case marked without clicks and lines is saved under the file names of the
automated mode. `qc_flag = check` marks cases to review: one muscle is smaller
than a quarter of the other, or the operator's APM/PPM labels disagree with the
septal rule.

The log is the provenance record for a batch; report the number of cases that
needed a threshold change, manual correction, or either fallback.

## Reproducing the analysis of the paper

* The main analyses used the semi-automated masks (`clicks_cut`). The fully
  automated masks were used to evaluate the automation and to repeat the main
  associations.
* Bin width 16 HU.
* This repository covers segmentation and feature extraction. Feature-stability
  testing, feature selection and statistical analysis are not included.
* The upper threshold was 242 HU. In scans with weak contrast it was lowered in
  steps of 16 HU until the thresholded tissue filled no more than 30 % of the LV
  cavity.
* The paper analysed first-order and texture features; shape features are in
  the TSV files but were excluded from every analysis (they are functions of
  the segmentation geometry, not of tissue).
* Radiomic values depend on the exact PyRadiomics version shipped with the
  SlicerRadiomics extension; the version used is printed in the Slicer Python
  console (`import radiomics; radiomics.__version__`).

## Structure of the code

`papillary_segmentation.py` has two parts:

* **Core algorithm** (top of the file, up to the `---- 3D Slicer` marker):
  pure NumPy / SciPy / scikit-image functions —
  `threshold_lv_tissue`, `find_papillary_cores`, `regrow_cores`,
  `split_by_distance_peaks`, `remove_trabecular_bridges`, `classify_apm_ppm`
  the semi-automated `find_cores_from_clicks`, `split_by_click_seeds`,
  `cut_line_mask`, and the end-to-end `split_papillary_muscles`. Importable
  without Slicer.
* **Slicer application**: GUI, marking window, TotalSegmentator call, interactive
  failure handling, segmentation export, SlicerRadiomics job queue, logging.

All numeric parameters are module-level constants at the top of the file.

## Tests

```bash
pip install numpy scipy scikit-image pytest
python -m pytest tests/
```

The tests build a synthetic LV phantom (ellipsoidal cavity, two papillary
muscles, random trabeculae, a right ventricle) and check that both muscles are
recovered (Dice > 0.9 against the phantom), labelled consistently with the
septal direction, that the fallbacks run, that residual blood pool is
detected, and that clicks and cut lines work as described above. The Slicer
window itself is not covered by the tests.

## Limitations

* Designed for contrast-enhanced CT in which the blood pool is brighter than
  +242 HU; poorly enhanced studies need a lower upper threshold.
* Assumes two papillary muscle groups; accessory heads are merged into the
  nearest group.
* Chamber localization quality is that of TotalSegmentator; failures there
  propagate.

## Citation

See `CITATION.cff`. The reference of the article will be added on publication. Please also cite 3D Slicer, TotalSegmentator and
PyRadiomics, on which this script depends.

## Licence

MIT — see `LICENSE`. TotalSegmentator's `heartchambers_highres` weights are
subject to their own (non-commercial) licence.