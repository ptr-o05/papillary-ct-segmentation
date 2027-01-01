# Changelog

## 1.1.0

Added

* Semi-automated mode. The user chooses the mode in the window: fully automated or semi-automated. In the semi-automated mode an operator marks each case with two clicks (APM, PPM), with cut lines, or with both, and the masks are then computed in a batch.
* Operator marks are saved to `<id>_inputs.json`, so the masks can be recomputed without the operator.
* Option to save all segmentation variants (`auto`, `clicks`, `cut`, `clicks_cut`) of a case.
* Per-case upper HU thresholds from an optional `threshold_overrides.csv`.
* Reuse of saved chamber segmentations, skipping of completed cases, and an unattended mode without dialogs.
* `processing_log.csv`: variant, QC flag, click and cut-line details, script version. A log written by version 1.0.0 is kept under a new name.

Unchanged

* The automated algorithm, its parameters, and the names of its output files.

Fixed

* A CT volume that cannot be loaded is logged as failed and no longer stops the batch.

## 1.0.0

* First release: fully automated segmentation and PyRadiomics feature extraction.
