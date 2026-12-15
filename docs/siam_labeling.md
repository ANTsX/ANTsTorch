# SIAM whole-head segmentation and Socrates bridge

`antstorch.siam_labeling` runs the **original SIAM v0.3 model** (`model="v0.3"`)
through ANTsTorch's native pure-PyTorch SIAM engine (`antstorch.siam`), and also
loads custom distilled student bundles via `model_folder`. It uses PyTorch
checkpoints directly without requiring `nnunetv2`, `dynamic_network_architectures`,
`nibabel`, or `filelock`.

```python
import antstorch
import ants

image = ants.image_read("head.nii.gz")
result = antstorch.siam_labeling(image, device="cuda", verbose=True)
ants.image_write(result["segmentation_image"], "siam_labels.nii.gz")
```

Omit `device` to use the ANTsTorch session default (CUDA, MPS, or CPU).
All sliding-window convolutions (`channels_last_3d` 3-D layout), Gaussian importance
accumulation, Z-score normalization, fold ensembling, and 3-D resampling (with
C++/OpenMP `antstorch._C` cubic B-spline IIR prefiltering on CPU) execute directly
on the target PyTorch `device`. Loaded fold models and 3-D Gaussian importance
windows are cached in an in-memory LRU cache across repeated calls; call
`antstorch.clear_siam_cache()` to release cached weights explicitly.

Supply the whole image with correct spacing, origin, and direction. Do not
apply the HCP registration, skull stripping, N4 correction, or fixed-size
crop used by the ANTsPyNet approximation. The native engine applies an exact
polar-decomposition RAS canonical orientation and SimpleITK `(C, Z, Y, X)`
array conventions, followed by the published plans (0.75 mm spacing, Z-score
normalization, and `256 × 256 × 192` sliding windows). Gaussian weighting, a
0.5 window step, all published folds, and disabled test-time mirroring match
SIAM's default inference. Outputs are restored to the input geometry.

For `model="v0.3"` (default), the first call downloads the 2.68 GB inference-only
archive from [Figshare](https://ndownloader.figshare.com/files/71795392) via
`antstorch.get_antstorch_data("siamV03")`, verifies its SHA-256 and archive MD5,
and installs under `siam/v0.3/` in the ANTsTorch cache (`~/.antstorch`).

## High-speed inference options and distillation

Several built-in options trade strict parity with SIAM's 5-fold uncropped
default for substantial wall-clock and memory speedups:

- `fast=True` enables the high-speed preset: defaults `number_of_folds=1`
  (unless explicitly passed), `tile_step_size=0.75`, `crop_foreground=True`,
  dynamic `(64, 64, 32)` stride-aligned tile shrinking (so cropped heads smaller
  than `256 × 256 × 192` evaluate in a single tight stride-aligned tile without
  padding up to the full patch size), and auto-selects `voxel_size=0.75` when
  all three native spacings lie in `[0.65, 1.05] mm`.
- `crop_foreground=True` detects the head bounding box in `< 5 ms` with a
  physical `crop_margin_mm=16.0` safety halo before resampling and tiling,
  preserving global nonzero Z-score normalization while assigning background
  class `0` (and probability `1.0` for class `0`) outside the halo.
- `probability_labels=(1, 2, 3, 4, 13, 14, 17)` computes exact 18-class slabbed
  softmax posteriors on device while allocating and returning only the requested
  channels in `result["selected_probability_images"]` (and `probability_images`
  when `return_probability_images=True`).
- `tile_step_size` adjusts the sliding-window step fraction in `(0, 1]`
  (default `0.5`, or `0.75` under `fast=True`).
- `precision="auto"` caches `fp16` model weights with `fp16` autocast and `fp16`
  logit accumulation on CUDA and MPS (`fp32` on CPU); explicit `"fp32"`, `"fp16"`,
  and `"bf16"` (including CPU `bfloat16`) are also supported.
- `voxel_size=0.75` overrides the effective isotropic spacing passed to the
  network without resampling the grid, matching `siam-pred -voxelsize 0.75`.
- `number_of_folds=n` ensembles only the first `n` checkpoints.
- `antstorch.siam.distill_siam_student(...)` distills the 5-fold teacher
  ensemble into a single-pass (`width_multiplier=1.0`) or slim
  (`width_multiplier=0.75`) student using structured top-`k` L2 teacher channel
  projection, temperature-scaled KL + active-class soft Dice loss, and cosine LR
  annealing, exported in standard SIAM `plans.json` + `fold_0/checkpoint_final.pth`
  format.

## Dura-stripped brain mask and 6-tissue priors for `atropos_socrates`

`antstorch.siam_brain_and_priors` converts SIAM's 18-class posteriors into a
dura/vessel/skull-stripped intracranial `brain_mask` and 6 normalized spatial
priors (`[CSF, GM, WM, DeepGM, BrainStem, CerebellarGM]`) ready for partial-volume
tissue segmentation with `antstorch.atropos_socrates`:

```python
bridge = antstorch.siam_brain_and_priors(image, fast=True)
seg = antstorch.atropos_socrates(
    image,
    mask=bridge["brain_mask"],
    priors=bridge["priors"],
    partial_volume_pairs=((1, 2), (2, 3)),
)
```

- Dura (`13`), vascular sinuses/vessels (`14`), skull (`15`), and head (`16`)
  are excluded from `brain_mask`, while internal ventricular and lesion cavities
  are retained via 3-D hole filling. Residual boundary meningeal/background
  probability is routed into exterior CSF (`priors[0]`) for accurate outer pial
  `(CSF, GM)` partial-volume modeling.
- White-matter hyperintensities and T1 hypointensities (`Anomalies`, label `17`)
  are routed into inner-WM support (`priors[2]`) when `anomaly_to_wm=True`
  (default), preventing cortical GM prior contamination.

## Output format

`siam_labeling` returns a dictionary containing:

- `segmentation_image`: an `ANTsImage` with integer-valued labels (`0`–`17`).
- `probability_images`: with `return_probability_images=True`, 18 `ANTsImage`
  maps ordered by label value (or ordered by `probability_labels` if provided).
- `selected_probability_images`: when `probability_labels` is provided, a
  `{label_int: ANTsImage}` mapping for the requested classes.
- `labels`: the names and values from `dataset.json` (background, GM, WM, CSF,
  ventricular CSF, cerebellar GM, thalamus, pallidum, putamen, caudate,
  accumbens, amygdala, hippocampus, dura, vessels, skull, head, and anomalies).

## Validation

Run the native architecture, RAS geometry, C++ B-spline prefilter, resampling,
foreground-cropping, Socrates bridge, cache, and distillation tests with:

```bash
ANTSX_DEVICE=cpu python -m pytest -q tests/utilities/test_siam_labeling.py tests/pipelines/test_siam_labeling.py tests/siam/test_siam_native.py
```

The source [SIAM repository](https://github.com/romainVala/SIAM) is licensed
under Apache 2.0. The published model weights are CC BY 4.0. Cite the
[SIAM paper](https://arxiv.org/abs/2605.02737) and the
[model record](https://doi.org/10.5281/zenodo.17733431) when using these models.
