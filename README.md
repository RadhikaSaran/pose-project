# 6-DoF Object Pose Estimation for Robotic Grasping

A re-implementation of the geometric half of **PVNet** (Peng et al., CVPR 2019): RANSAC keypoint voting,
keypoint uncertainty, and Perspective-n-Point. It is evaluated on the LINEMOD *cat* against the published
PVNet and FoundationPose results, and extended with an error analysis and a grasp-level evaluation for an
SO-101 parallel-jaw gripper.

The network (the PVNet ResNet-18 encoder-decoder and its released *cat* checkpoint) is used without
modification. All stages after the network output are implemented in this repository.

## Results (LINEMOD cat, all 1002 standard test images)

| | ADD-0.1d | 2D projection | Rot. median | Trans. median |
|---|---|---|---|---|
| This work (fine-tuned on 177 real images) | 55.3% | 99.8% | 1.51° | 1.37 cm |
| This work + scale calibration (17 held-out training images) | **85.5%** | 99.8% | 1.51° | 0.67 cm |
| PVNet paper (real + 20k synthetic images) | 79.3% | 99.3% | | |
| FoundationPose paper (RGB-D) | 100.0% | | | |

- Keypoints lie within 1.3 px of the ground truth. 94% of the translation error lies along the viewing ray and
  is caused by a systematic scale bias of about 1.6%. Measuring the bias on 17 held-out training images (-1.31%)
  and dividing it out raises ADD-0.1d to 85.5%, above the published PVNet result.
- With the SO-101 gripper (150 mm opening), 99.9% of the estimated poses would produce a successful grasp,
  including 447 of the 448 poses rejected by ADD-0.1d.

## Process

The final results were reached in several stages. Each stage began with a result below expectation and
proceeded through diagnosis to a correction. Accuracy is reported as ADD-0.1d and 2D projection on the
LINEMOD cat.

| Stage | ADD-0.1d | 2D proj. | Test images |
|---|---|---|---|
| 1. Released demonstration checkpoint, voting without filter | 10% | 20% | 20 (pilot) |
| 2. + false-region filter | 30% | 76.5% | 200 |
| 3. + fine-tuning on 177 real training images | 55.3% | 99.8% | 1002 |
| 4. + scale calibration from 17 held-out training images | **85.5%** | **99.8%** | 1002 |
| PVNet paper, for reference | 79.3% | 99.3% | 1002 |

**1. Refinement bias in voting.** On synthetic data with known pose and noisy directions, the voted keypoints
were displaced by about 1% toward the object, producing a depth error of about 1 cm. In unweighted least squares,
pixels far from a keypoint dominate, because a fixed angular error produces a larger perpendicular error at
greater distance. Weighting each pixel by the inverse of its distance and iterating reduced the synthetic
translation error from 0.95 cm to 0.08 cm. Comparing squared cosines instead of computing square roots reduced
the voting time from 2.8 s to 0.34 s per image.

**2. Compatibility of the original code.** The original PVNet code no longer runs with current software: it
imports a module removed from recent Python versions, its CUDA voting extension does not compile, and recent
PyTorch versions changed checkpoint loading. Only the network definition and weights are therefore loaded
(`scripts/export_pvnet_outputs.py`), and all subsequent stages are implemented in this repository.

**3. Accuracy of the released checkpoint (stage 1).** The predicted mask overlapped the true mask by only about
20%, and spurious object regions appeared in the background. Possible errors in the pipeline were excluded first:
color channel order, input normalization, BatchNorm mode and keypoint definitions all matched the original code.
The download links for the models used in the paper are no longer available, and the only remaining cat model
is a 2019 demonstration checkpoint.

**4. False-region filter (stage 2).** The spurious regions also vote and displace the keypoints. Pixels of the
true object agree on the keypoint locations, whereas pixels of a spurious region do not, so only the connected
region with consistent directions is retained. On the pilot images, 2D-projection accuracy increased from 20%
to 70%.

**5. Fine-tuning (stage 3).** A first fine-tuning attempt degraded the model, because the BatchNorm layers
re-estimated their statistics from small single-object batches. With these statistics frozen, training on the
177 real images (no synthetic data; test images not used) required about 40 minutes on a Colab T4 GPU and
increased the mask IoU from 0.81 to 0.95. The false-region filter then had no further effect.

**6. Ablation result and error decomposition.** In the ablations, the unweighted refinement from stage 1
outperformed the weighted refinement (75.5% versus 57.5% ADD-0.1d). Each translation error was then decomposed
into a depth component and a sideways component (`scripts/analyze_errors.py`). The sideways error was about 1 mm.
The depth error was systematic: the fine-tuned network spreads the keypoints about 1.6% too far apart, so the
object is estimated 1.6% too close. The unweighted refinement scored higher only because its own contracting
bias offset about half of this expansion.

**7. Scale calibration (stage 4).** A constant scale error can be measured and divided out. To keep the test set
independent, the bias was measured on the 17 training images held out during fine-tuning (-1.31%) and applied
to every test pose (`scripts/calibrate_scale.py`). ADD-0.1d increased from 55.3% to 85.5%, above the published
PVNet result.

**8. Approaches without improvement.** The uncertainty-weighted PnP of the original paper scored slightly lower
(50.7% versus 55.3%), since it down-weights randomly scattered keypoints, whereas the dominant error was
systematic. FoundationPose was not re-run, as it requires a large GPU and a Docker environment; its published
LINEMOD result is used instead, as agreed with the course staff.

**9. Research question.** With the 150 mm SO-101 gripper, ADD-0.1d does not predict grasp success: 447 of the
448 poses rejected by ADD-0.1d would still produce a successful grasp (`scripts/grasp_demo.py`,
`scripts/analyze_errors.py`).

## Reproduce everything: one Colab notebook (~1.5 h, free T4 GPU)

1. Open [`notebooks/PVNet_Colab.ipynb`](notebooks/PVNet_Colab.ipynb) in Google Colab
   (File → Upload notebook, or open it from GitHub inside Colab).
2. Runtime → Change runtime type → **T4 GPU**.
3. Run the cells top to bottom. The notebook:
   - writes this project's code into `/content/pose-project`, clones PVNet's network code, and runs the unit test;
   - downloads LINEMOD, the LINEMOD depth images, and the released PVNet *cat* checkpoint from the official
     PVNet Google Drive, keeping only the cat (stored in Google Drive so that it is downloaded once);
   - checks the data (ground-truth overlays, depth vs. pose);
   - fine-tunes the checkpoint on the 177 real training images (~40 min; held-out 10%; test images never used);
   - runs the network on every test image, then the voting + PnP in this repo;
   - runs the ablations (demo checkpoint, no blob filter, unweighted refinement) on a fixed 200-image subset;
   - writes the tables, CDF plots, comparison with published numbers, error analysis, grasp figures, and
     `results/paper/ALL_NUMBERS.md`;
   - step 9b: scale calibration from the held-out training images.

The data and model files are not in this repository (they are large and come from the PVNet authors).
The notebook downloads them automatically.

## Running individual steps locally

```
pip install -r requirements.txt          # numpy, opencv-python, pandas, matplotlib, trimesh (+ torch for the network)
python tests/test_pipeline.py             # synthetic end-to-end test: voting + PnP must recover a known pose
```

With PVNet's data under `<pvnet_root>/data/linemod/cat` (see the notebook, step 4):

```
python scripts/check_data.py           --pvnet-root <pvnet_root>
python scripts/finetune_pvnet.py       --pvnet-root <pvnet_root> --out results/finetuned/cat_ft.pth   # GPU
python scripts/export_pvnet_outputs.py --pvnet-root <pvnet_root> --weights results/finetuned/cat_ft.pth
python scripts/run_pvnet_voting.py     --pvnet-root <pvnet_root>
python scripts/evaluate.py             --methods pvnet_ours pvnet_ours_weighted --published cat
python scripts/grasp_demo.py           --pvnet-root <pvnet_root> --methods pvnet_ours
python scripts/analyze_errors.py       --pvnet-root <pvnet_root>
```

Every script has `--help`.

## Code map

| Path | What it does |
|---|---|
| `pose/voting.py` | RANSAC voting, distance-weighted refinement, vote covariance, blob filter |
| `pose/pnp.py` | EPnP + Levenberg-Marquardt; uncertainty-weighted PnP (Gauss-Newton) |
| `pose/metrics.py` | ADD, ADD-S, 2D projection, 5 cm 5°, rotation and translation error |
| `pose/grasp.py` | Grasp definition (`configs/grasp_cat.json`), grasp transfer and grasp error |
| `pose/linemod.py` | LINEMOD loading (images, masks, depth, poses, model, keypoints) |
| `scripts/export_pvnet_outputs.py` | Runs PVNet's network, saves masks and vector fields (modern PyTorch, no CUDA extensions) |
| `scripts/finetune_pvnet.py` | Fine-tuning on the real training split (frozen BatchNorm) |
| `scripts/run_pvnet_voting.py` | Voting + PnP for every test image (parallel) |
| `scripts/evaluate.py` | Tables, CDF plots, comparison with published numbers |
| `scripts/analyze_errors.py` | Depth / scale-bias analysis, ADD sensitivity, grasp vs. ADD |
| `scripts/calibrate_scale.py` | Scale calibration from held-out training images |
| `scripts/grasp_demo.py`, `visualize_poses.py`, `explain_frame.py`, `demo_synthetic.py` | Figures |
| `scripts/run_foundationpose.py` | FoundationPose runner (not used for the report; published numbers are used instead) |
| `tests/test_pipeline.py` | Synthetic end-to-end and unit tests |
| `tools/build_colab.py` | Rebuilds the notebook from the files above |

## Notes

- Split and metrics follow PVNet: standard LINEMOD test split; ADD-0.1d (10% of the 15.3 cm diameter);
  2D projection < 5 px.
- The released *cat* checkpoint is a demo model well below the paper's accuracy (30% ADD-0.1d with this
  pipeline), which is the reason for the fine-tuning step.
- The grasp is defined in `configs/grasp_cat.json`: SO-101 opening 150 mm (measured); cat width at the
  grasp 65 mm (from the model); success if the lateral error < 42.5 mm and the approach tilt < 15°.
