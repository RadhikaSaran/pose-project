# 6-DoF Object Pose Estimation for Robotic Grasping

A re-implementation of the geometric half of **PVNet** (Peng et al., CVPR 2019): RANSAC keypoint voting,
keypoint uncertainty, and Perspective-n-Point. It is evaluated on the LINEMOD *cat* against the published
PVNet and FoundationPose results, and extended with an error analysis and a grasp-level evaluation for an
SO-101 parallel-jaw gripper.

The network itself (PVNet's ResNet-18 encoder-decoder and its released *cat* checkpoint) is used as a black
box. Everything after the network output is implemented here.

## Results (LINEMOD cat, all 1002 standard test images)

| | ADD-0.1d | 2D projection | Rot. median | Trans. median |
|---|---|---|---|---|
| This work (fine-tuned on 177 real images) | 55.3% | 99.8% | 1.51° | 1.37 cm |
| This work + scale calibration (17 held-out training images) | **85.5%** | 99.8% | 1.51° | 0.67 cm |
| PVNet paper (real + 20k synthetic images) | 79.3% | 99.3% | | |
| FoundationPose paper (RGB-D) | 100.0% | | | |

- Keypoints are within 1.3 px of the ground truth. 94% of the translation error lies along the viewing ray,
  caused by a ~1.6% systematic scale bias. Measuring the bias on 17 held-out training images (−1.31%) and
  dividing it out raises ADD-0.1d to 85.5%, above the published PVNet result.
- With the SO-101 gripper (150 mm opening), 99.9% of the estimated poses would give a successful grasp,
  including 447 of the 448 poses that ADD-0.1d rejects.

## How we got here: the development process

The final numbers took several rounds. Each round started from a result that was worse than expected,
followed by a diagnosis and a fix. Accuracy is ADD-0.1d / 2D projection on the LINEMOD cat.

| Stage | ADD-0.1d | 2D proj. | Test images |
|---|---|---|---|
| 1. Released demo checkpoint + voting, no filter | 10% | 20% | 20 (pilot) |
| 2. + false-region (blob) filter | 30% | 76.5% | 200 |
| 3. + fine-tuning on 177 real training images | 55.3% | 99.8% | 1002 |
| 4. + scale calibration from 17 held-out training images | **85.5%** | **99.8%** | 1002 |
| PVNet paper, for reference | 79.3% | 99.3% | 1002 |

**1. Voting gave a ~1 cm depth error even on perfect synthetic data.** The unit test (a synthetic box with
known pose and noisy directions) showed keypoints pulled about 1% toward the object. Cause: in plain least
squares, pixels far from a keypoint dominate, because a fixed angle error becomes a larger distance error
far away. Fix: weight each pixel by 1/distance and iterate. The synthetic error dropped from 0.95 cm to 0.08 cm.
Voting was also slow (2.8 s per image); comparing squared cosines instead of taking square roots brought it to
about 0.34 s.

**2. The original PVNet code no longer runs.** Current Python removed a module it imports, its CUDA voting
extension does not build, and newer PyTorch changed checkpoint loading. Instead of patching the repository, we
load only the network definition and weights (`scripts/export_pvnet_outputs.py`) and do everything after the
network in this repository.

**3. The released checkpoint was far below the paper (stage 1).** Its predicted cat mask overlapped the true one
by only about 20%, and stray "cat" blobs appeared on the background. Before blaming the model we ruled out our
own mistakes: color order (RGB vs. BGR), input normalization, BatchNorm mode, and the keypoint definitions all
matched the original code. The authors' download links for the paper's models no longer work, and the only
cat model still available is a 2019 demo checkpoint.

**4. False-region filter (stage 2).** The stray blobs vote too and drag keypoints away. The real object's pixels
agree on where the keypoints are, and a blob's pixels do not, so we keep only the connected region whose
directions agree. 2D projection went from 20% to 70% on the pilot images.

**5. Fine-tuning (stage 3), after one failed attempt.** The first fine-tuning run made the model worse. Cause:
BatchNorm layers re-estimated their statistics from small batches of a single object. Freezing BatchNorm fixed
it. Training on the 177 real images (no synthetic data, test images never touched) took about 40 minutes on a
Colab T4 and raised mask IoU from 0.81 to 0.95. The blob filter then had nothing left to remove.

**6. The surprise: turning off our own fix scored better.** In the ablations, the unweighted refinement from
round 1 beat the weighted one (75.5% vs. 57.5% ADD). Instead of switching to it, we split every error into a
depth part and a sideways part (`scripts/analyze_errors.py`). Sideways the cat was within about 1 mm. The depth
error was systematic: the fine-tuned network spreads the keypoints about 1.6% too far apart, so the cat looks
1.6% closer than it is. The unweighted refinement only scored better because its own shrinking bias cancelled
half of that.

**7. Scale calibration (stage 4).** A constant scale error has a simple fix: measure it and divide it out.
To keep the test set clean, we measured it on the 17 training images that fine-tuning had held out
(−1.31%) and applied that one number to every test pose (`scripts/calibrate_scale.py`). ADD-0.1d rose from
55.3% to 85.5%, above the published PVNet result.

**8. What did not help.** The uncertainty-weighted PnP from the paper scored slightly worse (50.7% vs. 55.3%):
it down-weights randomly noisy keypoints, but the dominant error was a systematic bias. FoundationPose was not
re-run, because it needs a large GPU with Docker; we use its published LINEMOD number instead, as agreed with
the course staff.

**9. The research question: does ADD predict grasp success?** No, with a 150 mm SO-101 gripper: 447 of the
448 poses that ADD-0.1d rejected would still be grasped (`scripts/grasp_demo.py`, `scripts/analyze_errors.py`).

## Reproduce everything: one Colab notebook (~1.5 h, free T4 GPU)

1. Open [`notebooks/PVNet_Colab.ipynb`](notebooks/PVNet_Colab.ipynb) in Google Colab
   (File → Upload notebook, or open it from GitHub inside Colab).
2. Runtime → Change runtime type → **T4 GPU**.
3. Run the cells top to bottom. The notebook:
   - writes this project's code into `/content/pose-project`, clones PVNet's network code, and runs the unit test;
   - downloads LINEMOD, the LINEMOD depth images, and the released PVNet *cat* checkpoint from the official
     PVNet Google Drive, keeping only the cat (saved to your Drive so it is downloaded once);
   - checks the data (ground-truth overlays, depth vs. pose);
   - fine-tunes the checkpoint on the 177 real training images (~40 min; held-out 10%; test images never used);
   - runs the network on every test image, then the voting + PnP in this repo;
   - runs the ablations (demo checkpoint, no blob filter, unweighted refinement) on a fixed 200-image subset;
   - writes the tables, CDF plots, comparison with published numbers, error analysis, grasp figures, and
     `results/paper/ALL_NUMBERS.md`;
   - step 9b: scale calibration from the held-out training images.

The data and model files are not in this repository (they are large and come from the PVNet authors).
The notebook downloads them automatically.

## Run the parts on your own machine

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
  pipeline). That is why the fine-tuning step exists.
- The grasp is defined in `configs/grasp_cat.json`: SO-101 opening 150 mm (measured); cat width at the
  grasp 65 mm (from the model); success if the lateral error < 42.5 mm and the approach tilt < 15°.
