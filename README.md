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
