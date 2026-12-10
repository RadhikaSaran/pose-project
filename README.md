# 6-DoF Object Pose Estimation for Robotic Grasping

PVNet (Peng et al., CVPR 2019) with my own keypoint voting and PnP, compared with
FoundationPose (Wen et al., CVPR 2024) on the same LINEMOD `cat` test frames, plus a
grasp overlay that shows how pose errors move the gripper.

## Quickest path: the Colab notebook

`notebooks/PVNet_Colab.ipynb` runs the whole PVNet half (download → PVNet → my voting + PnP →
results → pictures) on a free Colab GPU. Open https://colab.research.google.com → **File → Upload
notebook** → pick that file → **Runtime → Change runtime type → T4 GPU** → run cells top to bottom.
It carries its own copy of the code; after editing code here, rebuild it with `python tools/build_colab.py`.

Note: the only pretrained cat model still downloadable (`199.pth` in the PVNet Google Drive folder)
is the authors' 2019 demo checkpoint. It marks stray blobs as "cat" and is less accurate than the
paper's model. `select_object_region` in `pose/voting.py` removes the stray blobs.

## How the pieces fit

```
                  GPU (clean-pvnet env)              any machine (laptop OK)
 LINEMOD RGB ──► export_pvnet_outputs.py ──► results/pvnet_raw/*.npz ──► run_pvnet_voting.py ──► pvnet_ours.csv
                 (network forward only)       (mask + direction field)    (MY voting + PnP)        pvnet_official.csv
                                                         │                                          keypoint_check.csv
 LINEMOD RGB + depth ──► run_foundationpose.py ◄─────────┘ (PVNet mask)
                         (GPU, FoundationPose Docker) ─────────────────────────────────────────► foundationpose_*.csv

 all CSVs ──► evaluate.py ──► summary.md + CDF plots
          ──► grasp_demo.py ──► gripper overlays + grasp error / success %
          ──► visualize_poses.py ──► qualitative + failure-case figures
```

The GPU steps only produce CSV/npz files. Everything you write and iterate on
(`pose/voting.py`, `pose/pnp.py`, metrics, plots, grasp) runs on your laptop.

| File | What it is |
|---|---|
| `pose/voting.py` | **My contribution:** RANSAC keypoint voting + distance-weighted refinement + per-keypoint covariance |
| `pose/pnp.py` | EPnP + LM refinement; uncertainty-weighted PnP (ablation) |
| `pose/metrics.py` | rotation/translation error, ADD, ADD-S, 2D projection error |
| `pose/grasp.py` | grasp frame, gripper wireframe, grasp error |
| `pose/linemod.py` | reads clean-pvnet's LINEMOD layout; depth `.dpt` in mm → m |
| `configs/grasp_cat.json` | the predefined grasp (edit this) |
| `tests/test_pipeline.py` | synthetic test of voting → PnP (no data needed) |

---

## Step 0: Check the code on your laptop (5 min)

```powershell
cd "C:\01 Harvard MDE\pose-project"
python -m pip install -r requirements.txt
python tests/test_pipeline.py
```
Expect `ALL TESTS PASSED`, with keypoint error ~0.2 px on the synthetic scene.

## Step 1: Get a Linux GPU machine

Both repos need Linux + NVIDIA GPU. Options, best first:
1. A lab machine or Harvard FAS RC (Cannon) GPU node. Cannon uses Singularity/Apptainer,
   which can run the FoundationPose Docker image (`apptainer pull docker://wenbowen123/foundationpose`).
2. WSL2 + Docker Desktop with GPU support, if your PC has an NVIDIA GPU.
3. Colab works for PVNet only.

Copy this `pose-project` folder to that machine (git or scp).

## Step 2: Set up clean-pvnet and reproduce the paper number

```bash
git clone https://github.com/zju3dv/clean-pvnet.git && cd clean-pvnet
```
Follow its README (or `docker/`): Python 3.7, PyTorch, then compile `lib/csrc` extensions.
**Tip:** if the CUDA `ransac_voting` extension won't compile, you can still do the
whole project: `export_pvnet_outputs.py` stubs it out. You only lose the
"official voting" comparison row.

Data (links in the clean-pvnet README), into `clean-pvnet/data/`:
- `linemod/` (PVNet format, includes `cat/`)
- `linemod_orig/` (has the depth images FoundationPose needs)
- pretrained cat model → `data/model/pvnet/cat/199.pth`

```bash
python run.py --type linemod cls_type cat            # builds data/linemod/cat/test.json
python run.py --type evaluate --cfg_file configs/linemod.yaml model cat cls_type cat
```
Write down the ADD and 2D projection numbers it prints. That is your reference. (The
paper reports ~79% ADD for cat; clean-pvnet's model is somewhat higher.)

## Step 3: Check the data

```bash
python /path/to/pose-project/scripts/check_data.py --pvnet-root /path/to/clean-pvnet
```
Open `results/check/*.png`: the green box must sit on the cat. The script also
checks that depth (LINEMOD_ORIG) agrees with the GT pose, which proves frame numbers
and units line up. Fix any `CHECK FRAME MAPPING/UNITS` before moving on.

## Step 4: Export PVNet network outputs (GPU, clean-pvnet env)

```bash
python /path/to/pose-project/scripts/export_pvnet_outputs.py --pvnet-root /path/to/clean-pvnet --limit 5   # quick test
python /path/to/pose-project/scripts/export_pvnet_outputs.py --pvnet-root /path/to/clean-pvnet
```
Writes `pose-project/results/pvnet_raw/*.npz` (~ a few hundred KB per frame).
Copy `results/` back to your laptop if you want to work there.

## Step 5: Run YOUR voting + PnP (laptop is fine, ~10 min for all frames)

```bash
python scripts/run_pvnet_voting.py --pvnet-root /path/to/clean-pvnet
python scripts/run_pvnet_voting.py --pvnet-root /path/to/clean-pvnet --unweighted --tag _unweighted   # ablation
```
Validate first: `results/keypoint_check.csv` → `ours_vs_official_px` should be ~1 px
or less, and your ADD should be close to the Step 2 number. If it is, your
implementation is correct, and you can say so in the report.

## Step 6: FoundationPose (GPU, its Docker container)

```bash
git clone https://github.com/NVlabs/FoundationPose.git && cd FoundationPose
# weights: download from its README into weights/ (refiner 2023-10-28-18-33-37, scorer 2024-01-11-20-02-45)
docker pull wenbowen123/foundationpose && docker tag wenbowen123/foundationpose foundationpose
bash docker/run_container.sh        # then, inside the container, once:  bash build_all.sh
```
Make sure `pose-project` and `clean-pvnet/data` are visible inside the container
(`run_container.sh` mounts `/home` and `/mnt`). Then, inside the container:

```bash
python scripts/make_subset.py --pvnet-root /path/to/clean-pvnet --n 200     # same frames for everyone
python scripts/run_foundationpose.py --fp-root /path/to/FoundationPose --pvnet-root /path/to/clean-pvnet \
       --mask pvnet --frames results/subset.txt
python scripts/run_foundationpose.py --fp-root /path/to/FoundationPose --pvnet-root /path/to/clean-pvnet \
       --mask gt --frames results/subset.txt
```
Try `--frames` with a 5-line file first. FoundationPose is slow (seconds per frame),
which is why the subset exists. Use `--n 0` in `make_subset.py` for all frames if time allows.

**Fairness:** `--mask pvnet` gives FoundationPose the same segmentation PVNet had;
`--mask gt` is its best case. Report both. FoundationPose also gets depth; PVNet doesn't.

## Step 7: Results, figures, grasp demo (laptop)

```bash
python scripts/evaluate.py                       # results/summary.md, cdf_*.png (same frames for all methods)
python scripts/visualize_poses.py --pvnet-root /path/to/clean-pvnet --n 12
python scripts/visualize_poses.py --pvnet-root /path/to/clean-pvnet --worst 8      # failure cases
python scripts/grasp_demo.py --pvnet-root /path/to/clean-pvnet --gt-only --n 4     # check the grasp first
python scripts/grasp_demo.py --pvnet-root /path/to/clean-pvnet --n 12
```
Before the grasp demo, edit `configs/grasp_cat.json`:
- Check `--gt-only` images. Adjust `position_m`, `approach_axis` and `closing_axis`
  until the green gripper sits where you'd really grab the cat. The default (bbox
  center, approach along the model's -z) is only a starting guess.
- Measure your SO-101 gripper's opening and finger length.
- Set `success_tolerance.lateral_mm` = (gripper opening − cat width at the grasp) / 2.

## What goes in the report

1. **Validation:** my voting vs official voting (keypoint distance, ADD). Reproduces the paper.
2. **Main table:** `summary.md`, with PVNet (mine) / PVNet (official) / FoundationPose (PVNet mask) / FoundationPose (GT mask).
3. **CDF plots** of rotation, translation and ADD.
4. **Ablations:** unweighted vs distance-weighted refinement; EPnP vs uncertainty-weighted PnP.
5. **Grasp:** median grasp-point error (mm), approach error (deg), % of frames where the SO-101 grasp would still succeed, plus overlays.
6. **Failure analysis:** `--worst` images (occlusion, blur, edge of image).
7. **Discussion:** RGB vs RGB-D, per-object training vs novel objects, runtime.

## Gotchas

- **Units:** PVNet poses and `cat.ply` are in meters; raw LINEMOD depth is in mm
  (`read_depth_m` converts). `to_meters()` guards the mesh.
- **Keypoint order:** 8 FPS keypoints then the center, matching the network's channels
  (`x0,y0,x1,y1,...`).
- **Same frames:** `evaluate.py` only compares frames that every method has.
- **Python 3.7:** `pose/linemod.py` and `export_pvnet_outputs.py` must stay 3.7-compatible
  because they run inside clean-pvnet's environment.

## Finding from building this

Plain least-squares refinement of the voted keypoints is **biased**: with angular noise
in the predicted directions, far-away pixels' rays scatter more, and unweighted least
squares pulls keypoints toward the object (~1% shrink → ~1 cm depth error at 70 cm on
the synthetic test). Weighting each ray by 1/distance removes it (0.95 cm → 0.08 cm).
Check whether the same shows up on real PVNet outputs with `--unweighted`. It's a
nice, small result for the report.
