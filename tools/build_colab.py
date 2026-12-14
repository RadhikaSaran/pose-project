"""Builds notebooks/PVNet_Colab.ipynb: one self-contained Colab notebook that
carries this project's code inside it (no upload of the project folder needed).

    python tools/build_colab.py
Rerun after changing any file in pose/, scripts/ or configs/.
"""
import glob
import json
import os

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LINEMOD_ID = '12nH6-uvy_Iu2AiTQwn37SBkDLKY9NAZv'        # LINEMOD.tar.gz, 1.85 GB
LINEMOD_ORIG_ID = '1J11dlnPqR-4mMpNBxd4GPvj3eAU6sGlw'    # LINEMOD_ORIG.tar.gz, 3.78 GB (depth)
MODEL_ID = '1z33l2lNqqBfOIcsrj7IE33e8PmlcId0t'           # 199.pth, pretrained PVNet (cat)
FOLDER = 'https://drive.google.com/drive/folders/1nxGbqO2AYnHekatPZLgdFNahNwSErSoq'

cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')})


def code(text, hidden=False):
    meta = {'cellView': 'form'} if hidden else {}
    cells.append({'cell_type': 'code', 'metadata': meta, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n')})


md(r"""
# PVNet on LINEMOD `cat`: my keypoint voting + PnP + grasp

**Final project: 6-DoF Object Pose Estimation for Robotic Grasping.**
This notebook runs the PVNet half of the project from start to finish:

1. download the LINEMOD data and the pretrained PVNet cat model
2. fine-tune PVNet on the cat's training photos, then run it (GPU) → object pixels + arrows
3. run **my voting + PnP** → pose for every test photo
4. measure errors, make the results table, graphs, and grasp pictures
5. put my numbers next to the **published** PVNet and FoundationPose results, and collect everything
   the paper needs into one folder (`results/paper/`)

FoundationPose is not re-run here: as agreed with my professor, I compare against its published LINEMOD
result (it needs a heavy Docker/GPU setup). The test frames are the standard LINEMOD test split used by PVNet.

**Before you start:** menu **Runtime → Change runtime type → T4 GPU → Save**.
Then run the cells **one at a time, top to bottom** (click ▶ on each, or Shift+Enter).
Total time: about 1.5 hours (downloading ~15 min, fine-tuning ~30–45 min, the rest a few minutes each).
""")

md("## 0. Check the GPU")
code(r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "NO GPU. Menu: Runtime > Change runtime type > T4 GPU, then rerun."
""")

md(r"""
## 1. Settings + Google Drive

With `SAVE_TO_DRIVE = True`, the cat data and all results are kept in your Google Drive
(folder `MyDrive/pose-project`), so if Colab disconnects you don't have to download again.
It will ask you to allow access to your Drive: click **Connect** / **Allow**.
""")
code(r"""
CLS = 'cat'
SAVE_TO_DRIVE = True

import os
DRIVE_DIR = None
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_DIR = '/content/drive/MyDrive/pose-project'
    os.makedirs(DRIVE_DIR, exist_ok=True)
print('Drive folder:', DRIVE_DIR)
""")

md(r"""
## 2. Write the project code into Colab

This cell creates `/content/pose-project` with all the code (voting, PnP, metrics, grasp, scripts).
You don't need to read it. Just run it.
""")
files = sorted(glob.glob(os.path.join(PROJECT, 'pose', '*.py')) +
               glob.glob(os.path.join(PROJECT, 'scripts', '*.py')) +
               glob.glob(os.path.join(PROJECT, 'configs', '*.json')) +
               glob.glob(os.path.join(PROJECT, 'tests', '*.py')))
bundle = {os.path.relpath(f, PROJECT).replace('\\', '/'): open(f, encoding='utf-8').read() for f in files}
code("# @title Project code (click ▶ to run; no need to open)\n"
     "import os\nFILES = " + json.dumps(bundle, indent=0) + "\n"
     "for rel, text in FILES.items():\n"
     "    path = os.path.join('/content/pose-project', rel)\n"
     "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
     "    open(path, 'w').write(text)\n"
     "print('wrote %d files to /content/pose-project' % len(FILES))", hidden=True)

md("## 3. Install tools, get PVNet's network code, and test my code")
code(r"""
!pip install -q trimesh gdown
![ -d /content/clean-pvnet ] || git clone -q --depth 1 https://github.com/zju3dv/clean-pvnet.git /content/clean-pvnet
%cd /content/pose-project
!python tests/test_pipeline.py
""")

md(rf"""
## 4. Download the data and the pretrained model

Downloads from the official PVNet Google Drive folder ({FOLDER}):
`LINEMOD.tar.gz` (1.85 GB, photos + true poses + 3D model), `LINEMOD_ORIG.tar.gz` (3.78 GB, depth images),
`199.pth` (148 MB, pretrained PVNet for the cat). Only the cat's files are kept.

**If a download fails with "Too many users have viewed or downloaded this file":** open the folder link above
in your browser, right-click the file → **Download**, then upload it to `MyDrive/pose-project/downloads/` and rerun this cell.
""")
code(rf"""
import os, shutil, subprocess, tarfile, glob

ROOT = '/content/clean-pvnet'
DATA = f'{{ROOT}}/data'
STORE = f'{{DRIVE_DIR}}/data_{{CLS}}' if DRIVE_DIR else f'/content/data_{{CLS}}'   # extracted cat files
DL = f'{{DRIVE_DIR}}/downloads' if DRIVE_DIR else '/content/downloads'         # manual uploads go here
os.makedirs(STORE, exist_ok=True); os.makedirs(DL, exist_ok=True); os.makedirs('/content/tmp', exist_ok=True)

def fetch(name, file_id):
    for p in (f'{{DL}}/{{name}}', f'/content/tmp/{{name}}'):
        if os.path.exists(p) and os.path.getsize(p) > 1e6:
            return p
    p = f'/content/tmp/{{name}}'
    print('downloading', name, '...')
    subprocess.run(['gdown', '--fuzzy', f'https://drive.google.com/uc?id={{file_id}}', '-O', p], check=False)
    if not os.path.exists(p) or os.path.getsize(p) < 1e6:
        raise SystemExit(f'Download of {{name}} failed. See the note above this cell.')
    return p

def extract_class(tar_path, dest, keep=lambda rel: True):
    # Stream through the archive, keep only <TOP>/<CLS>/... files
    # (not e.g. LINEMOD/renders/cat/..., which are synthetic training images)
    n = 0
    with tarfile.open(tar_path, 'r|gz') as tf:
        for m in tf:
            parts = [p for p in m.name.split('/') if p not in ('', '.')]
            if len(parts) < 3 or parts[1] != CLS or not m.isfile():
                continue
            rel = '/'.join(parts[2:])
            if not keep(rel):
                continue
            out = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with tf.extractfile(m) as src, open(out, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    print(f'  kept {{n}} files -> {{dest}}')

if not os.path.exists(f'{{STORE}}/linemod/{{CLS}}.ply'):
    p = fetch('LINEMOD.tar.gz', '{LINEMOD_ID}')
    print('extracting cat photos ...'); extract_class(p, f'{{STORE}}/linemod')
    if p.startswith('/content/tmp'): os.remove(p)
if not glob.glob(f'{{STORE}}/linemod_orig/data/depth*.dpt'):
    p = fetch('LINEMOD_ORIG.tar.gz', '{LINEMOD_ORIG_ID}')
    print('extracting cat depth ...'); extract_class(p, f'{{STORE}}/linemod_orig', keep=lambda r: 'depth' in r)
    if p.startswith('/content/tmp'): os.remove(p)
if not os.path.exists(f'{{STORE}}/199.pth'):
    shutil.copy(fetch('199.pth', '{MODEL_ID}'), f'{{STORE}}/199.pth')

# put everything where the scripts expect it
for link, target in [(f'{{DATA}}/linemod/{{CLS}}', f'{{STORE}}/linemod'),
                     (f'{{DATA}}/linemod_orig/{{CLS}}', f'{{STORE}}/linemod_orig')]:
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if os.path.islink(link): os.remove(link)
    if not os.path.exists(link): os.symlink(target, link)
os.makedirs(f'{{DATA}}/model/pvnet/{{CLS}}', exist_ok=True)
if not os.path.exists(f'{{DATA}}/model/pvnet/{{CLS}}/199.pth'):
    os.symlink(f'{{STORE}}/199.pth', f'{{DATA}}/model/pvnet/{{CLS}}/199.pth')

print()
print('photos:', len(glob.glob(f'{{DATA}}/linemod/{{CLS}}/JPEGImages/*.jpg')))
print('depth :', len(glob.glob(f'{{DATA}}/linemod_orig/{{CLS}}/data/depth*.dpt')))
print('test frames listed:', sum(1 for _ in open(f'{{DATA}}/linemod/{{CLS}}/test.txt')))
""")

md(r"""
## 5. Check the data

Draws the **true** pose (green box) on a few test photos and checks that depth lines up.
The green box must sit on the cat. If it does not, the data paths or camera intrinsics are wrong.
""")
code(r"""
%cd /content/pose-project
!python scripts/check_data.py --pvnet-root /content/clean-pvnet --cls $CLS --n 6
from IPython.display import Image, display
import glob
for p in sorted(glob.glob('results/check/*.png'))[:3]:
    display(Image(p, width=420))
""")

md(r"""
## 5b. Fine-tune PVNet on the cat's training photos (GPU, ~30–45 min)

The only downloadable cat checkpoint is the authors' 2019 demo model, which is weaker than the paper's.
This continues training it on the standard PVNet training split (177 real photos, with random
rotation / scaling / cropping / color changes), using PVNet's own losses. **Test photos are never used.**

Watch the `held-out` lines: mask IoU should go **up** and keypoint error **down**.
The result is saved to your Drive, so if Colab disconnects you won't have to retrain.
""")
code(r"""
FT = f'{DRIVE_DIR}/cat_ft.pth' if DRIVE_DIR else '/content/pose-project/results/finetuned/cat_ft.pth'
if not os.path.exists(FT):
    !python scripts/finetune_pvnet.py --pvnet-root /content/clean-pvnet --cls $CLS --iters 4000 --out "$FT"
else:
    print('Found', FT, '- skipping training (delete that file to retrain).')
""")

md(r"""
## 6. Run PVNet's network (GPU)

For each test photo, PVNet's pretrained network outputs (a) which pixels are the cat and
(b) at each cat pixel, arrows pointing to 9 keypoints. They're saved to `results/pvnet_raw/`.
About 1–3 minutes on a T4.
""")
code(r"""
!python scripts/export_pvnet_outputs.py --pvnet-root /content/clean-pvnet --cls $CLS --weights "$FT"

# Preview: what the network says for one photo (pink = "cat" pixels, green = true outline)
import numpy as np, cv2, sys
sys.path.insert(0, '/content/pose-project')
from pose.linemod import load_test_frames, read_rgb, read_mask
fr = load_test_frames('/content/clean-pvnet', CLS)[0]
z = np.load('results/pvnet_raw/%06d.npz' % fr.idx); h, w = z['shape']
m = np.zeros(h * w, bool); m[z['mask_idx']] = True; m = m.reshape(h, w)
img = read_rgb(fr.rgb_path); img[m] = (0.45 * img[m] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
cnts, _ = cv2.findContours(read_mask(fr.mask_path).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(img, cnts, -1, (0, 220, 0), 2)
cv2.imwrite('results/network_preview.png', img[:, :, ::-1]); display(Image('results/network_preview.png', width=560))
print('Notice the stray pink blobs away from the cat. Step 7 removes them.')
""")

md(r"""
## 7. MY CODE: voting + PnP

1. **Blob filter:** keeps only the group of "cat" pixels whose arrows agree with each other (stray blobs point randomly).
2. **Voting** (`pose/voting.py`): finds each of the 9 keypoints where the arrows cross.
3. **PnP** (`pose/pnp.py`): turns the 9 keypoints into the cat's 3D position and orientation.

Every frame is scored against the true pose. About 10–20 minutes (it runs on Colab's CPU).

**For reference** (20 test photos, before the full run): the un-fine-tuned demo checkpoint gave 15% ADD
and 70% 2D projection; after only 8 minutes of fine-tuning on a laptop CPU, 50% ADD and 100% 2D projection.
The PVNet paper reports 79.3% ADD and 99.3% 2D projection for the cat.
""")
code(r"""
!python scripts/run_pvnet_voting.py --pvnet-root /content/clean-pvnet --cls $CLS

# Step-by-step pictures on real photos: the best frame and the worst frame
!python scripts/explain_frame.py --pvnet-root /content/clean-pvnet --cls $CLS --best 1 --worst 1
for p in sorted(glob.glob('results/explain/*.png')):
    print(p); display(Image(p, width=900))
""")

md(r"""
## 8. Ablations: what do my two additions to voting buy?

On a fixed set of 200 frames:
- **demo checkpoint, not fine-tuned** (how much did fine-tuning help?)
- **without the blob filter** (use every pixel PVNet marked)
- **without distance-weighted refinement** (plain least squares)
""")
code(r"""
!python scripts/make_subset.py --pvnet-root /content/clean-pvnet --cls $CLS --n 200
!python scripts/export_pvnet_outputs.py --pvnet-root /content/clean-pvnet --cls $CLS --frames results/subset.txt --out results/pvnet_raw_demo
!python scripts/run_pvnet_voting.py --pvnet-root /content/clean-pvnet --cls $CLS --raw results/pvnet_raw_demo --tag _demo --frames results/subset.txt
!python scripts/run_pvnet_voting.py --pvnet-root /content/clean-pvnet --cls $CLS --no-blob-filter --tag _noblob --frames results/subset.txt
!python scripts/run_pvnet_voting.py --pvnet-root /content/clean-pvnet --cls $CLS --unweighted --tag _unweighted --frames results/subset.txt
""")

md(r"""
## 9. Results table, graphs, and comparison with the papers

- `results/summary.md`: **main table**, all ~1000 test photos.
- `results/summary_vs_published.md`: my numbers next to the published PVNet and FoundationPose numbers.
- `results/ablation.md`: the step-8 ablations, on the same 200 photos.

The graphs show, for each error size, what fraction of photos were at least that accurate (higher curve = better).

**How fair is the comparison with the papers?** Same object, same standard test split, same metrics
(ADD < 10% of the object's size; 2D projection < 5 px). Differences to state in the report:
PVNet's paper also trained on 20,000 synthetic images (I fine-tuned on the 177 real training photos only);
FoundationPose uses depth (RGB-D) and its LINEMOD number is from its model-free setup (16 reference photos).
""")
code(r"""
!python scripts/evaluate.py --methods pvnet_ours pvnet_ours_weighted --published $CLS
for p in ['results/cdf_rotation.png', 'results/cdf_translation.png', 'results/cdf_add.png']:
    display(Image(p, width=420))
print('\n==== Ablations (same 200 frames) ====')
!python scripts/evaluate.py --methods pvnet_ours pvnet_ours_demo pvnet_ours_noblob pvnet_ours_unweighted --subset results/subset.txt --out ablation
""")

md(r"""
## 9b. Scale calibration from held-out training photos (~5 min, GPU not required)

The error analysis showed the fine-tuned network makes every object look ~1.6% too close.
This measures that bias on the ~18 **training** photos that fine-tuning held out (never the test set),
divides it out of every test pose, and re-scores. If you are coming back in a new session, first run
steps 1, 2, 3 and 4 (they reuse the data saved in Drive), then this cell.
""")
code(r"""
%cd /content/pose-project
FT = f'{DRIVE_DIR}/cat_ft.pth' if DRIVE_DIR else '/content/pose-project/results/finetuned/cat_ft.pth'
if not os.path.exists('results/pvnet_ours.csv') and DRIVE_DIR and os.path.exists(f'{DRIVE_DIR}/pvnet_results.zip'):
    print('Restoring the earlier results from Drive ...')
    !unzip -qo "$DRIVE_DIR/pvnet_results.zip" -d /content/pose-project
!python scripts/calibrate_scale.py list --pvnet-root /content/clean-pvnet --cls $CLS
!python scripts/export_pvnet_outputs.py --pvnet-root /content/clean-pvnet --cls $CLS --split train --frames results/heldout_train.txt --weights "$FT" --out results/pvnet_raw_heldout
!python scripts/run_pvnet_voting.py --pvnet-root /content/clean-pvnet --cls $CLS --split train --raw results/pvnet_raw_heldout --tag _heldout
!python scripts/calibrate_scale.py apply --pvnet-root /content/clean-pvnet --cls $CLS
!python scripts/evaluate.py --methods pvnet_ours pvnet_ours_calibrated --published $CLS --out summary_calibrated

!cd /content/pose-project && zip -qj /content/calibration_results.zip results/scale_calibration.json results/pvnet_ours_calibrated.csv results/pvnet_ours_heldout.csv results/summary_calibrated.md results/summary_calibrated_vs_published.md results/summary_calibrated.csv
if DRIVE_DIR:
    !cp /content/calibration_results.zip "$DRIVE_DIR/"
from google.colab import files
files.download('/content/calibration_results.zip')
""")

md(r"""
## 10. Pictures: estimated pose and the grasp

Green = true, red = mine. First some typical frames, then the **worst** frames (for failure analysis),
then the gripper placed using my pose.

Before the final grasp figures, edit `/content/pose-project/configs/grasp_cat.json` (folder icon on the left)
so the green gripper sits where you'd really grab the cat, and enter your SO-101 gripper's opening.
""")
code(r"""
!python scripts/visualize_poses.py --pvnet-root /content/clean-pvnet --cls $CLS --methods pvnet_ours --n 6
!python scripts/visualize_poses.py --pvnet-root /content/clean-pvnet --cls $CLS --methods pvnet_ours --worst 4
!python scripts/grasp_demo.py --pvnet-root /content/clean-pvnet --cls $CLS --methods pvnet_ours --n 6
for p in sorted(glob.glob('results/vis/vis_*.png'))[:3] + sorted(glob.glob('results/vis/worst_*.png'))[:2] + sorted(glob.glob('results/grasp/*.png'))[:3]:
    print(p); display(Image(p, width=420))
import pandas as pd
if os.path.exists('results/grasp_summary.csv'):
    print('Grasp: how far the gripper lands from where it should be'); print(pd.read_csv('results/grasp_summary.csv').to_string())
""")

md(r"""
## 11. Collect everything the paper needs

Copies the tables and the best figures into `results/paper/`, and writes `results/paper/ALL_NUMBERS.md`
with every table in one place. That file plus the figures is what we use to write the first draft.
""")
code(r"""
!python scripts/analyze_errors.py --pvnet-root /content/clean-pvnet --cls $CLS
import shutil
P = 'results/paper'; os.makedirs(P, exist_ok=True)
picks = (['results/network_preview.png'] + sorted(glob.glob('results/explain/*.png')) +
         ['results/cdf_rotation.png', 'results/cdf_translation.png', 'results/cdf_add.png'] +
         sorted(glob.glob('results/vis/vis_*.png'))[:3] + sorted(glob.glob('results/vis/worst_*.png'))[:2] +
         sorted(glob.glob('results/grasp/*.png'))[:3] + sorted(glob.glob('results/check/*.png'))[:1] +
         sorted(glob.glob('results/fig_*.png')))
for p in picks:
    if os.path.exists(p):
        shutil.copy(p, os.path.join(P, os.path.relpath(p, 'results').replace(os.sep, '_')))

def section(title, path):
    if not os.path.exists(path): return ''
    return f'## {title}\n\n' + open(path).read().strip() + '\n\n'
txt = '# All numbers (LINEMOD ' + CLS + ')\n\n'
txt += section('Main results (all test photos)', 'results/summary.md')
txt += section('Compared with published results', 'results/summary_vs_published.md')
txt += section('Ablations (200 test photos)', 'results/ablation.md')
txt += section('Error analysis', 'results/analysis.md')
if os.path.exists('results/grasp_summary.csv'):
    txt += '## Grasp error\n\n```\n' + pd.read_csv('results/grasp_summary.csv').to_string() + '\n```\n\n'
if os.path.exists('results/keypoint_check.csv'):
    k = pd.read_csv('results/keypoint_check.csv').drop(columns='frame').median().round(2)
    txt += '## Keypoint error (px, median over frames)\n\n```\n' + k.to_string() + '\n```\n'
open(f'{P}/ALL_NUMBERS.md', 'w').write(txt)
print(txt)
print('Figures in', P, ':', sorted(os.listdir(P)))
""")

md("## 12. Save results (to Drive + download a zip)")
code(r"""
!cd /content/pose-project && zip -qr /content/pvnet_results.zip results -x 'results/pvnet_raw/*' 'results/pvnet_raw_demo/*'
if DRIVE_DIR:
    !cp /content/pvnet_results.zip "$DRIVE_DIR/"
    print('Saved to Google Drive:', DRIVE_DIR + '/pvnet_results.zip')
from google.colab import files
files.download('/content/pvnet_results.zip')
""")

md(r"""
### Next
Unzip `pvnet_results.zip` and use `results/paper/ALL_NUMBERS.md` and the figures in `results/paper/`
as the source for every number and figure in the paper.
""")

nb = {'nbformat': 4, 'nbformat_minor': 0,
      'metadata': {'colab': {'provenance': [], 'gpuType': 'T4'}, 'accelerator': 'GPU',
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
                   'language_info': {'name': 'python'}},
      'cells': cells}
out = os.path.join(PROJECT, 'notebooks', 'PVNet_Colab.ipynb')
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote', out, '(%d cells, %d code files bundled)' % (len(cells), len(bundle)))
