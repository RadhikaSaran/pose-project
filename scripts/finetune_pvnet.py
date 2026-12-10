"""Fine-tune PVNet on the LINEMOD cat TRAINING photos (GPU, e.g. Colab T4).

Why: the only pretrained cat checkpoint still downloadable is the authors' 2019 demo
model, which is weaker than the paper's. We start from it and keep training on the
standard PVNet training split (data/linemod/cat/train.txt, 177 real photos) with the
same losses as the paper. The 1002 test photos are never used for training.

What the network learns (same as PVNet):
  * seg:    which pixels are the cat              -> cross-entropy loss
  * vertex: at each cat pixel, unit vectors pointing to the 9 keypoints -> smooth-L1 loss
Only 2D labels are needed (mask + projected keypoints), so 2D augmentations
(rotate, scale, shift, crop, color, blur) are valid: the keypoints move with the image.

10% of the training photos are held out to watch progress (mask IoU + keypoint error).

Usage:
    python scripts/finetune_pvnet.py --pvnet-root /content/clean-pvnet --iters 4000
Writes <out> (default results/finetuned/cat_ft.pth), loadable by export_pvnet_outputs.py --weights.
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
sys.path.insert(0, os.path.join(PROJECT, 'scripts'))

from export_pvnet_outputs import build_network  # noqa: E402
from pose.linemod import frames_from_folder, read_mask, read_rgb  # noqa: E402
from pose.pnp import project  # noqa: E402
from pose.voting import select_object_region, vertex_from_network, vote_keypoints  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_items(frames):
    items = []
    for fr in frames:
        items.append(dict(idx=fr.idx, rgb=read_rgb(fr.rgb_path), mask=read_mask(fr.mask_path).astype(np.uint8),
                          kp2d=project(fr.kp3d, fr.K, fr.pose).astype(np.float32)))
    return items


def color_jitter(img, rng):
    img = img.astype(np.float32)
    img = img * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)                 # contrast, brightness
    gray = img.mean(2, keepdims=True)
    img = gray + (img - gray) * rng.uniform(0.7, 1.3)                          # saturation
    img = img * rng.uniform(0.92, 1.08, size=3)                                # slight color shift
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img


def augment(item, size, rng):
    """Random rotation/scale around the cat, then a size x size crop containing (most of) it."""
    rgb, mask, kp = item['rgb'], item['mask'], item['kp2d']
    ys, xs = np.nonzero(mask)
    c = np.array([xs.mean(), ys.mean()]) if len(xs) else np.array([320.0, 240.0])
    ang = rng.uniform(-30, 30)
    scale = rng.uniform(0.75, 1.3)
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, scale)
    target = np.array([size / 2, size / 2]) + rng.uniform(-0.3, 0.3, 2) * size  # cat lands somewhere in the crop
    M[:, 2] += target - c
    img = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_NEAREST, borderValue=0)
    k = kp @ M[:, :2].T + M[:, 2]
    if rng.random() < 0.8:
        img = color_jitter(img, rng)
    return img, m, k


def vertex_target(mask, kp):
    """(2K, H, W) unit vectors from each object pixel to each keypoint (zero elsewhere)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    out = np.zeros((h, w, len(kp), 2), np.float32)
    if len(xs):
        d = kp[None] - np.stack([xs, ys], 1)[:, None].astype(np.float32)
        d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-3)
        out[ys, xs] = d
    return out.reshape(h, w, -1).transpose(2, 0, 1)


def to_input(img):
    return ((img.astype(np.float32) / 255. - MEAN) / STD).transpose(2, 0, 1)


def set_train(net, torch):
    """Training mode, but with BatchNorm frozen (uses its stored statistics).

    The checkpoint behaves completely differently with batch statistics (outline overlap
    drops to ~0.02), and small fine-tuning batches give noisy statistics. Freezing
    BatchNorm is the standard way to fine-tune in this situation."""
    net.train()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def evaluate(net, items, device, torch):
    """Mask IoU and keypoint error on full-size held-out photos (eval mode)."""
    net.eval()
    ious, errs = [], []
    with torch.no_grad():
        for it in items:
            out = net(torch.from_numpy(to_input(it['rgb'])[None]).to(device))
            m = out['seg'][0].argmax(0).cpu().numpy().astype(bool)
            v = vertex_from_network(out['vertex'][0].float().cpu().numpy())
            g = it['mask'].astype(bool)
            ious.append((m & g).sum() / max((m | g).sum(), 1))
            mm, _ = select_object_region(m, v)
            kp, _ = vote_keypoints(mm, v, n_hyp=128)
            errs.append(np.nanmean(np.linalg.norm(kp - it['kp2d'], axis=1)) if mm.any() else np.nan)
    set_train(net, torch)
    return float(np.mean(ious)), float(np.nanmedian(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--init', default='', help='starting checkpoint (default: data/model/pvnet/<cls>/199.pth)')
    ap.add_argument('--out', default=os.path.join(PROJECT, 'results', 'finetuned', 'cat_ft.pth'))
    ap.add_argument('--iters', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--size', type=int, default=320, help='training crop size (pixels)')
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--device', default='')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    init = args.init or os.path.join(args.pvnet_root, 'data', 'model', 'pvnet', args.cls, '199.pth')
    net = build_network(args.pvnet_root, init, device)
    set_train(net, torch)

    frames = frames_from_folder(args.pvnet_root, args.cls, 'train')
    perm = np.random.default_rng(123).permutation(len(frames))
    n_val = max(1, len(frames) // 10)
    val = load_items([frames[i] for i in perm[:n_val]])
    train = load_items([frames[i] for i in perm[n_val:]])
    print('[ft] device %s | %d training photos, %d held out | %d iterations, batch %d, crop %d'
          % (device, len(train), len(val), args.iters, args.batch, args.size))

    iou0, err0 = evaluate(net, val, device, torch)
    print('[ft] BEFORE: held-out mask IoU %.3f, keypoint error %.1f px' % (iou0, err0))

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, args.iters) / args.iters)))
    use_amp = device.startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.time()
    run_seg = run_vtx = 0.0
    for it in range(1, args.iters + 1):
        imgs, masks, verts = [], [], []
        for _ in range(args.batch):
            img, m, k = augment(train[rng.integers(len(train))], args.size, rng)
            imgs.append(to_input(img))
            masks.append(m)
            verts.append(vertex_target(m, k))
        x = torch.from_numpy(np.stack(imgs)).to(device)
        y = torch.from_numpy(np.stack(masks)).long().to(device)
        v = torch.from_numpy(np.stack(verts)).to(device)
        wgt = y[:, None].float()

        with torch.autocast('cuda', enabled=use_amp):
            out = net(x)
        seg_loss = F.cross_entropy(out['seg'].float(), y)
        vtx_loss = F.smooth_l1_loss(out['vertex'].float() * wgt, v * wgt, reduction='sum') / (wgt.sum() * v.shape[1] + 1e-6)
        loss = seg_loss + vtx_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        run_seg = 0.98 * run_seg + 0.02 * seg_loss.item() if it > 1 else seg_loss.item()
        run_vtx = 0.98 * run_vtx + 0.02 * vtx_loss.item() if it > 1 else vtx_loss.item()
        if it % 50 == 0 or it == 1:
            el = time.time() - t0
            print('[ft] iter %d/%d  seg loss %.4f  arrow loss %.4f  (%.0fs, ~%.0f min left)'
                  % (it, args.iters, run_seg, run_vtx, el, el / it * (args.iters - it) / 60))
        if it % args.eval_every == 0 or it == args.iters:
            iou, err = evaluate(net, val, device, torch)
            print('[ft]   held-out: mask IoU %.3f (was %.3f), keypoint error %.1f px (was %.1f)' % (iou, iou0, err, err0))
            torch.save({'net': net.state_dict(), 'epoch': it}, args.out)
            print('[ft]   saved', args.out)
    print('[ft] done in %.1f min -> %s' % ((time.time() - t0) / 60, args.out))


if __name__ == '__main__':
    main()
