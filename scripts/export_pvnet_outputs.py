"""Run the pretrained PVNet network on every LINEMOD test frame and save its raw
outputs (object mask + arrow field), so YOUR voting code can run afterwards.

Works with modern PyTorch (e.g. Google Colab) and also on CPU. It only borrows
the network definition from clean-pvnet (lib/networks/pvnet/resnet18.py and
resnet.py). None of clean-pvnet's compiled CUDA code or config system is used.

Per frame it writes results/pvnet_raw/<frame>.npz with:
    mask_idx   flat indices of predicted object pixels (int32)
    vertex     arrow vectors at those pixels, (N, 9, 2) float16
    shape      (H, W)
    forward_ms network time

Usage:
    python scripts/export_pvnet_outputs.py --pvnet-root /content/clean-pvnet \
        --weights /content/clean-pvnet/data/model/pvnet/cat/199.pth --cls cat
"""
import argparse
import importlib.util
import os
import sys
import time
import types

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)


def load_pvnet_class(pvnet_root):
    """Import clean-pvnet's Resnet18 without importing the rest of clean-pvnet."""
    # clean-pvnet's resnet18.py imports its config system and compiled CUDA voting
    # at the top. We don't use either, so give it empty stand-ins.
    for name in ['lib', 'lib.config', 'lib.csrc', 'lib.csrc.ransac_voting',
                 'lib.csrc.ransac_voting.ransac_voting_gpu']:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules['lib.config'].cfg = types.SimpleNamespace()
    vg = sys.modules['lib.csrc.ransac_voting.ransac_voting_gpu']
    for fn in ['ransac_voting_layer', 'ransac_voting_layer_v3', 'estimate_voting_distribution_with_mean']:
        setattr(vg, fn, None)

    pkg_dir = os.path.join(pvnet_root, 'lib', 'networks', 'pvnet')
    pkg = types.ModuleType('pvnet_net')
    pkg.__path__ = [pkg_dir]
    sys.modules['pvnet_net'] = pkg
    for mod in ['resnet', 'resnet18']:
        spec = importlib.util.spec_from_file_location('pvnet_net.' + mod, os.path.join(pkg_dir, mod + '.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['pvnet_net.' + mod] = m
        spec.loader.exec_module(m)
    return sys.modules['pvnet_net.resnet18'].Resnet18, sys.modules['pvnet_net.resnet']


def build_network(pvnet_root, weights, device, unsafe_load=False):
    import torch
    Resnet18, resnet_mod = load_pvnet_class(pvnet_root)
    # The constructor would download ImageNet weights that are immediately overwritten; skip that.
    orig = resnet_mod.resnet18
    resnet_mod.resnet18 = lambda pretrained=False, **kw: orig(pretrained=False, **kw)
    sys.modules['pvnet_net.resnet18'].resnet18 = resnet_mod.resnet18
    net = Resnet18(ver_dim=18, seg_dim=2)

    try:
        # weights_only=True never runs code from the file (safe for downloaded checkpoints)
        ckpt = torch.load(weights, map_location='cpu', weights_only=True)
    except Exception as e:
        if not unsafe_load:
            raise SystemExit('Could not load %s safely (%s). If you trust the file, rerun with --unsafe-load.'
                             % (weights, e))
        ckpt = torch.load(weights, map_location='cpu', weights_only=False)
    state = ckpt['net'] if isinstance(ckpt, dict) and 'net' in ckpt else ckpt
    state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit('Checkpoint does not match the PVNet network.\n missing: %s\n unexpected: %s'
                         % (missing[:5], unexpected[:5]))
    print('[export] loaded %s (trained for %s epochs)' % (weights, ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'))
    net.decode_keypoint = lambda output: None      # skip clean-pvnet's CUDA voting: we do our own
    return net.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True, help='path to the clean-pvnet repo (with data/linemod)')
    ap.add_argument('--weights', default='', help='checkpoint (default: <pvnet-root>/data/model/pvnet/<cls>/199.pth)')
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--split', default='test', help='test (default) or train')
    ap.add_argument('--out', default=os.path.join(PROJECT, 'results', 'pvnet_raw'))
    ap.add_argument('--frames', default='', help='text file of frame numbers (default: all test frames)')
    ap.add_argument('--limit', type=int, default=0, help='only the first N frames (for testing)')
    ap.add_argument('--device', default='', help='cuda or cpu (default: cuda if available)')
    ap.add_argument('--unsafe-load', action='store_true')
    args = ap.parse_args()

    import torch
    from pose.linemod import load_test_frames, read_rgb

    pvnet_root = os.path.abspath(args.pvnet_root)
    weights = args.weights or os.path.join(pvnet_root, 'data', 'model', 'pvnet', args.cls, '199.pth')
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print('[export] device:', device)

    frames = load_test_frames(pvnet_root, args.cls, args.split)
    if args.frames:
        keep = set(int(x) for x in open(args.frames).read().split())
        frames = [f for f in frames if f.idx in keep]
    if args.limit:
        frames = frames[:args.limit]
    print('[export] %d frames for %s' % (len(frames), args.cls))

    net = build_network(pvnet_root, weights, device, args.unsafe_load)
    os.makedirs(args.out, exist_ok=True)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def sync():
        if device.startswith('cuda'):
            torch.cuda.synchronize()

    t_start = time.time()
    for n, fr in enumerate(frames):
        img = read_rgb(fr.rgb_path).astype(np.float32) / 255.
        inp = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)[None].copy()).to(device)
        sync()
        t0 = time.time()
        with torch.no_grad():
            out = net(inp)
        sync()
        fwd_ms = 1000 * (time.time() - t0)

        mask = out['seg'][0].argmax(0).cpu().numpy().astype(bool)
        vert = out['vertex'][0].cpu().numpy()                               # 18 x H x W
        h, w = mask.shape
        vert = vert.transpose(1, 2, 0).reshape(h * w, -1, 2)                 # (H*W) x 9 x 2
        idx = np.flatnonzero(mask).astype(np.int32)
        np.savez_compressed(os.path.join(args.out, '%06d.npz' % fr.idx),
                            mask_idx=idx, vertex=vert[idx].astype(np.float16),
                            shape=np.array([h, w]), forward_ms=np.array(fwd_ms))
        if n % 50 == 0 or n == len(frames) - 1:
            el = time.time() - t_start
            print('[export] %d/%d  frame %d  %d object px  %.0f ms  (elapsed %.0fs)'
                  % (n + 1, len(frames), fr.idx, len(idx), fwd_ms, el))
    print('[export] done ->', args.out)


if __name__ == '__main__':
    main()
