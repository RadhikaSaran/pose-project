"""RANSAC keypoint voting (PVNet, Peng et al. CVPR 2019, Sec. 3.1).

The network predicts, for every object pixel p and keypoint k, a unit vector
v_k(p) pointing from p toward keypoint k. Each pair of pixels defines a
hypothesis (the intersection of their two rays). A pixel "votes" for a
hypothesis h if its vector points at h:  (h - p)/|h - p| . v_k(p) >= thresh.
The best hypothesis is refined with a (distance-weighted) least-squares
intersection of its inlier rays. The spread of all hypotheses (weighted by votes) gives a mean and
covariance per keypoint (used for uncertainty-driven PnP, Sec. 3.2).
"""
import numpy as np


def _unit(x, axis=-1):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def ransac_vote(mask, vec, n_hyp=512, thresh=0.99, max_score_px=4000, rng=None,
                return_dist=False, refine_iters=5, weighted=True):
    """Locate ONE keypoint.

    mask: HxW bool (object pixels)
    vec:  HxWx2 predicted direction field for this keypoint (x, y)
    n_hyp: number of two-pixel hypotheses
    thresh: cosine threshold for a vote (0.99 ~ 8 degrees, as in PVNet)
    max_score_px: pixels used for scoring (random subset) to bound memory
    return_dist: also return the vote-weighted mean and 2x2 covariance
    refine_iters: reweighted least-squares iterations (0 = keep the RANSAC winner)
    weighted: weight rays by 1/distance (False = plain least squares, for the ablation)

    Returns (kp_xy, inlier_ratio) or (kp_xy, inlier_ratio, mean, cov).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        nan = np.full(2, np.nan)
        return (nan, 0.0, nan, np.full((2, 2), np.nan)) if return_dist else (nan, 0.0)

    p = np.stack([xs, ys], 1).astype(np.float64)
    v = _unit(vec[ys, xs].astype(np.float64))

    # 1. hypotheses from random pixel pairs:  p_i + s v_i = p_j + t v_j
    i, j = rng.integers(0, len(p), (2, n_hyp))
    A = np.stack([v[i], -v[j]], axis=2)                       # n x 2 x 2, columns v_i, -v_j
    ok = np.abs(np.linalg.det(A)) > 1e-6                      # skip near-parallel rays
    st = np.linalg.solve(A[ok], (p[j] - p[i])[ok][..., None])[..., 0]
    hyp = p[i][ok] + st[:, :1] * v[i][ok]                     # h x 2

    # 2. score each hypothesis by counting votes (on a pixel subset for speed)
    #    cos(angle) >= thresh  <=>  dot > 0 and dot^2 >= thresh^2 |h - p|^2
    #    (same test as normalizing, without square roots; float32 for speed)
    sub = rng.choice(len(p), min(len(p), max_score_px), replace=False)
    ps, vs = p[sub].astype(np.float32), v[sub].astype(np.float32)
    hf = hyp.astype(np.float32)
    dx = hf[:, :1] - ps[None, :, 0]                           # h x N
    dy = hf[:, 1:] - ps[None, :, 1]
    dot = dx * vs[None, :, 0] + dy * vs[None, :, 1]
    votes = (dot > 0) & (dot * dot >= np.float32(thresh * thresh) * (dx * dx + dy * dy))
    counts = votes.sum(1)
    best = int(counts.argmax())

    # 3. refine: point minimizing distance to all inlier rays of the best hypothesis
    #    (inliers recomputed over ALL pixels)
    inl = (_unit(hyp[best][None] - p) * v).sum(1) >= thresh
    kp = hyp[best]
    if inl.sum() >= 2:
        n = np.stack([-v[inl, 1], v[inl, 0]], 1)              # ray normals
        b = (n * p[inl]).sum(1)
        # An angular error moves a ray by (angle x distance), so far pixels are less
        # reliable. Unweighted least squares is pulled toward the object (keypoints
        # shrink ~1% -> ~1 cm depth bias). Iteratively reweight each ray by 1/distance.
        for _ in range(refine_iters):
            if weighted:
                wgt = 1.0 / np.maximum(np.linalg.norm(p[inl] - kp, axis=1), 1.0)
            else:                                  # plain least squares (ablation)
                wgt = np.ones(int(inl.sum()))
            kp_new = np.linalg.lstsq(n * wgt[:, None], b * wgt, rcond=None)[0]
            if np.linalg.norm(kp_new - kp) < 1e-3:
                kp = kp_new
                break
            kp = kp_new
    ratio = float(inl.mean())

    if not return_dist:
        return kp, ratio
    # 4. distribution of hypotheses, weighted by their vote counts (Eq. 2-3 in the paper)
    w = counts.astype(np.float64)
    w = w / max(w.sum(), 1e-8)
    mean = (w[:, None] * hyp).sum(0)
    diff = hyp - mean
    cov = (w[:, None, None] * diff[:, :, None] * diff[:, None, :]).sum(0)
    return kp, ratio, mean, cov


def select_object_region(mask, vertex, min_px=150, k=None, seed=0):
    """Keep only the connected blob of predicted pixels that is really the object.

    PVNet sometimes marks stray blobs elsewhere in the image as "object". Their arrows
    point in random directions, while on the real object all arrows agree on the same
    keypoint. So: for each blob, vote for one keypoint and measure how many of the
    blob's pixels agree (inlier ratio x pixel count); keep the best-agreeing blob.
    Returns (mask_of_chosen_blob, list of (n_pixels, score) per blob).
    """
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 2:
        return mask, []
    k = vertex.shape[2] - 1 if k is None else k            # last keypoint = object center
    rng = np.random.default_rng(seed)
    scores = []
    for c in range(1, n):
        area = int(stats[c, cv2.CC_STAT_AREA])
        if area < min_px:
            scores.append((area, -1.0))
            continue
        blob = lab == c
        _, ratio = ransac_vote(blob, vertex[:, :, k], n_hyp=128, rng=rng, refine_iters=0)
        scores.append((area, ratio * area))
    best = 1 + int(np.argmax([s for _, s in scores]))
    return lab == best, scores


def vote_keypoints(mask, vertex, return_dist=False, seed=0, **kw):
    """Locate ALL keypoints.

    vertex: HxWxKx2 direction field (reshape the network's (2K,H,W) output with
            `vertex_from_network`).
    Returns kp2d (Kx2) and inlier ratios (K,), plus means (Kx2) and covs (Kx2x2)
    if return_dist.
    """
    rng = np.random.default_rng(seed)
    out = [ransac_vote(mask, vertex[:, :, k], rng=rng, return_dist=return_dist, **kw)
           for k in range(vertex.shape[2])]
    kp2d = np.stack([o[0] for o in out])
    ratios = np.array([o[1] for o in out])
    if not return_dist:
        return kp2d, ratios
    return kp2d, ratios, np.stack([o[2] for o in out]), np.stack([o[3] for o in out])


def vertex_from_network(vertex_chw):
    """(2K, H, W) network output -> (H, W, K, 2). Channels are interleaved x0,y0,x1,y1,..."""
    c, h, w = vertex_chw.shape
    return np.transpose(vertex_chw, (1, 2, 0)).reshape(h, w, c // 2, 2)
