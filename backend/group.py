"""Group photos: one 3D model per person, placed together as in the photo.

Building two people from one image makes the shape model fuse them into one body (and gives each
person only half of the model's resolution). Instead:
  1. split_people   - person instance masks (torchvision Mask R-CNN, free) inside the subject cut-out,
                      plus who is in front of whom
  2. amodal         - complete each person's outline where someone in front hides them, and fill those
                      pixels so the shape model sees a whole person
  3. (caller)       - generate a mesh per person from their own crop
  4. place          - scale / move each mesh so its front view matches the person's spot in the photo,
                      and push the person in front towards the camera so the bodies don't intersect
"""
import numpy as np
from PIL import Image
from scipy import ndimage

_MODEL = None


def _detector(device):
    global _MODEL
    if _MODEL is None:
        import torchvision
        w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        _MODEL = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=w).eval().to(device)
    return _MODEL


def split_people(rgba, max_people=4, min_score=0.6, min_area=0.04, device=None):
    """Return a list of person masks (bool HxW, largest first) that tile the subject's alpha, or [] if the
    image holds fewer than two people. Each subject pixel goes to the person with the highest mask score."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rgba = rgba.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[..., 3] > 127
    rgb = np.where(alpha[..., None], arr[..., :3], 255).astype(np.uint8)
    with torch.inference_mode():
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
        out = _detector(device)([x])[0]
    keep = (out["labels"] == 1) & (out["scores"] >= min_score)
    probs = out["masks"][keep][:, 0].float().cpu().numpy()  # N x H x W in [0, 1]
    if len(probs) < 2:
        return []
    probs = probs * alpha[None]
    owner = probs.argmax(0)
    has = probs.max(0) > 0.15
    masks = []
    for i in range(len(probs)):
        m = alpha & has & (owner == i)
        m = ndimage.binary_opening(m, iterations=2)
        lab, n = ndimage.label(m)  # drop crumbs, keep the main body parts
        if n:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            m = np.isin(lab, 1 + np.nonzero(sizes >= max(200, sizes.max() * 0.03))[0])
        if m.sum() >= min_area * alpha.sum():
            masks.append(m)
    masks.sort(key=lambda m: -m.sum())
    masks = masks[:max_people]
    if len(masks) < 2:
        return []
    # unclaimed subject pixels (between masks) go to the nearest person
    claimed = np.any(masks, axis=0)
    rest = alpha & ~claimed
    if rest.any():
        dist = np.stack([ndimage.distance_transform_edt(~m) for m in masks])
        near = dist.argmin(0)
        masks = [m | (rest & (near == i)) for i, m in enumerate(masks)]
    return masks


def front_order(masks):
    """Depth rank per person (0 = furthest back). Where two people's outlines overlap after completion,
    the one whose pixels are visible there is in front; feet lower in the photo also mean closer."""
    n = len(masks)
    score = np.zeros(n)
    full = [amodal_mask(m, [masks[j] for j in range(n) if j != i]) for i, m in enumerate(masks)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            both = full[i] & full[j]
            if both.sum() > 50:
                score[i] += (masks[i] & both).sum() - (masks[j] & both).sum()
        ys = np.nonzero(masks[i])[0]
        score[i] += 1e-3 * ys.max()
    return list(np.argsort(np.argsort(score)))


def amodal_mask(mask, others, close_frac=0.08):
    """Guess the person's full outline: close gaps that are covered by other people."""
    ys, xs = np.nonzero(mask)
    h = ys.max() - ys.min() + 1
    r = max(3, int(h * close_frac))
    occl = np.any(others, axis=0) if others else np.zeros_like(mask)
    if not occl.any():
        return mask
    st = ndimage.generate_binary_structure(2, 1)
    closed = ndimage.binary_fill_holes(ndimage.binary_closing(mask, structure=st, iterations=r))
    # a body hidden behind someone shows above and below them (head / legs): bridge those columns
    # (and rows) where they pass behind the person in front
    span = np.zeros_like(mask)
    cols = np.nonzero(mask.any(0))[0]
    top = np.argmax(mask, 0)
    bot = mask.shape[0] - 1 - np.argmax(mask[::-1], 0)
    for x in cols:
        span[top[x]:bot[x] + 1, x] = True
    rows = np.nonzero(mask.any(1))[0]
    left = np.argmax(mask, 1)
    right = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], 1)
    for y in rows:
        span[y, left[y]:right[y] + 1] = True
    hidden = (closed | span) & occl
    full = mask | hidden
    full = ndimage.binary_opening(ndimage.binary_closing(full, iterations=3), iterations=3) | mask
    # round off the straight cuts the column bridging leaves (a body has no box corners)
    soft = ndimage.gaussian_filter(full.astype(np.float32), sigma=max(2.0, h * 0.012)) > 0.5
    return ndimage.binary_fill_holes((soft & (mask | occl)) | mask)


def person_image(rgba, mask, others):
    """RGBA of one person: visible pixels as in the photo, hidden parts filled (for the shape model).
    Returns (completed RGBA, visible-only RGBA, completed mask)."""
    import cv2
    arr = np.asarray(rgba.convert("RGBA")).copy()
    full = amodal_mask(mask, others)
    hidden = full & ~mask
    rgb = arr[..., :3].copy()
    if hidden.any():
        rgb = cv2.inpaint(np.ascontiguousarray(rgb), (hidden * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    comp = np.dstack([rgb, full * 255]).astype(np.uint8)
    vis = np.dstack([arr[..., :3], mask * 255]).astype(np.uint8)
    return Image.fromarray(comp), Image.fromarray(vis), full


def _bbox(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _silhouette_iou(v, mask_crop, res=128):
    """IoU between the mesh's front projection (x right, y up) and the person's outline crop."""
    h, w = mask_crop.shape
    s = res / max(h, w)
    th, tw = max(2, int(h * s)), max(2, int(w * s))
    ref = np.asarray(Image.fromarray(mask_crop.astype(np.uint8) * 255).resize((tw, th))) > 127
    x, y = v[:, 0], v[:, 1]
    u = ((x - x.min()) / max(np.ptp(x), 1e-9) * (tw - 1)).astype(int)
    r = ((y.max() - y) / max(np.ptp(y), 1e-9) * (th - 1)).astype(int)
    img = np.zeros((th, tw), bool)
    img[r, u] = True
    img = ndimage.binary_closing(ndimage.binary_dilation(img, iterations=1), iterations=2)
    img = ndimage.binary_fill_holes(img)
    return (img & ref).sum() / max((img | ref).sum(), 1)


def camera_sign(mesh, mask_crop):
    """+1 if the photo's front camera looks from +z (image right = +x), -1 if from -z (image right = -x).
    Decided by which mirror of the mesh's front projection matches the person's outline better."""
    v = np.asarray(mesh.vertices)
    a = _silhouette_iou(v, mask_crop)
    b = _silhouette_iou(v * [-1, 1, 1], mask_crop)
    return (1 if a >= b else -1), max(a, b)


def place(meshes, full_masks, order, sign, gap_frac=0.01):
    """Scale and move each person's mesh into a common frame matching the photo: x/y from where the
    person sits in the image (pixel units, y up), depth so that people in front are closer to the camera
    without intersecting the people behind them. Returns 4x4 transforms (one per mesh, mesh frame ->
    common frame, then normalised so the whole group spans about [-0.95, 0.95])."""
    mats = []
    for mesh, m in zip(meshes, full_masks):
        x0, y0, x1, y1 = _bbox(m)
        lo, hi = mesh.bounds
        k = (y1 - y0) / max(hi[1] - lo[1], 1e-9)  # height in the photo decides the scale
        tx = sign * ((x0 + x1) / 2) - k * (lo[0] + hi[0]) / 2  # image x -> world x (mirrored if camera at -z)
        ty = -y1 - k * lo[1]  # bottom edge where the photo has it
        mats.append(np.array([[k, 0, 0, tx], [0, k, 0, ty], [0, 0, k, 0], [0, 0, 0, 1]], float))
    V = [(np.c_[np.asarray(mesh.vertices), np.ones(len(mesh.vertices))] @ M.T)[:, :3] for mesh, M in zip(meshes, mats)]
    # depth: walk from the back person to the front, pushing each one just in front of everyone behind
    gap = gap_frac * max(np.ptp(v[:, 1]) for v in V)
    done = []
    for i in sorted(range(len(V)), key=lambda i: order[i]):
        vi = V[i]
        dz = -vi[:, 2].mean()
        vi[:, 2] += dz
        push = 0.0
        for j in done:
            vj = V[j]
            xlo, xhi = max(vi[:, 0].min(), vj[:, 0].min()), min(vi[:, 0].max(), vj[:, 0].max())
            ylo, yhi = max(vi[:, 1].min(), vj[:, 1].min()), min(vi[:, 1].max(), vj[:, 1].max())
            if xlo >= xhi or ylo >= yhi:
                continue
            si = (vi[:, 0] > xlo) & (vi[:, 0] < xhi) & (vi[:, 1] > ylo) & (vi[:, 1] < yhi)
            sj = (vj[:, 0] > xlo) & (vj[:, 0] < xhi) & (vj[:, 1] > ylo) & (vj[:, 1] < yhi)
            if si.sum() < 10 or sj.sum() < 10:
                continue
            # the camera is on the +z*sign side: i must be fully in front of j where they overlap
            push = max(push, (vj[sj, 2] * sign).max() - (vi[si, 2] * sign).min() + gap)
        vi[:, 2] += sign * push
        mats[i][2, 3] += dz + sign * push
        done.append(i)
    allv = np.vstack(V)
    c = (allv.min(0) + allv.max(0)) / 2
    s = 1.9 / max(np.ptp(allv, axis=0).max(), 1e-9)
    G = np.array([[s, 0, 0, -s * c[0]], [0, s, 0, -s * c[1]], [0, 0, s, -s * c[2]], [0, 0, 0, 1]], float)
    return [G @ M for M in mats]
