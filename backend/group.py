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


_SAM = None


def _sample_points(mask, k, rng):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    idx = rng.choice(len(xs), size=min(k, len(xs)), replace=False)
    return [[float(xs[i]), float(ys[i])] for i in idx]


def _sam_refine(rgb, boxes, coarse, device, k=6, hints=()):
    """Per-person probability maps (N x H x W) from SAM, or None. Each person is prompted with their box,
    points inside their own body (from the coarse masks, eroded) and points inside the other people
    (negative), so SAM separates touching / overlapping bodies; the result is kept near the coarse mask."""
    import os
    import torch
    global _SAM
    name = os.environ.get("FORMA3D_SAM", "facebook/sam-vit-large")
    if name in ("", "0"):
        return None
    if _SAM is None:
        from transformers import SamModel, SamProcessor
        _SAM = (SamProcessor.from_pretrained(name), SamModel.from_pretrained(name).eval().to(device))
    proc, model = _SAM
    rng = np.random.default_rng(0)
    n, (H, W) = len(boxes), coarse.shape[1:]
    owner = coarse.argmax(0)
    cores = []
    for i in range(n):
        m = (coarse[i] > 0.6) & (owner == i)
        e = ndimage.binary_erosion(m, iterations=max(2, int(0.02 * max(H, W))))
        cores.append(e if e.sum() > 50 else m)
    pts, lbl = [], []
    hints = [(int(i), float(x), float(y)) for i, x, y in hints if 0 <= int(i) < n]
    for i in range(n):
        pos = _sample_points(cores[i], k, rng) + [[x, y] for j, x, y in hints if j == i]
        neg = sum((_sample_points(cores[j] & (np.arange(W)[None] >= boxes[i][0]) & (np.arange(W)[None] <= boxes[i][2])
                                  & (np.arange(H)[:, None] >= boxes[i][1]) & (np.arange(H)[:, None] <= boxes[i][3]),
                                  max(2, k // max(1, n - 1)), rng) for j in range(n) if j != i), [])
        neg += [[x, y] for j, x, y in hints if j != i]
        p, l = pos + neg, [1] * len(pos) + [0] * len(neg)
        pts.append(p)
        lbl.append(l)
    L = max(len(p) for p in pts)
    for p, l in zip(pts, lbl):  # same number of points per box: repeat the first positive point
        while len(p) < L:
            p.append(p[0])
            l.append(1)
    inputs = proc(Image.fromarray(rgb), input_boxes=[[[float(v) for v in b] for b in boxes]],
                  input_points=[pts], input_labels=[lbl], return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(**inputs, multimask_output=True)
    logits = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
                                                     inputs["reshaped_input_sizes"].cpu(), binarize=False)[0]
    best = out.iou_scores[0].cpu().argmax(-1)
    prob = torch.sigmoid(torch.stack([logits[i, best[i]] for i in range(n)]).float()).numpy()
    # SAM may not wander far from where the detector saw the person
    gate = np.stack([ndimage.binary_dilation(coarse[i] > 0.3, iterations=max(3, int(0.03 * max(H, W)))) for i in range(n)])
    yy, xx = np.mgrid[:H, :W]
    for j, x, y in hints:  # a click also opens the area around it to that person (and boosts it there)
        r = 0.12 * max(H, W)
        near = (xx - x) ** 2 + (yy - y) ** 2 < r * r
        gate[j] |= near
        prob[j] = np.where(near, np.maximum(prob[j], prob[j] * 1.5), prob[j])
    return prob * gate


def enhance(rgb, alpha=None, log=print):
    """A clearer copy of a dull photo for the people finder (not for the model's colours): lift dark or flat
    images with local contrast (CLAHE on lightness), a gentle gamma and a little sharpening."""
    import cv2
    sel = alpha if alpha is not None and alpha.any() else np.ones(rgb.shape[:2], bool)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0][sel].astype(np.float32) / 255
    mean, spread = float(L.mean()), float(np.percentile(L, 95) - np.percentile(L, 5))
    if mean > 0.38 and spread > 0.45:
        return rgb, False
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(np.ascontiguousarray(lab[..., 0]))
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255
    if mean < 0.38:
        out = out ** 0.75
    blur = cv2.GaussianBlur(out, (0, 0), 2.0)
    out = np.clip(out + 0.6 * (out - blur), 0, 1)
    log(f"[group] photo was dull (brightness {mean:.2f}, contrast {spread:.2f}): enhanced for finding people")
    return (out * 255).astype(np.uint8), True


LAST_DETECT = ''  # what the person detector saw in the last call, so the studio can say why it found fewer than two


def split_people(rgba, max_people=4, min_score=0.6, min_area=0.04, device=None, hints=()):
    """Return a list of person masks (bool HxW, largest first) that tile the subject's alpha, or [] if the
    image holds fewer than two people. Each subject pixel goes to the person with the highest mask score.
    hints: user clicks (person number in largest-first order, x, y) saying "this pixel belongs to that person"."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rgba = rgba.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[..., 3] > 127
    rgb = np.where(alpha[..., None], arr[..., :3], 255).astype(np.uint8)
    rgb, _ = enhance(rgb, alpha)
    rgb = np.where(alpha[..., None], rgb, 255).astype(np.uint8)
    with torch.inference_mode():
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
        out = _detector(device)([x])[0]
    keep = (out["labels"] == 1) & (out["scores"] >= min_score)
    global LAST_DETECT
    seen = [round(float(v), 2) for v, l in zip(out["scores"], out["labels"]) if int(l) == 1]
    LAST_DETECT = f'person detector scores {seen[:6]} (needs two above {min_score})'
    probs = out["masks"][keep][:, 0].float().cpu().numpy()  # N x H x W in [0, 1]
    if len(probs) < 2:
        return []
    boxes = out["boxes"][keep].float().cpu().numpy()
    # person numbers are largest-first everywhere (also for the user's click hints)
    big = np.argsort(-((probs > 0.5) & alpha[None]).sum((1, 2)))[:max_people]
    probs, boxes = probs[big], boxes[big]
    # Mask R-CNN masks are coarse (28 x 28 per person) and give dark clothing to the wrong person where
    # bodies overlap; SAM, prompted with each person's box, draws full-resolution outlines
    try:
        sharp = _sam_refine(rgb, boxes, probs * alpha[None], device, hints=hints)
        if sharp is not None:
            probs = sharp
    except Exception as e:
        print("[group] SAM refinement skipped:", repr(e), flush=True)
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


SD_PROMPT = ("full body photo of the same {who}, complete body with both arms and both legs, same clothes and outfit, "
             "same hair, same skin, natural human proportions, plain white background, photorealistic, sharp, high detail")
SD_NEGATIVE = ("another person, second person, extra arms, extra legs, extra hands, extra fingers, duplicate, deformed, "
               "mannequin, statue, text, watermark, blurry, cropped, cut off")
# who the person is, for the completion prompt (a child's hidden legs should be a child's legs)
WHO = ["adult man", "adult woman", "elderly man", "elderly woman", "teenage boy", "teenage girl",
       "young boy", "young girl", "toddler", "baby"]


class Inpainter:
    """Free generative fill for body parts hidden behind someone: SDXL inpainting (1024 px) when it fits,
    else Stable Diffusion 1.5 inpainting (512 px)."""

    def __init__(self, device="cuda", model=None):
        import os
        import torch
        self.device, self.who = device, "person"
        model = model or os.environ.get("FORMA3D_INPAINT", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
        dtype = torch.float16 if device == "cuda" else torch.float32
        if "xl" in model.lower():
            from diffusers import AutoencoderKL, AutoPipelineForInpainting
            kw = {}
            try:  # the stock SDXL VAE overflows in fp16 (black images); this one is the fixed copy
                kw["vae"] = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
            except Exception:
                pass
            try:
                self.pipe = AutoPipelineForInpainting.from_pretrained(model, torch_dtype=dtype, variant="fp16", **kw)
            except Exception:
                self.pipe = AutoPipelineForInpainting.from_pretrained(model, torch_dtype=dtype, **kw)
            self.res, self.strength, self.steps = 1024, 0.95, 28
        else:
            from diffusers import StableDiffusionInpaintPipeline
            kw = dict(safety_checker=None, requires_safety_checker=False)
            try:
                self.pipe = StableDiffusionInpaintPipeline.from_pretrained(model, torch_dtype=dtype, variant="fp16", **kw)
            except Exception:
                self.pipe = StableDiffusionInpaintPipeline.from_pretrained(model, torch_dtype=dtype, **kw)
            self.res, self.strength, self.steps = 512, 0.85, 30
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, image, mask, seed=0, steps=None, strength=None):
        import torch
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        with torch.inference_mode():
            return self.pipe(prompt=SD_PROMPT.format(who=self.who), negative_prompt=SD_NEGATIVE, image=image,
                             mask_image=mask, num_inference_steps=steps or self.steps, guidance_scale=6.5,
                             strength=strength or self.strength, generator=g,
                             width=self.res, height=self.res).images[0]


def classify_people(crops, device="cuda"):
    """Zero-shot (CLIP) who each person is: man / woman / boy / girl / child... -> list of WHO labels."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-large-patch14"
    model, proc = CLIPModel.from_pretrained(name).eval().to(device), CLIPProcessor.from_pretrained(name)
    texts = [f"a photo of {'an' if w[0] in 'aeiou' else 'a'} {w}" for w in WHO]
    imgs = []
    for c in crops:  # on white, so the transparent background does not read as black clothing
        c = c.convert("RGBA")
        bg = Image.new("RGBA", c.size, (255, 255, 255, 255))
        imgs.append(Image.alpha_composite(bg, c).convert("RGB"))
    with torch.inference_mode():
        inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
        prob = model(**inp).logits_per_image.softmax(-1).cpu().numpy()
    del model
    # decide sex and age group separately (summed over the labels), and only call someone a child or elderly
    # when CLIP is clearly sure: a wrong "girl" would draw a child's legs on a woman
    male = np.array([w.endswith(("man", "boy")) for w in WHO])
    child = np.array([w in ("young boy", "young girl", "toddler", "baby") for w in WHO])
    old = np.array([w.startswith("elderly") for w in WHO])
    out = []
    for p in prob:
        sex = "man" if p[male].sum() >= p[~male].sum() else "woman"
        conf = max(p[male].sum(), p[~male].sum())
        if p[child].sum() > 0.6:
            who = "baby" if p[WHO.index("baby")] + p[WHO.index("toddler")] > 0.5 else ("young boy" if sex == "man" else "young girl")
        elif p[old].sum() > 0.5:
            who = "elderly " + sex
        else:
            who = "adult " + sex
        out.append((who, float(conf)))
    return out


def occluded(mask, others):
    """How much of a person's outline runs along someone else (0..1): touching means likely hidden behind them."""
    if not others:
        return 0.0
    occl = np.any(others, axis=0)
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    return float((ndimage.binary_dilation(edge, iterations=4) & occl).sum() / max(1, ndimage.binary_dilation(edge, iterations=4).sum()))


def person_image(rgba, mask, others, inpaint=None, rembg=None, seed=0):
    """RGBA of one person: visible pixels as in the photo, hidden parts filled (for the shape model).
    With `inpaint` (Inpainter) and `rembg` (RGB -> RGBA cut-out) the hidden body is drawn by a generative
    model and the outline comes from cutting the completed picture out again; otherwise the outline is
    guessed geometrically and the colours are smudged in (OpenCV).
    Returns (completed RGBA, visible-only RGBA, completed mask)."""
    import cv2
    arr = np.asarray(rgba.convert("RGBA")).copy()
    H, W = mask.shape
    guess = amodal_mask(mask, others)
    occl = np.any(others, axis=0) if others else np.zeros_like(mask)
    hidden = guess & ~mask
    if inpaint is not None and rembg is not None and (hidden.sum() > 0.03 * mask.sum() or occluded(mask, others) > 0.15):
        try:
            ys, xs = np.nonzero(guess)
            h = ys.max() - ys.min() + 1
            # where the generator may draw: wherever someone in front covers the area this person's body could
            # reach (their visible width plus a margin, from their top down to the feet of whoever covers them).
            # A tight region around the geometric guess left only fragments (a torso with no hips or legs).
            vx0, vy0, vx1, vy1 = _bbox(mask)
            vw = vx1 - vx0 + 1
            reach = np.zeros_like(mask)
            oy1 = _bbox(occl)[3] if occl.any() else vy1
            reach[vy0:max(vy1, oy1) + 1, max(0, vx0 - vw // 2):min(W, vx1 + vw // 2 + 1)] = True
            region = (reach & ndimage.binary_dilation(occl, iterations=3)) | hidden
            region &= ~mask
            guess = guess | (region & ndimage.binary_dilation(guess, iterations=max(3, int(0.25 * h))))
            x0, y0, x1, y1 = _bbox(guess | region)
            side = int(max(x1 - x0, y1 - y0) * 1.1)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            bx0, by0 = cx - side // 2, cy - side // 2
            canvas = np.full((side, side, 3), 255, np.uint8)
            cmask = np.zeros((side, side), bool)
            # start from a smooth colour fill that continues the visible clothes inside the guessed outline
            # (white elsewhere), so the generator refines a body instead of inventing from blank space
            seed_rgb = cv2.inpaint(np.ascontiguousarray(np.where(mask[..., None], arr[..., :3], 255).astype(np.uint8)),
                                   ((guess & ~mask) * 255).astype(np.uint8), 9, cv2.INPAINT_TELEA)
            vis_rgb = np.where((mask | guess)[..., None], seed_rgb, 255).astype(np.uint8)
            sx0, sy0, sx1, sy1 = max(0, bx0), max(0, by0), min(W, bx0 + side), min(H, by0 + side)
            canvas[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0] = vis_rgb[sy0:sy1, sx0:sx1]
            cmask[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0] = region[sy0:sy1, sx0:sx1]
            res = getattr(inpaint, "res", 512)
            out = inpaint(Image.fromarray(canvas).resize((res, res), Image.LANCZOS),
                          Image.fromarray(ndimage.binary_dilation(cmask, iterations=2).astype(np.uint8) * 255).resize((res, res)),
                          seed=seed)
            out = np.asarray(out.convert("RGB").resize((side, side), Image.LANCZOS))
            filled = np.where(cmask[..., None], out, canvas)
            cut = np.asarray(rembg(Image.fromarray(filled)).convert("RGBA"))[..., 3] > 127
            vis_c = np.zeros((side, side), bool)
            vis_c[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0] = mask[sy0:sy1, sx0:sx1]
            full_c = ndimage.binary_fill_holes((cut & (cmask | vis_c)) | vis_c)
            lab, n = ndimage.label(full_c)  # keep the part attached to the visible person
            if n > 1:
                keep = np.unique(lab[vis_c & (lab > 0)])
                full_c = np.isin(lab, keep)
            full = mask.copy()
            full[sy0:sy1, sx0:sx1] |= full_c[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0]
            rgb = arr[..., :3].copy()
            fc = filled[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0]
            sub = full[sy0:sy1, sx0:sx1] & ~mask[sy0:sy1, sx0:sx1]
            rgb[sy0:sy1, sx0:sx1][sub] = fc[sub]
            comp = np.dstack([rgb, full * 255]).astype(np.uint8)
            vis = np.dstack([arr[..., :3], mask * 255]).astype(np.uint8)
            return Image.fromarray(comp), Image.fromarray(vis), full
        except Exception as e:  # out of memory, missing weights...: fall back to the geometric guess
            print("[group] generative completion failed, using the geometric guess:", repr(e), flush=True)
    rgb = arr[..., :3].copy()
    if hidden.any():
        rgb = cv2.inpaint(np.ascontiguousarray(rgb), (hidden * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    comp = np.dstack([rgb, guess * 255]).astype(np.uint8)
    vis = np.dstack([arr[..., :3], mask * 255]).astype(np.uint8)
    return Image.fromarray(comp), Image.fromarray(vis), guess


def front_depth(px, py, toward, normals_toward, mask, cell=4):
    """Median depth (towards the camera) of the frontmost, camera-facing surface over a mask's pixels."""
    H, W = mask.shape
    ok = (normals_toward > 0.3) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
    if ok.sum() < 20:
        return None
    gx, gy = (px[ok] // cell).astype(int), (py[ok] // cell).astype(int)
    gw, gh = W // cell + 1, H // cell + 1
    best = np.full(gw * gh, -np.inf)
    np.maximum.at(best, gy * gw + gx, toward[ok])
    m = np.asarray(Image.fromarray(ndimage.binary_erosion(mask, iterations=2).astype(np.uint8) * 255)
                   .resize((gw, gh), Image.BOX)) > 200
    vals = best.reshape(gh, gw)[m]
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if len(vals) >= 10 else None


def joint_depths(joint, alpha, masks, sign):
    """Where the whole-scene model puts each person in depth (pixel units, bigger = closer to the camera),
    measured on the surface you see in the photo. None for a person it can't measure."""
    v = np.asarray(joint.vertices, float)
    n = np.asarray(joint.vertex_normals, float)
    ax0, ay0, ax1, ay1 = _bbox(alpha)
    X = sign * v[:, 0]
    s = (ay1 - ay0) / max(np.ptp(v[:, 1]), 1e-9)
    px = (X - X.min()) * s + ax0
    py = ay1 - (v[:, 1] - v[:, 1].min()) * s
    toward = sign * v[:, 2] * s
    return [front_depth(px, py, toward, sign * n[:, 2], m) for m in masks]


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


def _mesh_silhouette(v, sign, res=256):
    """Front-view silhouette of a mesh (x right as seen by the camera, y up) and its extent."""
    X, Y = sign * v[:, 0], v[:, 1]
    xmin, xmax, ymin, ymax = X.min(), X.max(), Y.min(), Y.max()
    s = res / max(xmax - xmin, ymax - ymin, 1e-9)
    w, h = max(2, int((xmax - xmin) * s) + 1), max(2, int((ymax - ymin) * s) + 1)
    img = np.zeros((h, w), bool)
    img[((ymax - Y) * s).astype(int).clip(0, h - 1), ((X - xmin) * s).astype(int).clip(0, w - 1)] = True
    img = ndimage.binary_fill_holes(ndimage.binary_closing(ndimage.binary_dilation(img, iterations=1), iterations=2))
    return img, (xmin, xmax, ymin, ymax)


def _fit_mesh(v, sign, full, res=200):
    """Uniform scale + shift that lays the mesh's front silhouette over the person's outline in the photo.
    Returns (k, left, top, iou): photo x = (sign*x - xmin)*k + left, photo y = (ymax - y)*k + top."""
    H, W = full.shape
    r = res / max(H, W)
    target = np.asarray(Image.fromarray(full.astype(np.uint8) * 255).resize((max(2, int(W * r)), max(2, int(H * r))))) > 127
    sil, (xmin, xmax, ymin, ymax) = _mesh_silhouette(v, sign)
    sil_img = Image.fromarray(sil.astype(np.uint8) * 255)
    x0, y0, x1, y1 = _bbox(full)
    k0 = (y1 - y0) / max(ymax - ymin, 1e-9)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    best = (-1.0, k0, x0, y0)
    for sc in np.linspace(0.86, 1.14, 11):
        k = k0 * sc
        w, h = (xmax - xmin) * k, (ymax - ymin) * k
        m = np.asarray(sil_img.resize((max(2, int(w * r)), max(2, int(h * r))))) > 127
        for dx in np.linspace(-0.1, 0.1, 11) * (y1 - y0):
            for dy in np.linspace(-0.06, 0.06, 7) * (y1 - y0):
                left, top = cx - w / 2 + dx, cy - h / 2 + dy
                ox, oy = int(round(left * r)), int(round(top * r))
                canvas = np.zeros_like(target)
                ax0, ay0 = max(0, ox), max(0, oy)
                ax1, ay1 = min(canvas.shape[1], ox + m.shape[1]), min(canvas.shape[0], oy + m.shape[0])
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                canvas[ay0:ay1, ax0:ax1] = m[ay0 - oy:ay1 - oy, ax0 - ox:ax1 - ox]
                iou = (canvas & target).sum() / max(1, (canvas | target).sum())
                if iou > best[0]:
                    best = (iou, k, left, top)
    iou, k, left, top = best
    return k, left, top, iou, (xmin, ymax)


def _depth_grid(V, sign, cell, shape):
    """Per photo cell: nearest (front) and furthest (back) depth of a mesh, larger = closer to the camera."""
    gx = (sign * V[:, 0] / cell).astype(int)
    gy = (-V[:, 1] / cell).astype(int)
    ok = (gx >= 0) & (gy >= 0) & (gx < shape[1]) & (gy < shape[0])
    d = sign * V[ok, 2]
    front = np.full(shape, -np.inf)
    back = np.full(shape, np.inf)
    np.maximum.at(front, (gy[ok], gx[ok]), d)
    np.minimum.at(back, (gy[ok], gx[ok]), d)
    return front, back


def place(meshes, full_masks, order, sign, gap_frac=0.004, log=print):
    """Scale and move each person's mesh into a common frame matching the photo: each mesh's front
    silhouette is fitted onto the person's outline (pixel units, y up), then people are stacked in depth
    from back to front so each one just touches, never passes through, the people behind them (checked
    per photo cell). Returns 4x4 transforms (mesh frame -> common frame, normalised to about +-0.95)."""
    H, W = full_masks[0].shape
    mats = []
    for mesh, m in zip(meshes, full_masks):
        k, left, top, iou, (xmin, ymax) = _fit_mesh(np.asarray(mesh.vertices), sign, m)
        log(f"[group] person fitted to the photo outline: {iou:.0%}")
        mats.append(np.array([[k, 0, 0, sign * (left - xmin * k)],
                              [0, k, 0, -(ymax * k + top)],
                              [0, 0, k, 0], [0, 0, 0, 1]], float))
    V = [(np.c_[np.asarray(mesh.vertices), np.ones(len(mesh.vertices))] @ M.T)[:, :3] for mesh, M in zip(meshes, mats)]
    cell = max(H, W) / 220
    shape = (int(H / cell) + 2, int(W / cell) + 2)
    gap = gap_frac * max(np.ptp(v[:, 1]) for v in V)
    placed = []
    for i in sorted(range(len(V)), key=lambda i: order[i]):
        vi = V[i]
        dz = -vi[:, 2].mean()
        vi[:, 2] += dz
        push = 0.0
        if placed:
            fi, bi = _depth_grid(vi, sign, cell, shape)
            need = []
            for j in placed:
                fj, _ = _depth_grid(V[j], sign, cell, shape)
                both = np.isfinite(bi) & np.isfinite(fj)
                if both.sum() >= 5:
                    need.append(np.percentile((fj - bi)[both], 98))
            if need:
                push = max(need) + gap  # may be negative: then the person moves back until they touch
        vi[:, 2] += sign * push
        mats[i][2, 3] += dz + sign * push
        placed.append(i)
    allv = np.vstack(V)
    c = (allv.min(0) + allv.max(0)) / 2
    s = 1.9 / max(np.ptp(allv, axis=0).max(), 1e-9)
    G = np.array([[s, 0, 0, -s * c[0]], [0, s, 0, -s * c[1]], [0, 0, s, -s * c[2]], [0, 0, 0, 1]], float)
    return [G @ M for M in mats]
