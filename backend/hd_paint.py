"""Forma3D's sharper Hunyuan3D-Paint: make the textured model look like the user's photo.

Changes to Tencent's texture pipeline:
  1. Photo views: the AI-drawn front view is replaced by the user's own photo (and the back view by a
     back photo, when one is given). Each photo is fitted onto the model's silhouette by a small
     scale/shift search that maximises overlap, its edge is trimmed to drop leftover background, and
     it is only baked onto surfaces that face the camera (no streaks on the sides).
  2. Upscaling (FORMA3D_SUPERRES=esrgan): the remaining AI views are upscaled x4 with Real-ESRGAN
     instead of being stretched from their small size, so sides and back are sharper.
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _silhouette(normal_map, size):
    nm = np.asarray(normal_map.convert("RGB").resize(size, Image.NEAREST))
    return ~np.all(nm >= 250, axis=-1)


def fit_photo(alpha, sil, res=192):
    """Find the box (x0, y0, x1, y1) in silhouette pixels where the photo's subject overlaps best."""
    H, W = sil.shape
    k = res / max(H, W)
    s_small = np.asarray(Image.fromarray(sil.astype(np.uint8) * 255).resize((max(1, int(W * k)), max(1, int(H * k))))) > 127
    sx0, sy0, sx1, sy1 = _bbox(sil)
    ix0, iy0, ix1, iy1 = _bbox(alpha)
    crop = Image.fromarray(alpha[iy0:iy1, ix0:ix1].astype(np.uint8) * 255)
    bw, bh = (sx1 - sx0) * k, (sy1 - sy0) * k
    best = (-1.0, (sx0, sy0, sx1, sy1))
    for sw in np.linspace(0.9, 1.1, 9):
        for sh in np.linspace(0.9, 1.1, 9):
            w, h = max(2, int(round(bw * sw))), max(2, int(round(bh * sh)))
            m = np.asarray(crop.resize((w, h))) > 127
            cx, cy = (sx0 + sx1) / 2 * k, (sy0 + sy1) / 2 * k
            for dx in np.linspace(-0.06, 0.06, 7) * bw:
                for dy in np.linspace(-0.06, 0.06, 7) * bh:
                    x0, y0 = int(round(cx - w / 2 + dx)), int(round(cy - h / 2 + dy))
                    canvas = np.zeros_like(s_small)
                    ax0, ay0 = max(0, x0), max(0, y0)
                    ax1, ay1 = min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
                    if ax1 <= ax0 or ay1 <= ay0:
                        continue
                    canvas[ay0:ay1, ax0:ax1] = m[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
                    inter = np.logical_and(canvas, s_small).sum()
                    iou = inter / max(1, np.logical_or(canvas, s_small).sum())
                    if iou > best[0]:
                        best = (iou, (x0 / k, y0 / k, (x0 + w) / k, (y0 + h) / k))
    return best[1], best[0]


def decontaminate(rgba, band=3):
    """Replace the colour of edge pixels (soft alpha or within `band` px of the edge) by the colour of
    the nearest solid interior pixel, so leftover background halo (often pink/red after a cut-out)
    can't be baked onto the model, without shrinking thin details like fingers."""
    arr = np.asarray(rgba.convert("RGBA")).copy()
    a = arr[..., 3]
    solid = a > 250
    if solid.sum() < 100:
        return rgba
    core = ndimage.binary_erosion(solid, iterations=band)
    if core.sum() < 100:
        core = solid
    _, (iy, ix) = ndimage.distance_transform_edt(~core, return_indices=True)
    edge = (a > 0) & ~core
    arr[..., :3][edge] = arr[iy[edge], ix[edge], :3]
    return Image.fromarray(arr)


def depth_edges(position_map, size, jump=6):
    """Pixels where the surface jumps in depth (one body part in front of another), from the rendered
    position map. Photo and mesh never line up exactly there, so one person's colours would bleed onto
    the other: those bands are left to the AI view."""
    pm = np.asarray(position_map.convert("RGB").resize(size, Image.NEAREST)).astype(np.int16)
    fg = ~np.all(pm >= 250, axis=-1)
    d = np.zeros(pm.shape[:2], np.int16)
    d[:, 1:] = np.maximum(d[:, 1:], np.abs(pm[:, 1:] - pm[:, :-1]).max(-1))
    d[1:, :] = np.maximum(d[1:, :], np.abs(pm[1:] - pm[:-1]).max(-1))
    inner = ndimage.binary_erosion(fg, iterations=2)  # outline vs background is handled elsewhere
    return (d > jump) & inner


def match_palette(view, normal_map, photo, lum=0.5):
    """Make an AI-drawn view use the photo's colours: its saturation distribution is matched to the
    photo's (no invented red fists on a mostly grey outfit), and brightness is pulled halfway towards
    the photo's (no darker back)."""
    W, H = view.size
    sil = _silhouette(normal_map, (W, H))
    p = np.asarray(photo.convert("RGBA"))
    pa = p[..., 3] > 127
    if sil.sum() < 500 or pa.sum() < 500:
        return view
    hsv_v = np.asarray(view.convert("RGB").convert("HSV")).astype(np.float32)
    hsv_p = np.asarray(Image.fromarray(p[..., :3]).convert("HSV")).astype(np.float32)[pa]
    q = np.linspace(0, 100, 257)

    def cdf_map(src, ref):
        sq, rq = np.percentile(src, q), np.percentile(ref, q)
        sq = np.maximum.accumulate(sq + np.arange(len(sq)) * 1e-4)
        return np.interp(src, sq, rq)

    out = hsv_v.copy()
    out[..., 1][sil] = cdf_map(hsv_v[..., 1][sil], hsv_p[:, 1])
    out[..., 2][sil] = (1 - lum) * hsv_v[..., 2][sil] + lum * cdf_map(hsv_v[..., 2][sil], hsv_p[:, 2])
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "HSV").convert("RGB")


def align_photo(photo, normal_map, generated, position_map=None, fit_alpha=None):
    """Paste the photo onto the generated view, fitted to the mesh silhouette. Returns (image, overlap 0..1).
    fit_alpha: the person's full outline (same size as photo) when the photo only shows part of them
    (someone in front hides the rest): the fit uses the full outline, only visible pixels are pasted."""
    W, H = generated.size
    sil = _silhouette(normal_map, (W, H))
    src = decontaminate(photo.convert("RGBA"), band=max(2, round(max(photo.size) / 300)))
    alpha = np.asarray(src)[..., 3] > 127
    fit = alpha if fit_alpha is None else np.asarray(fit_alpha, bool)
    if sil.sum() < 100 or alpha.sum() < 100:
        return generated.convert("RGB").resize((W, H)), 0.0
    (x0, y0, x1, y1), iou = fit_photo(fit, sil)
    ix0, iy0, ix1, iy1 = _bbox(fit)
    x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
    crop = src.crop((ix0, iy0, ix1, iy1)).resize((max(2, x1 - x0), max(2, y1 - y0)), Image.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(crop, (x0, y0))
    ca = np.asarray(canvas)
    keep = (ca[..., 3] > 200) & sil
    # edge colours were already cleaned (decontaminate), so only a light trim where photo and mesh disagree
    keep = ndimage.binary_erosion(keep, iterations=max(2, W // 512))
    if position_map is not None:
        edges = depth_edges(position_map, (W, H))
        keep &= ~ndimage.binary_dilation(edges, iterations=max(2, W // 256))
    alpha_f = ndimage.gaussian_filter(keep.astype(np.float32), sigma=max(1.0, W / 1400))[..., None]
    gen = np.asarray(generated.convert("RGB").resize((W, H)), dtype=np.float32)
    out = gen * (1 - alpha_f) + ca[..., :3].astype(np.float32) * alpha_f
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), float(iou)


# kept for older callers
def align_front(original, normal_map, generated):
    return align_photo(original, normal_map, generated)


def load_painter(subfolder=None):
    import torch
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap

    class Forma3DPaint(Hunyuan3DPaintPipeline):
        front_weight = float(os.environ.get("FORMA3D_FRONT_WEIGHT", "2.0"))
        photo_min_cos = float(os.environ.get("FORMA3D_PHOTO_MIN_COS", "0.45"))
        superres = os.environ.get("FORMA3D_SUPERRES", "")
        palette = os.environ.get("FORMA3D_PALETTE", "1") != "0"
        upscaler = None
        photo_idx = ()

        def _upscale(self, img):
            if self.superres != "esrgan" or max(img.size) > 768:
                return img
            try:
                if self.upscaler is None:
                    from esrgan import Upscaler
                    self.upscaler = Upscaler(os.environ.get("FORMA3D_ESRGAN", "RealESRGAN_x4plus.pth"))
                    print("[paint] Real-ESRGAN upscaler ready", flush=True)
                return self.upscaler(img)
            except Exception as e:  # missing weights, out of memory...: continue without it
                print("[paint] upscaling off:", e, flush=True)
                self.superres = ""
                return img

        def bake_from_multiview(self, views, camera_elevs, camera_azims, view_weights, method="fast"):
            textures, weights = [], []
            for k, (view, elev, azim, w) in enumerate(zip(views, camera_elevs, camera_azims, view_weights)):
                tex, cos, _ = self.render.back_project(view, elev, azim)
                cos = cos.clamp(min=0)
                if k in self.photo_idx:  # photos only on surfaces that face the camera
                    cos = torch.where(cos > self.photo_min_cos, cos, torch.zeros_like(cos)) ** 6
                else:
                    cos = cos ** self.config.bake_exp
                textures.append(tex)
                weights.append(w * cos)
            texture, trust = self.render.fast_bake_texture(textures, weights)
            return texture, trust > 1e-8

        def __call__(self, mesh, image, back=None, photo=None):
            """image: what the AI sees (for one person of a group: their completed cut-out);
            photo: what gets pasted on the front (default: image; for a group: only their visible pixels)."""
            original = image if isinstance(image, Image.Image) else Image.open(image)
            fit_alpha = None
            if photo is not None:
                photo = photo if isinstance(photo, Image.Image) else Image.open(photo)
                if original.mode == "RGBA" and photo.size == original.size:
                    fit_alpha = np.asarray(original)[..., 3] > 127
            prompt = self.models["delight_model"](self.recenter_image(original))
            mesh = mesh_uv_wrap(mesh)
            self.render.load_mesh(mesh)
            elevs, azims = self.config.candidate_camera_elevs, self.config.candidate_camera_azims
            weights = list(self.config.candidate_view_weights)
            normal_maps = self.render_normal_multiview(elevs, azims, use_abs_coor=True)
            position_maps = self.render_position_multiview(elevs, azims)
            camera_info = [(((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[elev] +
                           {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev] for azim, elev in zip(azims, elevs)]
            print("[paint] drawing 6 views", flush=True)
            views = self.models["multiview_model"]([prompt], normal_maps + position_maps, camera_info)
            size = (self.config.render_size, self.config.render_size)
            photos = {}
            if original.mode == "RGBA":
                photos[(0, 0)] = ((photo if photo is not None else original).convert("RGBA"), self.front_weight)
            if back is not None:
                b = back if isinstance(back, Image.Image) else Image.open(back)
                if b.mode == "RGBA":
                    photos[(0, 180)] = (b, 1.0)
            idx = []
            for i in range(len(views)):
                key = (elevs[i], azims[i])
                if key in photos and key not in [(elevs[j], azims[j]) for j in idx]:
                    views[i], iou = align_photo(photos[key][0], normal_maps[i], views[i].resize(size), position_maps[i],
                                                fit_alpha=fit_alpha if key == (0, 0) else None)
                    weights[i] = max(weights[i], 0.5) * photos[key][1]
                    idx.append(i)
                    print(f"[paint] {'front' if key == (0, 0) else 'back'} photo applied (fit {iou:.0%})", flush=True)
                else:
                    views[i] = self._upscale(views[i]).resize(size, Image.LANCZOS)
                    if self.palette and original.mode == "RGBA":
                        views[i] = match_palette(views[i], normal_maps[i], original)
            self.photo_idx = tuple(idx)
            texture, mask = self.bake_from_multiview(views, elevs, azims, weights, method=self.config.merge_method)
            texture = self.texture_inpaint(texture, (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
            self.render.set_texture(texture)
            return self.render.save_mesh()

    sub = subfolder or os.environ.get("FORMA3D_PAINT_SUBFOLDER", "hunyuan3d-paint-v2-0-turbo")
    with torch.inference_mode():
        pipe = Forma3DPaint.from_pretrained("tencent/Hunyuan3D-2", subfolder=sub)
    size = int(os.environ.get("FORMA3D_TEX_SIZE", "0") or 0)
    if size and size != pipe.config.texture_size:  # sharper texture for the 2M / 3M models
        try:
            from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender
            pipe.config.texture_size = size
            pipe.render = MeshRender(default_resolution=pipe.config.render_size, texture_size=size)
            print(f"[paint] texture {size}x{size}", flush=True)
        except Exception as e:
            print("[paint] keeping default texture size:", e, flush=True)
    return pipe
