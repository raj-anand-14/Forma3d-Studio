"""Forma3D's sharper Hunyuan3D-Paint.

Two changes to Tencent's texture pipeline, both aimed at "looks like my photo":
  1. Photo front: the AI-drawn front view is replaced by the user's own photo, scaled onto the
     model's front silhouette, and given extra weight when baking. The front of the model then
     carries the real image at full resolution instead of a 512 px re-drawing.
  2. Optional upscaling (FORMA3D_SUPERRES=1): the other AI views are upscaled x4 with the
     Stable Diffusion x4 upscaler that Hunyuan ships but leaves switched off.
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def align_front(original, normal_map, generated):
    """Paste the user's photo onto the generated front view, fitted to the mesh silhouette.

    original: RGBA photo with the background removed. normal_map: front normal render
    (white background). generated: the AI's front view. Returns (image, coverage 0..1).
    """
    W, H = generated.size
    nm = np.asarray(normal_map.convert("RGB").resize((W, H), Image.NEAREST))
    sil = ~np.all(nm >= 250, axis=-1)
    src = original.convert("RGBA")
    a = np.asarray(src)[..., 3] > 127
    if sil.sum() < 100 or a.sum() < 100:
        return generated.convert("RGB").resize((W, H)), 0.0
    sx0, sy0, sx1, sy1 = _bbox(sil)
    ix0, iy0, ix1, iy1 = _bbox(a)
    crop = src.crop((ix0, iy0, ix1, iy1)).resize((sx1 - sx0, sy1 - sy0), Image.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(crop, (sx0, sy0))
    ca = np.asarray(canvas)
    keep = (ca[..., 3] > 127) & sil
    # stay away from the outline, where photo and mesh disagree most
    keep = ndimage.binary_erosion(keep, iterations=max(2, W // 300))
    alpha = ndimage.gaussian_filter(keep.astype(np.float32), sigma=max(1.0, W / 1024))[..., None]
    gen = np.asarray(generated.convert("RGB").resize((W, H)), dtype=np.float32)
    out = gen * (1 - alpha) + ca[..., :3].astype(np.float32) * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), float(keep.sum() / max(1, sil.sum()))


def load_painter(subfolder=None):
    import torch
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap

    class Forma3DPaint(Hunyuan3DPaintPipeline):
        front_weight = float(os.environ.get("FORMA3D_FRONT_WEIGHT", "2.0"))
        superres = os.environ.get("FORMA3D_SUPERRES") == "1"
        upscaler = None

        def _upscale(self, img):
            if not self.superres:
                return img
            try:
                if self.upscaler is None:
                    from hy3dgen.texgen.utils.imagesuper_utils import Image_Super_Net
                    self.upscaler = Image_Super_Net(self.config)
                return self.upscaler(img.convert("RGB").resize((512, 512)))
            except Exception as e:  # out of memory etc.: keep going without it
                print("[paint] upscaling off:", e, flush=True)
                self.superres = False
                return img

        def __call__(self, mesh, image):
            original = image if isinstance(image, Image.Image) else Image.open(image)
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
            for i in range(len(views)):
                views[i] = self._upscale(views[i]).resize(size)
            front = [i for i, (e, a) in enumerate(zip(elevs, azims)) if e == 0 and a == 0]
            if front and original.mode == "RGBA":
                i = front[0]
                views[i], cover = align_front(original, normal_maps[i], views[i])
                weights[i] *= self.front_weight
                print(f"[paint] photo front applied ({cover:.0%} of the front silhouette)", flush=True)
            texture, mask = self.bake_from_multiview(views, elevs, azims, weights, method=self.config.merge_method)
            texture = self.texture_inpaint(texture, (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
            self.render.set_texture(texture)
            return self.render.save_mesh()

    sub = subfolder or os.environ.get("FORMA3D_PAINT_SUBFOLDER", "hunyuan3d-paint-v2-0-turbo")
    with torch.inference_mode():
        return Forma3DPaint.from_pretrained("tencent/Hunyuan3D-2", subfolder=sub)
