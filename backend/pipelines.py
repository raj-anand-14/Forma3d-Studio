"""Generation engines for Forma3D.

MockEngine     CPU only. Builds an "inflated relief" from the image so the full app runs anywhere.
HunyuanEngine  Hunyuan3D-2 (Tencent): realistic textured models, runs on a free Colab T4
TripoEngine    Individual -> TripoSG (VAST-AI-Research/TripoSG)
               Group      -> MIDI-3D (VAST-AI-Research/MIDI-3D), with automatic instance masks
                             when the user doesn't upload one.

Both write a single .glb. In group mode each object is a separate node, so it can be
moved or deleted on its own in Blender / three.js.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage


# ---------------------------------------------------------------- helpers
def foreground_mask(img: Image.Image) -> np.ndarray:
    """Foreground mask: alpha channel if present, else rembg if installed, else corner-colour difference."""
    rgba = np.asarray(img.convert("RGBA"))
    if rgba[..., 3].min() < 250:
        return rgba[..., 3] > 40
    try:
        from rembg import remove  # optional dependency
        return np.asarray(remove(img.convert("RGB")))[..., 3] > 40
    except Exception:
        rgb = rgba[..., :3].astype(np.float32)
        corners = np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]]).mean(0)
        mask = np.linalg.norm(rgb - corners, axis=-1) > 38
        return ndimage.binary_opening(mask, iterations=1)


def instance_labels(mask: np.ndarray, max_objects: int) -> np.ndarray:
    """Split a foreground mask into separate objects (largest first). 0 = background."""
    lab, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("No object found in the image. Try a plainer background.")
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(-sizes) if sizes[i] > mask.size * 0.004][:max_objects]
    out = np.zeros_like(lab, dtype=np.uint8)
    for new_id, old_id in enumerate(keep, start=1):
        out[lab == old_id] = new_id
    return out


def colour_from_image(mesh: trimesh.Trimesh, img: Image.Image, mask: np.ndarray) -> trimesh.Trimesh:
    """Cheap texture: project the input photo onto the mesh from the front (+Z view).
    For real PBR textures plug in a texturing model (e.g. MV-Adapter) here."""
    rgb = np.asarray(img.convert("RGB"))
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    v = mesh.vertices
    lo, hi = v.min(0), v.max(0)
    u = (v[:, 0] - lo[0]) / max(hi[0] - lo[0], 1e-6)
    w = (v[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-6)
    px = np.clip((x0 + u * (x1 - x0)).astype(int), 0, rgb.shape[1] - 1)
    py = np.clip((y1 - w * (y1 - y0)).astype(int), 0, rgb.shape[0] - 1)
    cols = rgb[py, px]
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.c_[cols, np.full(len(cols), 255)])
    return mesh


def simplify(mesh: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    if len(mesh.faces) <= faces:
        return mesh
    try:  # needs `pip install fast-simplification`
        return mesh.simplify_quadric_decimation(face_count=faces)
    except Exception:
        return mesh


def relief_mesh(mask: np.ndarray, img: Image.Image, res: int = 160) -> trimesh.Trimesh:
    """Inflated two-sided relief of a mask: thick in the middle, thin at the edges."""
    h, w = mask.shape
    s = res / max(h, w)
    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((max(2, int(w * s)), max(2, int(h * s))))) > 127
    lum = np.asarray(img.convert("L").resize(small.shape[::-1])) / 255.0
    H, W = small.shape
    dist = ndimage.distance_transform_edt(small)
    t = np.sqrt(dist / max(dist.max(), 1))
    unit = 1.0 / max(H, W)
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.nonzero(small)
    idx[ys, xs] = np.arange(len(ys))
    front = np.c_[(xs - W / 2) * unit, (H - ys) * unit, (0.12 * t[ys, xs] + 0.03 * lum[ys, xs] * t[ys, xs]) * H * unit]
    back = front.copy(); back[:, 2] = -0.12 * t[ys, xs] * H * unit
    verts = np.vstack([front, back]); n = len(front)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    faces = np.vstack([np.c_[a, c, b], np.c_[b, c, d], np.c_[a + n, b + n, c + n], np.c_[b + n, d + n, c + n]])
    return trimesh.Trimesh(verts, faces, process=True)


def export_scene(meshes: list[trimesh.Trimesh], output_path: Path):
    scene = trimesh.Scene()
    for i, m in enumerate(meshes, start=1):
        scene.add_geometry(m, node_name=f"object_{i}", geom_name=f"object_{i}")
    scene.export(output_path)


# ---------------------------------------------------------------- engines
class MockEngine:
    name = "mock"

    def people(self, image_path, hints=(), max_people=6):
        from group import split_people
        return split_people(Image.open(image_path), max_people=max_people, hints=hints or ())

    def generate(self, *, image_path, back_path=None, mode, faces, texture, seed, max_objects, mask_path, work_dir, output_path, progress, hints=()):
        img = Image.open(image_path)
        progress(15, "Removing background")
        import time
        time.sleep(float(os.environ.get("FORMA3D_MOCK_DELAY", "0")))  # lets you test long jobs without a GPU
        fg = foreground_mask(img)
        progress(35, "Finding objects" if mode == "group" else "Estimating shape")
        labels = (np.asarray(Image.open(mask_path).convert("L").resize(img.size, Image.NEAREST)) if mask_path
                  else instance_labels(fg, max_objects if mode == "group" else 1))
        if mode == "individual":
            labels = (fg > 0).astype(np.uint8)
        progress(60, "Building mesh")
        meshes = []
        for k, inst in enumerate([i for i in np.unique(labels) if i != 0]):
            m = labels == inst
            mesh = relief_mesh(m, img)
            if texture:
                mesh = colour_from_image(mesh, img, m)
            mesh.apply_translation([0, 0, (k % 2 * 2 - 1) * 0.04 * k])
            meshes.append(simplify(mesh, faces))
        progress(90, "Exporting GLB")
        export_scene(meshes, output_path)


class TripoEngine:
    """Real models. Set TRIPOSG_DIR and MIDI_DIR to the cloned repos."""
    name = "triposg"

    def __init__(self):
        self.triposg_dir = Path(os.environ.get("TRIPOSG_DIR", "third_party/TripoSG")).resolve()
        self.midi_dir = Path(os.environ.get("MIDI_DIR", "third_party/MIDI-3D")).resolve()
        self.weights = Path(os.environ.get("WEIGHTS_DIR", "pretrained_weights")).resolve()
        self._pipe = None
        self._rmbg = None

    # Loaded once, on first request (takes ~1 min and ~8 GB VRAM).
    def _load_triposg(self):
        if self._pipe is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        sys.path.insert(0, str(self.triposg_dir))
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline
        from scripts.briarmbg import BriaRMBG

        tdir, rdir = self.weights / "TripoSG", self.weights / "RMBG-1.4"
        snapshot_download("VAST-AI/TripoSG", local_dir=tdir)
        snapshot_download("briaai/RMBG-1.4", local_dir=rdir)
        self.device, self.dtype = "cuda", torch.float16
        self._rmbg = BriaRMBG.from_pretrained(rdir).to(self.device).eval()
        self._pipe = TripoSGPipeline.from_pretrained(tdir).to(self.device, self.dtype)

    def _individual(self, image_path, faces, texture, seed, progress):
        import torch
        progress(5, "Loading model")
        self._load_triposg()
        from scripts.image_process import prepare_image
        progress(20, "Removing background")
        img_pil = prepare_image(str(image_path), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=self._rmbg)
        progress(35, "Generating shape")
        out = self._pipe(image=img_pil, generator=torch.Generator(device=self.device).manual_seed(seed),
                         num_inference_steps=50, guidance_scale=7.0).samples[0]
        mesh = trimesh.Trimesh(out[0].astype(np.float32), np.ascontiguousarray(out[1]))
        progress(80, "Simplifying")
        mesh = simplify(mesh, faces)
        if texture:
            img = Image.open(image_path)
            mesh = colour_from_image(mesh, img, foreground_mask(img))
        return [mesh]

    def _group(self, image_path, mask_path, max_objects, seed, work_dir, progress):
        img = Image.open(image_path).convert("RGB")
        if mask_path is None:
            progress(10, "Finding objects")
            labels = instance_labels(foreground_mask(img), max_objects)
            mask_path = Path(work_dir) / "seg.png"
            Image.fromarray(labels).save(mask_path)
        progress(25, "Generating scene (MIDI-3D)")
        out_dir = Path(work_dir) / "midi"
        out_dir.mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", "scripts.inference_midi", "--rgb", str(image_path),
               "--seg", str(mask_path), "--seed", str(seed), "--output-dir", str(out_dir)]
        r = subprocess.run(cmd, cwd=self.midi_dir, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("MIDI-3D failed: " + r.stderr[-800:])
        glbs = sorted(out_dir.rglob("*.glb"), key=lambda p: p.stat().st_mtime)
        if not glbs:
            raise RuntimeError("MIDI-3D produced no .glb")
        scene = trimesh.load(glbs[-1], force="scene")
        return [g for g in scene.dump()]  # one mesh per object, placed in the scene

    def generate(self, *, image_path, back_path=None, mode, faces, texture, seed, max_objects, mask_path, work_dir, output_path, progress, hints=()):
        if mode == "individual":
            meshes = self._individual(image_path, faces, texture, seed, progress)
        else:
            meshes = [simplify(m, faces) for m in self._group(image_path, mask_path, max_objects, seed, work_dir, progress)]
        progress(92, "Exporting GLB")
        export_scene(meshes, output_path)


class HunyuanEngine:
    """Tencent Hunyuan3D-2 (open source): realistic shape + PBR-style texture.

    Install: clone https://github.com/Tencent/Hunyuan3D-2, `pip install -r requirements.txt && pip install -e .`,
    then build hy3dgen/texgen/custom_rasterizer and differentiable_renderer (see colab/Forma3D_GPU_Server.ipynb).
    Shape needs ~6 GB VRAM; shape + texture needs ~16 GB, so on a 15 GB T4 the two stages take turns on the GPU.
    """
    name = "hunyuan"

    def __init__(self):
        # mini-turbo (0.6B) is what Tencent's own api_server uses by default: low RAM, fast, good quality.
        # For the full model: HY_MODEL=tencent/Hunyuan3D-2 HY_SUBFOLDER=hunyuan3d-dit-v2-0-turbo (needs more RAM).
        self.repo = os.environ.get("HY_MODEL", "tencent/Hunyuan3D-2mini")
        self.subfolder = os.environ.get("HY_SUBFOLDER", "hunyuan3d-dit-v2-mini-turbo")
        self.turbo = "turbo" in self.subfolder
        self.shape = self.paint = self.rembg = None
        self.warning = None

    def _load_shape(self):
        if self.shape is None:
            from hy3dgen.rembg import BackgroundRemover
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
            self.rembg = BackgroundRemover()
            print(f"[forma3d] loading {self.repo}/{self.subfolder} onto the GPU", flush=True)
            self.shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                self.repo, subfolder=self.subfolder, use_safetensors=True, device="cuda")
            if self.turbo:
                try:
                    self.shape.enable_flashvdm(mc_algo="mc")  # much faster mesh extraction
                except Exception as e:
                    print("[forma3d] flashvdm not enabled:", e, flush=True)
            print("[forma3d] shape model ready", flush=True)
        self._to(self.shape, "cuda")

    def _paint(self, image, output_path, work_dir, progress, back=None, tex_size=None):
        """Texture in a child process; on failure keep the shape and explain why."""
        import shutil
        import subprocess
        subject = work_dir / "subject.png"
        image.save(subject)
        extra = []
        if back is not None:
            back.save(work_dir / "back_subject.png")
            extra = [str(work_dir / "back_subject.png")]
        textured = work_dir / "textured.glb"
        env = self._paint_env(tex_size)
        progress(62, "Painting texture (Hunyuan3D-Paint, separate process)")
        ok = self._run_paint([str(output_path), str(subject), str(textured)] + extra, env, progress)
        if ok and textured.exists():
            shutil.copyfile(textured, output_path)

    def _tex_size(self, huge):
        if getattr(self, "_tex8k", False):
            return "8192"
        return os.environ.get("FORMA3D_TEX_SIZE_HUGE", "4096") if huge else None

    @staticmethod
    def _approved_people(path, image):
        """Masks from the people map the user approved in the studio (pixel value k = person k), or None."""
        if not path:
            return None
        try:
            lab = np.asarray(Image.open(path).convert("L"))
            if lab.shape != (image.size[1], image.size[0]):
                lab = np.asarray(Image.open(path).convert("L").resize(image.size, Image.NEAREST))
            alpha = np.asarray(image.convert("RGBA"))[..., 3] > 127
            masks = [(lab == k) & alpha for k in range(1, int(lab.max()) + 1)]
            masks = [m for m in masks if m.sum() > 0.02 * alpha.sum()]
            print(f"[forma3d] using the people split checked in the studio: {len(masks)} people", flush=True)
            return masks if len(masks) >= 2 else []
        except Exception as e:
            print("[forma3d] could not use the checked people split:", repr(e), flush=True)
            return None

    def _complete_people(self, image, masks, seed, work_dir, progress):
        """Who each person is and their hidden body drawn in (amodal_worker.py, own process / GPU).
        Returns [(completed RGBA, visible RGBA, full mask)] per person, or None (then: geometric guess)."""
        import json
        import subprocess
        if os.environ.get("FORMA3D_AMODAL", "1") == "0":
            return None
        n = len(masks)
        d = work_dir / "people"
        d.mkdir(exist_ok=True)
        image.convert("RGBA").save(d / "image.png")
        np.save(d / "masks.npy", np.asarray(masks, bool))
        (d / "job.json").write_text(json.dumps({"image": str(d / "image.png"), "masks": str(d / "masks.npy"),
                                                "out": str(d), "seed": int(seed)}))
        progress(20, f"Analysing the photo: {n} people")
        env = self._paint_env()
        worker = Path(__file__).with_name("amodal_worker.py")
        proc = self._proc = subprocess.Popen([sys.executable, "-u", str(worker), str(d / "job.json")],
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("[amodal] people:"):
                progress(21, "Found " + line.split(":", 1)[1].split(" in ")[0].strip())
            elif line.startswith("[amodal] person ") and "hidden" in line:
                k = line.split()[2].rstrip(":")
                progress(22, f"Completing hidden body parts: person {k} ({line.split(': ', 1)[1].split(',')[0]})")
        if proc.wait() != 0 or not (d / "people.json").exists():
            print("[forma3d] person completion failed; using the geometric guess", flush=True)
            return None
        info = json.loads((d / "people.json").read_text())
        self.people_info = info
        out = []
        for i in range(n):
            out.append((Image.open(d / f"person{i + 1}_comp.png"), Image.open(d / f"person{i + 1}_vis.png"),
                        np.load(d / f"person{i + 1}_full.npy")))
        return out

    def _paint_env(self, tex_size=None):
        env = dict(os.environ)
        paint_gpu = os.environ.get("FORMA3D_PAINT_GPU")  # e.g. "1" on Kaggle's 2 x T4: painting gets its own GPU
        if tex_size:
            env["FORMA3D_TEX_SIZE"] = str(tex_size)
        if paint_gpu:
            env["CUDA_VISIBLE_DEVICES"] = paint_gpu
        else:  # one GPU: give the painter all the memory (the shape model reloads from disk next time)
            self.shape = self.rembg = None
            self._free()
        return env

    def _run_paint(self, args, env, progress, total=1):
        """Run paint_worker.py; True on success, else sets self.warning and returns False."""
        import subprocess
        worker = Path(__file__).with_name("paint_worker.py")
        proc = self._proc = subprocess.Popen([sys.executable, "-u", str(worker)] + args,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        tail = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail = (tail + [line.strip()])[-15:]
            if line.startswith("[paint] painting"):
                k = line.split()[-1].split("/")[0] if "/" in line else "1"
                done = int(k) - 1 if k.isdigit() else 0
                progress(70 + int(18 * done / max(total, 1)), "Painting texture" + (f" (person {k} of {total})" if total > 1 else ""))
        code = proc.wait()
        if code == 0:
            return True
        if code in (-9, 137):
            why = "it ran out of memory. On free Colab use the Kaggle notebook instead (more RAM, 2 GPUs)"
        else:
            why = next((l for l in reversed(tail) if l and not l.startswith("[")), f"exit code {code}")[:300]
        self.warning = "Texture painting failed, so this is the untextured shape: " + why
        return False

    def _shape(self, image, octree, seed):
        """Hunyuan3D shape; on GPU out-of-memory retry at a lower octree resolution (768 -> 640 -> 512)."""
        import torch
        while True:
            try:
                with torch.inference_mode():
                    mesh = self.shape(image=image, num_inference_steps=5 if self.turbo else 30, octree_resolution=octree,
                                      guidance_scale=5.0, num_chunks=20000, mc_algo="mc",
                                      generator=torch.Generator("cuda").manual_seed(int(seed)))[0]
                return mesh, octree
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if octree <= 512 or "out of memory" not in str(e).lower():
                    raise
                lower = 640 if octree > 640 else 512
                print(f"[forma3d] octree {octree} ran out of GPU memory, retrying at {lower}", flush=True)
                self._free()
                octree = lower

    def _load_paint(self):
        if self.paint is None:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline
            print("[forma3d] loading the texture model (first time downloads several GB)", flush=True)
            self.paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
            print("[forma3d] texture model ready", flush=True)
        if hasattr(self.paint, "enable_model_cpu_offload"):
            try:
                self.paint.enable_model_cpu_offload()
            except Exception:
                pass

    @staticmethod
    def _to(pipe, device):
        try:
            pipe.to(device)
        except Exception:
            pass

    @staticmethod
    def _free():
        import gc
        gc.collect()
        try:  # hand freed memory back to the system, so a Pixal3D worker started next has room
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, *, image_path, back_path=None, mode, faces, texture, seed, max_objects, mask_path, work_dir, output_path, progress, hints=(), model=None, people_labels=None):
        import torch
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

        progress(5, "Loading Hunyuan3D-2 (first run: download + load, a few minutes)")
        self._load_shape()
        image = Image.open(image_path)
        size = image.size
        image = self._hd(image, progress)
        if image.size != size and hints:  # the user's clicks are in the original photo's pixels
            k = image.size[0] / size[0]
            hints = [(i, x * k, y * k) for i, x, y in hints]
        progress(15, "Removing background")
        if image.mode != "RGBA" or np.asarray(image.convert("RGBA"))[..., 3].min() > 250:
            image = self.rembg(image.convert("RGB"))
        faces = int(faces)
        huge = faces > 600_000  # 2M / 3M / 5M: paint 1/4 (or 1/16 for 5M), then subdivide + snap (densify.py)
        split = 16 if faces >= 4_000_000 else 4
        progress(25, "Generating shape (Hunyuan3D-2)")
        if faces >= 4_000_000:
            octree = int(os.environ.get("FORMA3D_OCTREE_ULTIMATE", "768"))
        elif huge:
            octree = int(os.environ.get("FORMA3D_OCTREE_HUGE", "640"))
        else:
            octree = 512 if faces >= 200_000 else 380
        if model == "pixal3d":
            return self._generate_pixal(image, faces=faces, seed=seed, max_objects=max_objects, hints=hints,
                                        work_dir=Path(work_dir), output_path=output_path, progress=progress)
        if os.environ.get("FORMA3D_SPLIT_PEOPLE", "1") != "0":
            people = []
            try:
                progress(25, "Looking for people")
                from group import split_people
                people = self._approved_people(people_labels, image)
                if people is None:
                    people = split_people(image, max_people=max(2, min(int(max_objects or 4), 6)), hints=hints or ())
            except Exception as e:  # detector missing / failed: build the whole image as one model
                print("[forma3d] person split skipped:", repr(e), flush=True)
            if len(people) >= 2:
                return self._generate_people(image, people, faces=faces, huge=huge, split=split, octree=max(octree, 512),
                                             seed=seed, texture=texture, work_dir=Path(work_dir),
                                             output_path=output_path, progress=progress)
        mesh, octree = self._shape(image, octree, seed)
        print(f"[forma3d] shape generated (octree {octree}, {len(mesh.faces):,} raw faces)", flush=True)
        progress(55, "Cleaning mesh")
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        dense = mesh if huge else None
        mesh = FaceReducer()(mesh, max_facenum=-(-faces // split) if huge else faces)
        mesh.export(str(output_path))  # keep the shape even if texturing fails below
        if texture:
            back = None
            if back_path:
                back = Image.open(back_path)
                if back.mode != "RGBA" or np.asarray(back.convert("RGBA"))[..., 3].min() > 250:
                    if self.rembg is None:
                        from hy3dgen.rembg import BackgroundRemover
                        self.rembg = BackgroundRemover()
                    back = self.rembg(back.convert("RGB"))
            self._paint(image, output_path, Path(work_dir), progress, back,
                        tex_size=self._tex_size(huge))
        if huge:
            progress(90, f"Adding detail: {faces / 1e6:.0f}M faces from the full-resolution surface ({len(dense.faces) / 1e6:.1f}M raw)")
            from densify import densify
            try:
                densify(str(output_path), dense, str(output_path), faces)
            except Exception as e:  # keep the painted 500k-750k model rather than failing the job
                print("[forma3d] densify failed:", repr(e), flush=True)
                self.warning = (self.warning + " | " if self.warning else "") + f"Could not add the extra detail ({e}); this is the {faces // split:,}-face model."
            dense = None
        progress(94, "Exporting GLB")

    _upscaler = None

    def _hd(self, image, progress=None, target=2048):
        """Blurry or small photo -> HD first (Real-ESRGAN x4, then down to `target` px on the long side), so
        finding people, telling who is who and the shape model all work from a sharp picture."""
        if os.environ.get("FORMA3D_HD_INPUT", "1") == "0" or max(image.size) >= 1600:
            return image
        weights = os.environ.get("FORMA3D_ESRGAN", "RealESRGAN_x4plus.pth")
        if not os.path.exists(weights):
            return image
        try:
            if progress:
                progress(12, f"Making the photo HD ({image.size[0]}x{image.size[1]} -> Real-ESRGAN x4)")
            if self._upscaler is None:
                from esrgan import Upscaler
                self._upscaler = Upscaler(weights)
            rgba = image.convert("RGBA")
            big = self._upscaler(rgba.convert("RGB"))
            k = min(1.0, target / max(big.size))
            size = (round(big.width * k), round(big.height * k))
            big = big.resize(size, Image.LANCZOS)
            if np.asarray(rgba)[..., 3].min() < 250:  # keep a cut-out's transparency
                big.putalpha(rgba.getchannel("A").resize(size, Image.LANCZOS))
            print(f"[forma3d] photo made HD: {image.size} -> {big.size}", flush=True)
            return big
        except Exception as e:  # out of memory etc.: carry on with the original
            print("[forma3d] HD step skipped:", repr(e), flush=True)
            return image

    def people(self, image_path, hints=(), max_people=6):
        """Who is where in the photo (for the studio's 'check people' step): list of masks, largest first."""
        from group import split_people
        image = Image.open(image_path)
        size = image.size
        image = self._hd(image)
        if image.size != size and hints:  # the user's clicks are in the original photo's pixels
            k = image.size[0] / size[0]
            hints = [(i, x * k, y * k) for i, x, y in hints]
        if image.mode != "RGBA" or np.asarray(image.convert("RGBA"))[..., 3].min() > 250:
            if self.rembg is None:
                from hy3dgen.rembg import BackgroundRemover
                self.rembg = BackgroundRemover()
            image = self.rembg(image.convert("RGB"))
        return split_people(image, max_people=max_people, hints=hints or ())

    def _generate_people(self, image, masks, *, faces, huge, split, octree, seed, texture, work_dir, output_path, progress):
        """Group photo: one model per person (sharper faces/hands, no fused bodies), placed as in the photo."""
        import json
        import trimesh
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover
        from group import _bbox, camera_sign, front_order, person_image, place

        n = len(masks)
        print(f"[forma3d] {n} people found: building each one separately", flush=True)
        order = front_order(masks)
        W, H = image.size
        fulls, comps, viss, crops = [], [], [], []
        done = self._complete_people(image, masks, seed, work_dir, progress)
        if done:
            self._load_shape()  # one-GPU machines freed it for the completion models
        for i, m in enumerate(masks):
            if done:
                comp, vis, full = done[i]
            else:
                comp, vis, full = person_image(image, m, [masks[j] for j in range(n) if j != i])
            x0, y0, x1, y1 = _bbox(full)
            pad = int(0.04 * max(x1 - x0, y1 - y0))
            box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
            fulls.append(full)
            comps.append(comp.crop(box))
            viss.append(vis.crop(box))
            crops.append(box)
        areas = np.array([f.sum() for f in fulls], float)
        share = areas / areas.sum()
        peers = self._peers() if n >= 2 else []
        if peers:  # a second GPU (Kaggle <-> Colab) is online: build half of the people there, in parallel
            return self._people_parallel(peers, comps, viss, fulls, crops, order, faces=faces, share=share, huge=huge, split=split,
                                         octree=octree, seed=seed, texture=texture, work_dir=work_dir, output_path=output_path,
                                         progress=progress)
        meshes, denses = [], []
        for i in range(n):
            progress(25 + int(30 * i / n), f"Generating shape: person {i + 1} of {n}")
            mesh, used = self._shape(comps[i], octree, seed)
            print(f"[forma3d] person {i + 1}: octree {used}, {len(mesh.faces):,} raw faces", flush=True)
            mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
            meshes.append(mesh)
        progress(56, "Placing the people as in the photo")
        x0, y0, x1, y1 = crops[0]
        sign, fit = camera_sign(meshes[0], fulls[0][y0:y1, x0:x1])
        mats = place(meshes, fulls, order, sign)
        print(f"[forma3d] camera side {sign:+d} (outline fit {fit:.0%}), front-to-back order {order}", flush=True)
        jobs, finals = [], []
        for i in range(n):
            target = max(20_000, int(faces * share[i]))
            denses.append(meshes[i] if huge else None)
            low = FaceReducer()(meshes[i], max_facenum=-(-target // split) if huge else target)
            shape_path = work_dir / f"person{i + 1}_shape.glb"
            low.export(str(shape_path))
            comps[i].save(work_dir / f"person{i + 1}.png")
            viss[i].save(work_dir / f"person{i + 1}_visible.png")
            jobs.append({"mesh": str(shape_path), "image": str(work_dir / f"person{i + 1}.png"),
                         "photo": str(work_dir / f"person{i + 1}_visible.png"),
                         "out": str(work_dir / f"person{i + 1}_textured.glb")})
            finals.append((shape_path, target))
        painted = False
        if texture:
            (work_dir / "paint_jobs.json").write_text(json.dumps(jobs))
            env = self._paint_env(self._tex_size(huge))
            progress(62, f"Painting texture: {n} people (separate process)")
            painted = self._run_paint([str(work_dir / "paint_jobs.json")], env, progress, total=n)
        scene = trimesh.Scene()
        for i in range(n):
            src = jobs[i]["out"] if painted and Path(jobs[i]["out"]).exists() else str(finals[i][0])
            if huge and denses[i] is not None:
                progress(88 + int(5 * i / n), f"Adding detail: person {i + 1} of {n}")
                from densify import densify
                dst = str(work_dir / f"person{i + 1}_dense.glb")
                try:
                    if densify(src, denses[i], dst, finals[i][1]):
                        src = dst
                except Exception as e:
                    print("[forma3d] densify failed:", repr(e), flush=True)
                    self.warning = (self.warning + " | " if self.warning else "") + f"Could not add the extra detail ({e})."
                denses[i] = None
            part = trimesh.load(src, force="mesh", process=False)
            part.apply_transform(mats[i])
            scene.add_geometry(part, node_name=f"person_{i + 1}", geom_name=f"person_{i + 1}")
        scene.export(str(output_path), file_type="glb", include_normals=True)
        progress(94, "Exporting GLB")

    # ---------------- two GPUs: build half of a group photo's people on the other server ----------------
    self_url = None  # this server's public link (set by kaggle/tunnel.py), so it never picks itself as the peer

    def _peers(self):
        """Other Forma3D servers (the Kaggle <-> Colab pair, listed in servers.json) that are online and idle."""
        import json
        import time
        import urllib.request
        if os.environ.get("FORMA3D_PEERS", "1") == "0":
            return []
        hdr = {"User-Agent": "Mozilla/5.0"}
        try:
            url = f"https://raw.githubusercontent.com/raj-anand-14/Forma3d-Studio/main/servers.json?t={int(time.time())}"
            reg = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=15).read())
        except Exception as e:
            print("[forma3d] no server list, building everything here:", repr(e), flush=True)
            return []
        found = []
        for name, v in reg.items():
            u = str((v or {}).get("url", "")).rstrip("/")
            if not u.startswith("https://") or u == (self.self_url or "").rstrip("/") or time.time() - float(v.get("t", 0)) > 14 * 3600:
                continue
            try:
                h = json.loads(urllib.request.urlopen(urllib.request.Request(u + "/api/health", headers=hdr), timeout=10).read())
                if h.get("engine") == "hunyuan" and not h.get("busy"):
                    found.append(u)
                    print(f"[forma3d] second GPU online: {name} ({h.get('gpu', '?')})", flush=True)
            except Exception:
                pass
        return found

    def build_person(self, comp, vis, *, target, huge, split, octree, seed, texture, work_dir, tag, progress=lambda p, s: None):
        """One person, start to finish: shape, texture, extra detail. Returns the path of the finished GLB."""
        import json
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        self._load_shape()
        mesh, used = self._shape(comp, octree, seed)
        mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
        dense = mesh if huge else None
        low = FaceReducer()(mesh, max_facenum=-(-target // split) if huge else target)
        shape = work_dir / f"{tag}_shape.glb"
        low.export(str(shape))
        comp.save(work_dir / f"{tag}.png")
        vis.save(work_dir / f"{tag}_visible.png")
        out = work_dir / f"{tag}_textured.glb"
        src = str(shape)
        if texture:
            jobfile = work_dir / f"{tag}_paint.json"
            jobfile.write_text(json.dumps([{"mesh": str(shape), "image": str(work_dir / f"{tag}.png"),
                                            "photo": str(work_dir / f"{tag}_visible.png"), "out": str(out)}]))
            if self._run_paint([str(jobfile)], self._paint_env(self._tex_size(huge)), progress, total=1) and out.exists():
                src = str(out)
        if huge and dense is not None:
            from densify import densify
            dst = work_dir / f"{tag}_dense.glb"
            try:
                if densify(src, dense, str(dst), target):
                    src = str(dst)
            except Exception as e:
                print("[forma3d] densify failed:", repr(e), flush=True)
                self.warning = (self.warning + " | " if self.warning else "") + f"Could not add the extra detail ({e})."
        return Path(src)

    def _remote_person(self, url, comp, vis, *, target, huge, split, octree, seed, texture, work_dir, tag):
        """Ask another Forma3D server to build one person; returns the local path of the GLB it made."""
        import io
        import time
        import requests
        hdr = {"User-Agent": "Mozilla/5.0"}

        def png(im):
            b = io.BytesIO()
            im.save(b, "PNG")
            b.seek(0)
            return b
        r = requests.post(url + "/api/person", headers=hdr, timeout=180,
                          files={"comp": ("comp.png", png(comp), "image/png"), "vis": ("vis.png", png(vis), "image/png")},
                          data={"target": int(target), "huge": str(bool(huge)).lower(), "split": int(split), "octree": int(octree),
                                "seed": int(seed), "texture": str(bool(texture)).lower(),
                                "tex8k": str(bool(getattr(self, "_tex8k", False))).lower()})
        r.raise_for_status()
        jid = r.json()["job_id"]
        t0, bad = time.time(), 0
        while time.time() - t0 < 5400:
            time.sleep(4)
            try:
                j = requests.get(f"{url}/api/jobs/{jid}", headers=hdr, timeout=30).json()
                bad = 0
            except Exception:
                bad += 1  # the free tunnels drop the odd request
                if bad > 10:
                    raise
                continue
            if j.get("status") == "done":
                break
            if j.get("status") in ("failed", "cancelled"):
                raise RuntimeError(j.get("error") or j["status"])
        else:
            raise TimeoutError("the other GPU took too long")
        g = requests.get(url + j["result_url"], headers=hdr, timeout=900)
        g.raise_for_status()
        path = Path(work_dir) / f"{tag}_remote.glb"
        path.write_bytes(g.content)
        return path

    def _people_parallel(self, peers, comps, viss, fulls, crops, order, *, faces, share, huge, split, octree, seed, texture,
                         work_dir, output_path, progress):
        import threading
        from group import camera_sign, place
        n = len(comps)
        work_dir = Path(work_dir)
        kw = lambda i: dict(target=max(20_000, int(faces * share[i])), huge=huge, split=split, octree=octree, seed=seed,
                            texture=texture, work_dir=work_dir, tag=f"person{i + 1}")
        remote = {i: peers[k % len(peers)] for k, i in enumerate(j for j in range(n) if j % 2 == 1)}
        local = [i for i in range(n) if i not in remote]
        print(f"[forma3d] two GPUs: people {[i + 1 for i in local]} here, {[i + 1 for i in remote]} on {sorted(set(remote.values()))}", flush=True)
        results, errs = {}, {}

        def far(i):
            try:
                results[i] = self._remote_person(remote[i], comps[i], viss[i], **kw(i))
            except Exception as e:
                errs[i] = e
        threads = [threading.Thread(target=far, args=(i,), daemon=True) for i in remote]
        for t in threads:
            t.start()
        for k, i in enumerate(local):
            progress(25 + int(55 * k / len(local)), f"Building person {i + 1} of {n} (the other people are built on a second GPU)")
            results[i] = self.build_person(comps[i], viss[i], **kw(i))
        progress(82, "Waiting for the second GPU")
        for t in threads:
            t.join()
        for i in remote:
            if i not in results:  # the other server failed or went away: build that person here
                print(f"[forma3d] second GPU failed for person {i + 1} ({errs.get(i)!r}); building it here", flush=True)
                progress(84, f"Second GPU unavailable: building person {i + 1} here")
                results[i] = self.build_person(comps[i], viss[i], **kw(i))
        progress(92, "Placing the people as in the photo")
        parts = [trimesh.load(str(results[i]), force="mesh", process=False) for i in range(n)]
        x0, y0, x1, y1 = crops[0]
        sign, fit = camera_sign(parts[0], fulls[0][y0:y1, x0:x1])
        mats = place(parts, fulls, order, sign)
        print(f"[forma3d] camera side {sign:+d} (outline fit {fit:.0%}), front-to-back order {order}", flush=True)
        scene = trimesh.Scene()
        for i in range(n):
            parts[i].apply_transform(mats[i])
            scene.add_geometry(parts[i], node_name=f"person_{i + 1}", geom_name=f"person_{i + 1}")
        scene.export(str(output_path), file_type="glb", include_normals=True)
        progress(94, "Exporting GLB")

    # ---------------- Pixal3D (pixel-aligned shape + PBR texture in one model; see kaggle/pixal3d_setup.sh) ----------
    @staticmethod
    def pixal_dir():
        px = os.environ.get("PX_DIR", "/kaggle/working/px")
        # offered only once kaggle/pixal3d_setup.sh has finished with "PIXAL3D READY"
        try:
            with open(os.path.join(px, "setup.log"), "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4000))
                tail = f.read().decode("utf-8", "ignore").strip().splitlines()
        except OSError:
            return None
        ready = [l for l in tail if l.startswith("PIXAL3D ")]
        return px if ready and ready[-1].strip() == "PIXAL3D READY" else None

    _px_deps_ok = False
    _proc = None

    def cancel(self):
        """Stop the helper process (painting or Pixal3D) of the running job, if any."""
        p = self._proc
        if p is not None and p.poll() is None:
            p.kill()

    def _pixal_deps(self, px, progress):
        """Pixal3D's environment needs huggingface_hub < 1.0 (transformers 4.x); a later pip install can
        pull in 2.x and break every run with an ImportError. Check once per server start and repair."""
        import subprocess
        if HunyuanEngine._px_deps_ok:
            return
        py = os.path.join(px, "env", "bin", "python")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        ver = subprocess.run([py, "-c", "import huggingface_hub as h;print(h.__version__)"],
                             capture_output=True, text=True, env=env).stdout.strip()
        if not ver or int(ver.split(".")[0]) >= 1:
            progress(21, "Repairing Pixal3D's packages (one time)")
            print(f"[forma3d] Pixal3D has huggingface_hub {ver or '?'}: installing <1.0", flush=True)
            r = subprocess.run([py, "-m", "pip", "install", "-q", "huggingface_hub>=0.34,<1.0"],
                               capture_output=True, text=True, env=env)
            if r.returncode != 0:
                raise RuntimeError("Could not repair Pixal3D's packages: " + (r.stderr or r.stdout)[-300:])
        HunyuanEngine._px_deps_ok = True

    def _run_pixal(self, jobs, work_dir, progress):
        import json
        import subprocess
        px = self.pixal_dir()
        if not px:
            raise RuntimeError("Pixal3D is not installed on this GPU server (run kaggle/pixal3d_setup.sh)")
        (work_dir / "pixal_jobs.json").write_text(json.dumps(jobs))
        self._pixal_deps(px, progress)
        env = dict(os.environ, PX_DIR=px)
        env.pop("PYTHONPATH", None)  # Hunyuan's packages must not shadow Pixal3D's
        gpu = os.environ.get("FORMA3D_PAINT_GPU")
        if gpu:  # Kaggle 2 x T4: Pixal3D runs on the second GPU
            env["CUDA_VISIBLE_DEVICES"] = gpu
        # Pixal3D needs ~20 GB of RAM: drop Hunyuan's models (they reload on the next Hunyuan job)
        self.shape = self.rembg = None
        self._free()
        worker = Path(__file__).with_name("pixal_worker.py")
        proc = self._proc = subprocess.Popen([os.path.join(px, "env", "bin", "python"), "-u", str(worker), str(work_dir / "pixal_jobs.json")],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        n, tail = len(jobs), []
        stages = {"[Pipeline] Loading": "loading Pixal3D", "[MoGe-2]": "estimating the camera", "[Inference] Running": "generating 3D",
                  "[Inference] Extracting GLB": "baking texture + mesh"}
        k = 1
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail = (tail + [line.strip()])[-20:]
            if line.startswith("[pixal3d] generating"):
                k = int(line.split()[-1].split("/")[0])
            for key, what in stages.items():
                if line.startswith(key):
                    pct = 25 + int(65 * (k - 1 + list(stages).index(key) / len(stages)) / n)
                    progress(pct, f"Pixal3D: {what}" + (f" (person {k} of {n})" if n > 1 else ""))
        code = proc.wait()
        if code != 0:
            if code < 0 or code == 137:
                raise RuntimeError("Pixal3D was stopped by the system (out of memory, signal "
                                   f"{-code if code < 0 else 9}). Try again; if it repeats, restart the Kaggle server.")
            errs = [l for l in tail if ("Error" in l or "error:" in l) and "%|" not in l]
            why = errs[-1] if errs else next((l for l in reversed(tail) if l and "%|" not in l and not l.startswith("[")), "unknown error")
            raise RuntimeError("Pixal3D failed: " + why[:300])

    def _generate_pixal(self, image, *, faces, seed, max_objects, hints, work_dir, output_path, progress):
        import shutil
        import trimesh
        # Pixal3D's own mesh has ~1M faces; decimating it further melts faces and hands, so never go lower
        faces = max(int(faces), 1_000_000)
        tex = 8192 if getattr(self, "_tex8k", False) else 4096
        res = int(os.environ.get("FORMA3D_PX_RES", "1024"))
        people = []
        # Pixal3D is pixel-aligned: the whole photo already gives separate, correctly touching bodies, in
        # one run (~20 min on a T4) instead of one run per person. FORMA3D_PX_SPLIT=1 builds each person.
        if os.environ.get("FORMA3D_PX_SPLIT", "0") == "1":
            try:
                progress(22, "Looking for people")
                from group import split_people
                people = split_people(image, max_people=max(2, min(int(max_objects or 4), 6)), hints=hints or ())
            except Exception as e:
                print("[forma3d] person split skipped:", repr(e), flush=True)
        if len(people) < 2:
            subject = work_dir / "subject.png"
            image.save(subject)
            out = work_dir / "pixal.glb"
            job = {"image": str(subject), "out": str(out), "faces": int(faces), "texture": tex,
                   "resolution": res, "seed": int(seed)}
            if getattr(self, "_parts", False):  # Generate in parts: one part per person
                try:
                    import numpy as np
                    from PIL import Image as _Image
                    from group import split_people
                    progress(22, "Finding the people for parts")
                    masks = split_people(image, max_people=6, hints=hints or ())
                    import group as _g
                    _g._SAM = _g._MODEL = None  # free the person models before Pixal3D needs the RAM
                    if len(masks) >= 2:
                        # where outlines overlap, the smaller (more specific) person wins
                        lab = np.zeros(masks[0].shape, np.uint8)
                        for i in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):
                            lab[masks[i]] = i + 1
                        _Image.fromarray(lab).save(work_dir / "labels.png")
                        job["labels"] = str(work_dir / "labels.png")
                except Exception as e:
                    print("[forma3d] parts: person split skipped:", repr(e), flush=True)
            self._free()
            self._run_pixal([job], work_dir, progress)
            shutil.copyfile(out, output_path)
            progress(94, "Exporting GLB")
            return
        # group photo: one Pixal3D model per person, placed as in the photo (see group.py)
        from group import _bbox, camera_sign, front_order, person_image, place
        n, (W, H) = len(people), image.size
        order = front_order(people)
        fulls, crops, jobs = [], [], []
        for i, m in enumerate(people):
            comp, _vis, full = person_image(image, m, [people[j] for j in range(n) if j != i])
            x0, y0, x1, y1 = _bbox(full)
            pad = int(0.04 * max(x1 - x0, y1 - y0))
            box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
            comp.crop(box).save(work_dir / f"person{i + 1}.png")
            fulls.append(full)
            crops.append(box)
        share = [f.sum() for f in fulls]
        share = [v / sum(share) for v in share]
        for i in range(n):
            jobs.append({"image": str(work_dir / f"person{i + 1}.png"), "out": str(work_dir / f"person{i + 1}_pixal.glb"),
                         "faces": max(50_000, int(faces * share[i])), "texture": tex, "resolution": res, "seed": int(seed)})
        print(f"[forma3d] {n} people found: Pixal3D builds each one separately", flush=True)
        self._run_pixal(jobs, work_dir, progress)
        progress(91, "Placing the people as in the photo")
        meshes = [trimesh.load(j["out"], force="mesh", process=False) for j in jobs]
        x0, y0, x1, y1 = crops[0]
        sign, fit = camera_sign(meshes[0], fulls[0][y0:y1, x0:x1])
        mats = place(meshes, fulls, order, sign)
        scene = trimesh.Scene()
        for i, part in enumerate(meshes):
            part.apply_transform(mats[i])
            scene.add_geometry(part, node_name=f"person_{i + 1}", geom_name=f"person_{i + 1}")
        scene.export(str(output_path), file_type="glb", include_normals=True)
        progress(94, "Exporting GLB")


def get_engine(name: str):
    return {"mock": MockEngine, "triposg": TripoEngine, "hunyuan": HunyuanEngine}[name]()
