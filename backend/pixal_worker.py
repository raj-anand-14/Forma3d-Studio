"""Pixal3D in its own process and Python environment (see kaggle/pixal3d_setup.sh).

    PX/env/bin/python pixal_worker.py jobs.json
    jobs.json: [{"image": in.png, "out": out.glb, "faces": 1000000, "texture": 4096,
                 "resolution": 1024, "seed": 42}, ...]

Pixal3D generates the model aligned with the photo's pixels (no canonical-pose guessing), with PBR
texture baked in, so no separate painting step is needed. On GPUs without native bfloat16 (T4 =
Turing) the bf16 flow models stay bf16 in RAM and run in float32 on the GPU; low-VRAM mode keeps one model on the GPU at
a time (~10-12 GB peak), which fits a 15 GB T4.
"""
import faulthandler
import json
import os
import signal
import shutil
import sys
import time

PX = os.environ.get("PX_DIR", "/kaggle/working/px")
REPO = os.path.join(PX, "Pixal3D")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# FlexGEMM benchmarks its Triton kernels the first time it sees each layer size (on a T4 this takes
# ~20 min for the 1024 decoders). The results are saved, so keep them next to the install: every
# later model reuses them and only new sizes are tuned.
_TUNE = os.path.join(PX, "flex_gemm_autotune.json")
if not os.path.exists(_TUNE) and os.path.exists(os.path.expanduser("~/.flex_gemm/autotune_cache.json")):
    shutil.copyfile(os.path.expanduser("~/.flex_gemm/autotune_cache.json"), _TUNE)
os.environ.setdefault("FLEX_GEMM_AUTOTUNE_CACHE_PATH", _TUNE)


def fp16_model_dir():
    """Local copy of the Pixal3D model with the bf16 flow models switched to PX_FLOW_DTYPE (weights are
    symlinked). float16 overflows in the 1.3B flow transformers (NaN latent -> empty mesh), so the
    default on GPUs without bfloat16 is float32: slower, but correct."""
    want = os.environ.get("PX_FLOW_DTYPE", "float32")
    from huggingface_hub import snapshot_download
    src = snapshot_download("TencentARC/Pixal3D")
    dst = os.path.join(PX, "model_" + want)
    if os.path.exists(os.path.join(dst, "pipeline.json")):
        return dst
    os.makedirs(os.path.join(dst, "ckpts"), exist_ok=True)
    for name in ("pipeline.json", "pipeline_mv.json"):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), dst)
    for f in os.listdir(os.path.join(src, "ckpts")):
        s, d = os.path.join(src, "ckpts", f), os.path.join(dst, "ckpts", f)
        if f.endswith(".json"):
            cfg = json.load(open(s))
            if cfg.get("args", {}).get("dtype") in ("bfloat16", "bf16"):
                cfg["args"]["dtype"] = want
            json.dump(cfg, open(d, "w"), indent=2)
        elif not os.path.exists(d):
            os.symlink(os.path.realpath(s), d)
    return dst


def upcast_on_gpu(pipe):
    """T4 has no bfloat16 and float16 overflows in the flow transformers. Keep the bf16 weights in CPU
    RAM (4 x 1.3B would need ~21 GB as float32) and run them in float32 only while on the GPU."""
    import torch
    models = getattr(pipe, "models", {}) or {}
    for name, m in models.items():
        if not hasattr(m, "convert_to") or getattr(m, "dtype", None) != torch.bfloat16:
            continue
        real_to, real_cpu = m.to, m.cpu

        def to(*a, _m=m, _to=real_to, **kw):
            out = _to(*a, **kw)
            dev = a[0] if a else kw.get("device")
            if dev is not None and torch.device(dev).type == "cuda":
                _m.convert_to(torch.float32)
            return out

        def cpu(_m=m, _cpu=real_cpu):
            if LAST.get("drop"):  # last job: each flow model runs once, so free it instead of keeping it
                out = _m.to("meta")
                torch.cuda.empty_cache()
                return out
            _m.convert_to(torch.bfloat16)
            return _cpu()
        m.to, m.cpu = to, cpu
        print(f"[pixal3d] {name}: bf16 in RAM, float32 on the GPU", flush=True)


class _LazyHR:
    """Stands in for NAF's full-resolution feature map (1024 x 1024 x 1024 channels = 4 GB, plus 4 GB of
    resized values). ProjGrid only samples it at the 3D grid's projected points, so it is computed one
    attention head at a time and sampled right away: same numbers, a fraction of the GPU memory."""

    def __init__(self, naf, image, features, size):
        self.naf, self.image, self.features, self.size = naf, image, features, size

    def sample(self, sample_fn):
        import sys as _sys
        import torch
        import torch.nn.functional as F
        from einops import rearrange
        naf = self.naf
        att = naf.upsampler
        mod = _sys.modules[type(att).__module__]
        n = att.num_heads
        x = naf.image_encoder(self.image, output_size=self.size)
        q, k = naf.query_encoder(x), naf.key_encoder(x, self.features)
        hq, wq = q.shape[-2:]
        hk, wk = k.shape[-2:]
        dil = (hq // hk, wq // wk)
        q = rearrange(q, "b (n d) h w -> b h w n d", n=n)
        k = att._resize(k, size=(hq, wq), dtype=q.dtype)
        dv = self.features.shape[1] // n
        outs = []
        for h in range(n):
            v = F.interpolate(self.features[:, h * dv:(h + 1) * dv], size=(hq, wq), mode="nearest-exact")
            v = v.to(q.dtype).permute(0, 2, 3, 1).unsqueeze(3).contiguous()  # b h w 1 d
            qh, kh = q[:, :, :, h:h + 1].contiguous(), k[:, :, :, h:h + 1].contiguous()
            if getattr(mod, "NATTEN_RECENT", False):
                o = mod.na2d(qh, kh, v, kernel_size=att.kernel_size, dilation=dil, stride=1, backend="cutlass-fna")
            else:
                o = mod.legacy_attention(qh, kh, v, att.kernel_size, dil, scale=att.scale)
            del v
            o = o.squeeze(3).permute(0, 3, 1, 2)  # b d h w
            outs.append(sample_fn(o))
            del o
            torch.cuda.empty_cache()
        return torch.cat(outs, dim=-1)


def lean_naf():
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as icp
    real_load, real_proj = icp.DinoV3ProjFeatureExtractor._load_naf, icp.ProjGrid.forward

    def _load_naf(self):
        real_load(self)
        m = self.naf_model
        if m is not None and not getattr(m, "_forma3d_lazy", False):
            m.forward = lambda image, features, output_size, *a, **kw: _LazyHR(m, image, features, output_size)
            m._forma3d_lazy = True

    def proj_forward(self, features_map, *a, **kw):
        if isinstance(features_map, _LazyHR):
            kw["BHWC"] = False
            return features_map.sample(lambda fm: real_proj(self, fm, *a, **kw))
        return real_proj(self, features_map, *a, **kw)
    icp.DinoV3ProjFeatureExtractor._load_naf = _load_naf
    icp.ProjGrid.forward = proj_forward
    print("[pixal3d] NAF runs one head at a time (fits a 15 GB GPU)", flush=True)


def trace_stages(pipe):
    """Timestamped prints around the slow stages (kill -USR1 <pid> also dumps the Python stack)."""
    import torch
    for name in ("decode_shape_slat", "decode_tex_slat", "decode_latent", "sample_tex_slat"):
        real = getattr(pipe, name, None)
        if real is None:
            continue

        def wrapped(*a, _real=real, _name=name, **kw):
            t = time.time()
            print(f"[pixal3d] {_name} start (GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB)", flush=True)
            out = _real(*a, **kw)
            print(f"[pixal3d] {_name} done in {time.time() - t:.0f}s (peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
            return out
        setattr(pipe, name, wrapped)


def fixed_kernels():
    """FlexGEMM benchmarks 8 Triton tile configs x 3 split-K settings for every new layer shape; on a T4
    each benchmark compiles a kernel on the CPU, so decoding one model spent 30+ min compiling. Use
    one T4-safe config instead (64x64x32 tiles, small shared memory): each kernel compiles once."""
    import sys as _sys
    import triton
    import flex_gemm  # noqa: F401  (imports its kernels)
    from flex_gemm.utils import autotuner as at
    tile = [triton.Config({"B1": 64, "B2": 64, "BK": 32}, num_stages=2, num_warps=4)]
    n_tile = n_split = 0
    for name, mod in list(_sys.modules.items()):
        if not name.startswith("flex_gemm"):
            continue
        for obj in list(vars(mod).values()):
            if isinstance(obj, at.TritonPersistentCacheAutotuner):
                if all(k in ("B1", "B2", "BK") for c in obj.configs for k in c.kwargs):
                    obj.configs, n_tile = tile, n_tile + 1
            elif isinstance(obj, at.PersistentCacheAutoTuner):
                cfgs = obj.configs or []
                if cfgs and all(set(c) == {"SPLITK"} for c in cfgs):
                    obj.configs, n_split = [{"SPLITK": 1}], n_split + 1
                elif not cfgs and obj.config_fn is not None:
                    real_fn = obj.config_fn

                    def one(*a, _f=real_fn, **kw):
                        c = _f(*a, **kw)
                        return c[:1] if c else c
                    obj.config_fn, n_split = one, n_split + 1
    print(f"[pixal3d] T4: fixed kernel configs ({n_tile} tiled, {n_split} split-K)", flush=True)


LAST = {}


def main(jobs_path):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    import torch
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    # The model's pipeline.json asks for briaai/RMBG-2.0, a gated repo. Use the open BiRefNet
    # (MIT) instead; the studio sends cut-out RGBA images anyway, so it is rarely used.
    from pixal3d.pipelines import rembg as _rembg
    _cls = _rembg.BiRefNet  # the class (the package re-exports it over the submodule name)
    _init = _cls.__init__

    def _open_init(self, model_name="ZhengPeng7/BiRefNet", *a, **kw):
        if "RMBG" in str(model_name):
            model_name = os.environ.get("PX_REMBG", "ZhengPeng7/BiRefNet")
        _init(self, model_name, *a, **kw)
    _cls.__init__ = _open_init
    import inference as PX3D  # Pixal3D's own inference script
    import o_voxel

    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    if not native_bf16 and os.environ.get("PX_TUNE_KERNELS", "0") != "1":
        fixed_kernels()
    model_path = PX3D.MODEL_PATH
    if not native_bf16 and os.environ.get("PX_FLOW_DTYPE", "float32") == "float16":
        model_path = fp16_model_dir()
    # The four stages each load the same frozen DINOv3 (and NAF): share one copy (~4 GB less RAM)
    real_build, shared = PX3D.build_image_cond_model, {}

    def build_image_cond_model(config):
        m = real_build(config)
        first = shared.setdefault(config.get("model_name"), m)
        if first is not m:
            m.model = first.model
        return m
    PX3D.build_image_cond_model = build_image_cond_model
    real_init, cache = PX3D.init_pipeline, {}

    def init_pipeline(model_path=PX3D.MODEL_PATH, device="cuda", low_vram=False):
        key = (model_path, device, low_vram)
        if key not in cache:  # load once for all jobs
            pipe = real_init(model_path, device=device, low_vram=low_vram)
            if not native_bf16 and model_path == PX3D.MODEL_PATH:
                upcast_on_gpu(pipe)
            trace_stages(pipe)
            real_run = pipe.run

            def run(*a, **kw):  # remember the camera Pixal3D used, for pasting the photo on afterwards
                LAST["camera"] = dict(kw.get("camera_params") or (a[1] if len(a) > 1 else {}))
                return real_run(*a, **kw)
            pipe.run = run
            cache[key] = pipe
        return cache[key]
    PX3D.init_pipeline = init_pipeline
    try:
        import natten  # noqa: F401  (the NAF upsampler needs it; the model is trained with NAF features)
    except Exception:
        raise SystemExit("natten is missing: Pixal3D needs it (re-run kaggle/pixal3d_setup.sh)")
    lean_naf()

    jobs = json.load(open(jobs_path))
    real_to_glb = o_voxel.postprocess.to_glb
    for k, job in enumerate(jobs):
        t0 = time.time()
        print(f"[pixal3d] generating {k + 1}/{len(jobs)}", flush=True)
        LAST["drop"] = k == len(jobs) - 1

        def to_glb(*a, **kw):  # the face count and texture size the studio asked for
            kw["decimation_target"] = int(job.get("faces", 1_000_000))
            kw["texture_size"] = int(job.get("texture", 4096))
            return real_to_glb(*a, **kw)
        o_voxel.postprocess.to_glb = to_glb
        PX3D.o_voxel.postprocess.to_glb = to_glb
        PX3D.run_inference(image_path=job["image"], output_path=job["out"], seed=int(job.get("seed", 42)),
                           model_path=model_path, low_vram=True, resolution=int(job.get("resolution", 1024)))
        torch.cuda.empty_cache()
        if job.get("photo", True) and LAST.get("camera"):
            try:  # the real photo on every camera-facing surface (faces, hands, print)
                from photo_bake import bake
                cam = {k: float(v) for k, v in LAST["camera"].items() if k in ("camera_angle_x", "distance", "mesh_scale")}
                bake(job["out"], job["image"], cam, job["out"], log=lambda m: print(m, flush=True))
            except Exception as e:
                print("[photo] skipped:", repr(e), flush=True)
            torch.cuda.empty_cache()
        if job.get("labels") and LAST.get("camera"):
            try:  # one part per person
                from photo_bake import split_parts
                cam = {k: float(v) for k, v in LAST["camera"].items() if k in ("camera_angle_x", "distance", "mesh_scale")}
                split_parts(job["out"], job["image"], job["labels"], cam, job["out"], log=lambda m: print(m, flush=True))
            except Exception as e:
                print("[parts] skipped:", repr(e), flush=True)
        try:  # colour check: how saturated the photo and the baked texture are (99th percentile, 0-255)
            import numpy as np
            import trimesh
            from PIL import Image
            im = np.asarray(Image.open(job["image"]).convert("RGBA")).reshape(-1, 4).astype(float)
            im = im[im[:, 3] > 128, :3]
            g = list(trimesh.load(job["out"]).geometry.values())[0]
            tx = np.asarray(g.visual.material.baseColorTexture.convert("RGB")).reshape(-1, 3).astype(float)
            sat = lambda a: float(np.percentile(a.max(1) - a.min(1), 99)) if len(a) else -1
            print(f"[pixal3d] colour: photo {sat(im):.0f}, texture {sat(tx):.0f}", flush=True)
        except Exception as e:
            print("[pixal3d] colour check skipped:", repr(e), flush=True)
        print(f"[pixal3d] done {k + 1}/{len(jobs)} in {time.time() - t0:.0f}s, peak GPU "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
