"""Pixal3D in its own process and Python environment (see kaggle/pixal3d_setup.sh).

    PX/env/bin/python pixal_worker.py jobs.json
    jobs.json: [{"image": in.png, "out": out.glb, "faces": 1000000, "texture": 4096,
                 "resolution": 1024, "seed": 42}, ...]

Pixal3D generates the model aligned with the photo's pixels (no canonical-pose guessing), with PBR
texture baked in, so no separate painting step is needed. On GPUs without native bfloat16 (T4 =
Turing) the bf16 flow models are run in float32 instead; low-VRAM mode keeps one model on the GPU at
a time (~10-12 GB peak), which fits a 15 GB T4.
"""
import json
import os
import shutil
import sys
import time

PX = os.environ.get("PX_DIR", "/kaggle/working/px")
REPO = os.path.join(PX, "Pixal3D")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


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


def main(jobs_path):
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
    model_path = PX3D.MODEL_PATH if native_bf16 else fp16_model_dir()
    try:
        import natten  # noqa: F401  (needed by the NAF upsampler)
    except Exception:
        print("[pixal3d] natten not installed: NAF upsampler off", flush=True)
        for cfg in PX3D.IMAGE_COND_CONFIGS.values():
            cfg["use_naf_upsample"] = False

    jobs = json.load(open(jobs_path))
    real_to_glb = o_voxel.postprocess.to_glb
    for k, job in enumerate(jobs):
        t0 = time.time()
        print(f"[pixal3d] generating {k + 1}/{len(jobs)}", flush=True)

        def to_glb(*a, **kw):  # the face count and texture size the studio asked for
            kw["decimation_target"] = int(job.get("faces", 1_000_000))
            kw["texture_size"] = int(job.get("texture", 4096))
            return real_to_glb(*a, **kw)
        o_voxel.postprocess.to_glb = to_glb
        PX3D.o_voxel.postprocess.to_glb = to_glb
        PX3D.run_inference(image_path=job["image"], output_path=job["out"], seed=int(job.get("seed", 42)),
                           model_path=model_path, low_vram=True, resolution=int(job.get("resolution", 1024)))
        torch.cuda.empty_cache()
        print(f"[pixal3d] done {k + 1}/{len(jobs)} in {time.time() - t0:.0f}s, peak GPU "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
