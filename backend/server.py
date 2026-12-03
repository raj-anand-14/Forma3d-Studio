"""Forma3D backend: a small job API in front of open-source image-to-3D models.

  POST /api/generate   multipart form: image, mode=individual|group, quality, texture, seed,
                       max_objects, mask (optional, group mode)  -> {"job_id": ...}
  GET  /api/jobs/{id}  -> {"status", "progress", "stage", "result_url", "error"}
  POST /api/people     multipart form: image, hints (JSON [[person, x, y], ...]) -> {"people", "labels"}
                       (labels: PNG data URL, pixel value = person number, 0 = background)
  GET  /api/health     -> {"engine": ...}
  GET  /               -> the web UI (frontend/index.html)

Engine is chosen with FORMA3D_ENGINE:
  mock     (default) CPU-only relief mesh, for UI development
  triposg  TripoSG for Individual, MIDI-3D for Group (needs an NVIDIA GPU)
  hunyuan  Hunyuan3D-2 shape + texture (needs an NVIDIA GPU; free on Google Colab)
"""
import os
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pipelines import get_engine

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("FORMA3D_OUTPUT", ROOT / "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
FRONTEND = ROOT.parent / "frontend"
MAX_BYTES = 20 * 1024 * 1024
QUALITY_FACES = {"low": 10_000, "medium": 50_000, "high": 200_000, "ultra": 500_000, "max": 2_000_000, "extreme": 3_000_000, "ultimate": 5_000_000}

engine = get_engine(os.environ.get("FORMA3D_ENGINE", "mock"))
# One GPU job at a time; others wait in the queue.
pool = ThreadPoolExecutor(max_workers=int(os.environ.get("FORMA3D_WORKERS", "1")))
jobs: dict[str, dict] = {}
lock = threading.Lock()

app = FastAPI(title="Forma3D")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("FORMA3D_CORS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


def _update(job_id: str, **kw):
    with lock:
        jobs[job_id].update(kw)


class Cancelled(Exception):
    pass


cancelled: set[str] = set()


def _run(job_id: str, params: dict):
    def progress(pct: float, stage: str):
        if job_id in cancelled:  # stops at the next step the engine reports
            raise Cancelled()
        _update(job_id, progress=round(pct, 1), stage=stage, status="running")

    if job_id in cancelled:
        _update(job_id, status="cancelled", stage="Cancelled")
        return
    print(f"[forma3d] job {job_id} started", flush=True)
    try:
        out_path = OUT / f"{job_id}.glb"
        engine.warning = None
        engine.people_info = None
        opts = params.pop("opts", {})
        engine._tex8k, engine._parts = opts.get("tex8k", False), opts.get("parts", False)
        engine.generate(output_path=out_path, progress=progress, **params)
        extra = {"downloads": {"glb": f"/api/files/{job_id}.glb"}}
        if opts.get("parts"):
            _split_components(out_path)
        if opts.get("smart"):
            progress(96, "Smart Mesh: clean quad topology")
            from smart_mesh import smart_mesh
            q_glb, q_obj = OUT / f"{job_id}_quad.glb", OUT / f"{job_id}_quad.obj"
            try:
                n = smart_mesh(out_path, q_glb, q_obj, target_faces=int(opts.get("smart_faces", 6000)))
                extra = {"downloads": {"glb": f"/api/files/{job_id}_quad.glb", "obj": f"/api/files/{job_id}_quad.obj",
                                       "hd_glb": f"/api/files/{job_id}.glb"}, "topology": "quad", "quads": n}
                out_path = q_glb
            except Exception as e:  # never lose the model over the quad step
                traceback.print_exc()
                engine.warning = f"Smart Mesh could not make quads ({e}); here is the HD model instead."
        if getattr(engine, "people_info", None):
            extra["people"] = engine.people_info
        _update(job_id, status="done", progress=100, stage="Done", result_url=f"/api/files/{out_path.name}",
                warning=getattr(engine, "warning", None), **extra)
    except Exception as e:  # report the failure to the UI, with the cause, and log the full traceback
        if job_id in cancelled:
            _update(job_id, status="cancelled", stage="Cancelled")
            return
        traceback.print_exc()
        tb = traceback.format_exc().strip().splitlines()
        where = next((l.strip() for l in reversed(tb) if l.strip().startswith("File ")), "")
        _update(job_id, status="failed", error=(f"{type(e).__name__}: {e}"[:600] + (f" | at {where}" if where else "")), stage="Failed")


def _split_components(path):
    """Generate in parts, for models that came out as one mesh: one part per separate piece."""
    import trimesh
    scene = trimesh.load(path)
    if isinstance(scene, trimesh.Trimesh):
        scene = trimesh.Scene(scene)
    if len(scene.geometry) != 1:
        return  # already in parts (one per person)
    node = scene.graph.nodes_geometry[0]
    xf, gname = scene.graph[node]
    g = scene.geometry[gname]
    pieces = [p for p in g.split(only_watertight=False) if len(p.faces) >= max(200, len(g.faces) // 200)]
    if len(pieces) < 2:
        return
    out = trimesh.Scene()
    for i, p in enumerate(sorted(pieces, key=lambda p: -len(p.faces))):
        p.apply_transform(xf)
        out.add_geometry(p, node_name=f"part_{i + 1}", geom_name=f"part_{i + 1}")
    out.export(path, file_type="glb", include_normals=True)


async def _read_limited(f: UploadFile) -> bytes:
    data = await f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 20 MB")
    return data


@app.get("/api/health")
def health():
    info = {"engine": engine.name, "models": ["hunyuan"] + (["pixal3d"] if getattr(engine, "pixal_dir", lambda: None)() else [])}
    with lock:
        info["busy"] = any(j.get("status") in ("queued", "running") for j in jobs.values())
    info["hd_input"] = os.path.exists(os.environ.get("FORMA3D_ESRGAN", "RealESRGAN_x4plus.pth"))
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = f"{p.name} · {p.total_memory // 2**30} GB"
    except Exception:
        pass
    return info


@app.post("/api/generate")
async def generate(
    image: UploadFile = File(...),
    mode: str = Form("individual"),
    quality: str = Form("medium"),
    texture: bool = Form(True),
    seed: int = Form(42),
    max_objects: int = Form(6),
    mask: UploadFile | None = File(None),
    back: UploadFile | None = File(None),
    hints: str = Form(""),
    model: str = Form("hunyuan"),
    parts: bool = Form(False),
    texture_8k: bool = Form(False),
    topology: str = Form("triangle"),
    smart_faces: int = Form(6000),
    people_labels: UploadFile | None = File(None),
):
    if mode not in ("individual", "group"):
        raise HTTPException(400, "mode must be 'individual' or 'group'")
    if quality not in QUALITY_FACES:
        raise HTTPException(400, "quality must be low, medium, high, ultra, max, extreme or ultimate")
    if image.content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(400, "Upload a PNG, JPG or WEBP image")

    job_id = uuid.uuid4().hex[:12]
    job_dir = OUT / job_id
    job_dir.mkdir()
    img_path = job_dir / "input.png"
    img_path.write_bytes(await _read_limited(image))
    mask_path = None
    if mask is not None and mask.filename:
        mask_path = job_dir / "mask.png"
        mask_path.write_bytes(await _read_limited(mask))

    back_path = None
    if back is not None and back.filename:
        back_path = job_dir / "back.png"
        back_path.write_bytes(await _read_limited(back))
    params = dict(image_path=img_path, back_path=back_path, mode=mode, faces=QUALITY_FACES[quality], texture=texture,
                  seed=seed, max_objects=max(2, min(12, max_objects)), mask_path=mask_path, work_dir=job_dir)
    if model not in ("hunyuan", "pixal3d"):
        raise HTTPException(400, "model must be hunyuan or pixal3d")
    smart = topology == "quad"
    if smart:
        # Smart Mesh is a low-poly quad model: the fast path (Hunyuan3D-2 turbo shape, a 50k-200k base)
        # is all the remesher needs. Pixal3D's 1M-face, 20-minute run would only be thrown away.
        params["faces"] = min(params["faces"], 200_000)
    elif model == "pixal3d":
        params["model"] = model
    h = _hints(hints)
    if h:
        params["hints"] = h
    if people_labels is not None and people_labels.filename:
        # the split the user checked (and fixed) in "Check people": build exactly that, don't guess again
        lab_path = job_dir / "people_labels.png"
        lab_path.write_bytes(await _read_limited(people_labels))
        params["people_labels"] = lab_path
    params["opts"] = {"parts": parts, "tex8k": texture_8k, "smart": topology == "quad",
                      "smart_faces": max(500, min(50_000, smart_faces))}
    with lock:
        jobs[job_id] = {"status": "queued", "progress": 0, "stage": "Queued", "result_url": None, "error": None, "warning": None}
    pool.submit(_run, job_id, params)
    return {"job_id": job_id}


def _run_person(job_id: str, params: dict):
    """One person of a group photo, built for another Forma3D server (the Kaggle <-> Colab pair)."""
    def progress(pct: float, stage: str):
        _update(job_id, progress=round(pct, 1), stage=stage, status="running")
    try:
        from PIL import Image
        d = params["dir"]
        engine.warning = None
        engine._tex8k = params["tex8k"]
        res = engine.build_person(Image.open(d / "comp.png"), Image.open(d / "vis.png"), target=params["target"],
                                  huge=params["huge"], split=params["split"], octree=params["octree"], seed=params["seed"],
                                  texture=params["texture"], work_dir=d, tag="person", progress=progress)
        out = OUT / f"{job_id}.glb"
        import shutil
        shutil.copyfile(res, out)
        _update(job_id, status="done", progress=100, stage="Done", result_url=f"/api/files/{out.name}", warning=engine.warning)
    except Exception as e:
        traceback.print_exc()
        _update(job_id, status="failed", error=f"{type(e).__name__}: {e}"[:600], stage="Failed")


@app.post("/api/person")
async def person(comp: UploadFile = File(...), vis: UploadFile = File(...), target: int = Form(...), huge: bool = Form(False),
                 split: int = Form(4), octree: int = Form(512), seed: int = Form(42), texture: bool = Form(True),
                 tex8k: bool = Form(False)):
    """Build one person of a group photo (shape + texture + detail) for another server; poll /api/jobs/{id}."""
    if not hasattr(engine, "build_person"):
        raise HTTPException(501, f"The {engine.name} engine can't build people")
    job_id = uuid.uuid4().hex[:12]
    d = OUT / job_id
    d.mkdir()
    (d / "comp.png").write_bytes(await _read_limited(comp))
    (d / "vis.png").write_bytes(await _read_limited(vis))
    params = dict(dir=d, target=max(1000, min(5_000_000, target)), huge=huge, split=max(1, min(16, split)),
                  octree=max(256, min(768, octree)), seed=seed, texture=texture, tex8k=tex8k)
    with lock:
        jobs[job_id] = {"status": "queued", "progress": 0, "stage": "Queued", "result_url": None, "error": None, "warning": None}
    pool.submit(_run_person, job_id, params)
    return {"job_id": job_id}


@app.post("/api/self")
async def set_self(body: dict):
    """The notebook tells the server its own public link, so it never picks itself as the second GPU."""
    u = str(body.get("url", ""))
    if u.startswith("https://") and hasattr(engine, "self_url"):
        engine.self_url = u
    return {"ok": True}


def _hints(text):
    """[[person (1-based), x, y], ...] from the studio -> [(person 0-based, x, y), ...]"""
    import json
    try:
        return [(int(p) - 1, float(x), float(y)) for p, x, y in json.loads(text or "[]")][:64]
    except Exception:
        raise HTTPException(400, "hints must be a JSON list of [person, x, y]")


@app.post("/api/people")
async def people(image: UploadFile = File(...), hints: str = Form(""), max_people: int = Form(6)):
    """Split the photo into people (same method as generation), so the user can check and fix it."""
    import asyncio
    import base64
    import io
    import numpy as np
    from PIL import Image
    if not hasattr(engine, "people"):
        raise HTTPException(501, f"The {engine.name} engine can't split people")
    with lock:
        busy = any(j.get("status") in ("queued", "running") for j in jobs.values())
    if busy:  # the GPU works on one thing at a time; don't leave the user waiting behind a 20-minute job
        raise HTTPException(409, "The GPU is busy making a model. Check people when it has finished.")
    data = await _read_limited(image)
    tmp = OUT / f"people_{uuid.uuid4().hex[:8]}.png"
    tmp.write_bytes(data)
    try:
        # same queue as generation, so it never fights a running job for the GPU
        masks = await asyncio.get_running_loop().run_in_executor(
            pool, lambda: engine.people(tmp, hints=_hints(hints), max_people=max(2, min(6, max_people))))
    finally:
        tmp.unlink(missing_ok=True)
    if not masks:
        try:
            import group
            why = group.LAST_DETECT
        except Exception:
            why = ""
        return {"people": 0, "labels": None, "why": why}
    lab = np.zeros(masks[0].shape, np.uint8)
    for i, m in enumerate(masks):
        lab[m] = i + 1
    buf = io.BytesIO()
    Image.fromarray(lab).save(buf, "PNG")
    return {"people": len(masks), "labels": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


@app.get("/api/log")
def log_tail(lines: int = 80):
    """The end of the server log (errors and stage timings), for troubleshooting from the studio."""
    path = Path(os.environ.get("FORMA3D_LOG", "/kaggle/working/server.log"))
    if not path.exists():
        raise HTTPException(404, "No log file")
    text = path.read_text(errors="replace").splitlines()[-max(1, min(lines, 400)):]
    return {"lines": text}


@app.get("/api/jobs")
def recent_jobs():
    """The latest jobs (newest last): id, status and stage."""
    with lock:
        return [{"id": k, "status": v.get("status"), "stage": v.get("stage")} for k, v in list(jobs.items())[-10:]]


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    with lock:
        j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    """Stop a queued or running generation (the GPU is freed within seconds)."""
    with lock:
        j = jobs.get(job_id)
        if not j:
            raise HTTPException(404, "Unknown job")
        if j["status"] in ("done", "failed", "cancelled"):
            return {"status": j["status"]}
        cancelled.add(job_id)
        was = j["status"]
        if was == "queued":
            j.update(status="cancelled", stage="Cancelled")
    if was == "running" and hasattr(engine, "cancel"):
        engine.cancel()
    return {"status": "cancelling" if was == "running" else "cancelled"}


@app.get("/api/jobs/{job_id}/people/{n}.png")
def person_preview(job_id: str, n: int):
    """The picture each person was built from (their hidden parts completed), for the studio to show."""
    path = OUT / job_id / "people" / f"person{n}_comp.png"
    if not job_id.isalnum() or not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="image/png")


@app.get("/api/files/{name}")
def files(name: str):
    path = (OUT / name).resolve()
    types = {".glb": "model/gltf-binary", ".obj": "model/obj"}
    if path.parent != OUT.resolve() or path.suffix not in types or not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type=types[path.suffix], filename=name)


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="ui")
