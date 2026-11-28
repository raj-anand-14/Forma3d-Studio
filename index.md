---
layout: default
---

<p style="text-align:center;margin:0 0 2rem">
  <a class="btn launch" href="frontend/">Launch the 3D Studio →</a>
</p>

Upload a photo or drawing, choose **Individual** (one object) or **Group** (several objects or a scene), and get a 3D model in `.glb` format that you can rotate, inspect and download.

> This hosted version runs in **demo mode**: it builds a quick relief model in your browser. For real AI models, run the backend on a GPU server. See [Run it yourself](#run-it-yourself).

## How it works

<div class="steps">
  <div><b>1</b>Upload a PNG, JPG or WEBP image. Plain backgrounds work best.</div>
  <div><b>2</b>Pick <strong>Individual</strong> for one object or <strong>Group</strong> for a scene.</div>
  <div><b>3</b>The backend runs <strong>TripoSG</strong> (one object) or <strong>MIDI-3D</strong> (several objects).</div>
  <div><b>4</b>Inspect the result in 9 render modes, cut through it layer by layer, and download the GLB.</div>
</div>

## Ideas board

<div class="board">
  <div class="lane done">
    <h3>Done <span>5</span></h3>
    <div class="card"><b>Individual &amp; Group modes</b><small>TripoSG for one object, MIDI-3D for scenes</small></div>
    <div class="card"><b>9 render modes</b><small>Textured, clay, normals, wireframe, points, X-ray, height, matcap…</small></div>
    <div class="card"><b>Layer-by-layer build</b><small>Height slider and build animation</small></div>
    <div class="card"><b>Parts &amp; explode view</b><small>Show, hide and solo each object</small></div>
    <div class="card"><b>FastAPI job server</b><small>Queue, progress, GLB download</small></div>
  </div>
  <div class="lane next">
    <h3>Next <span>4</span></h3>
    <div class="card"><b>Full PBR textures</b><small>Add MV-Adapter so the back of the model is painted too</small></div>
    <div class="card"><b>Smarter group splitting</b><small>SAM 2 / Grounded-SAM for touching objects</small></div>
    <div class="card"><b>Text to 3D</b><small>Prompt → image (FLUX/SDXL) → 3D</small></div>
    <div class="card"><b>Auto-rigging</b><small>UniRig skeletons for characters</small></div>
  </div>
  <div class="lane idea">
    <h3>Ideas <span>5</span></h3>
    <div class="card"><b>Multi-view input</b><small>Upload front, side and back photos</small></div>
    <div class="card"><b>Export to FBX / OBJ / USDZ</b><small>For Unity, Unreal and AR on iPhone</small></div>
    <div class="card"><b>Style presets</b><small>Low-poly, voxel, cartoon, realistic</small></div>
    <div class="card"><b>Accounts &amp; credits</b><small>Sign-in, history and usage limits</small></div>
    <div class="card"><b>3D print check</b><small>Make the mesh watertight and set a size in mm</small></div>
  </div>
</div>

Have an idea? [Open an issue](https://github.com/raj-anand-14/Forma3d-Studio/issues/new) and it can join the board.

## Run it yourself

```bash
git clone https://github.com/raj-anand-14/Forma3d-Studio.git
cd Forma3d-Studio/backend
pip install -r requirements.txt
uvicorn server:app --port 8000      # open http://localhost:8000
```

For the real AI models on an NVIDIA GPU (8 GB+ VRAM), run `bash setup_gpu.sh`, then start the server with `FORMA3D_ENGINE=triposg`. The full guide is in the [README](https://github.com/raj-anand-14/Forma3d-Studio#readme).

## Built on

- [TripoSG](https://github.com/VAST-AI-Research/TripoSG) and [MIDI-3D](https://github.com/VAST-AI-Research/MIDI-3D) by VAST AI Research (the team behind Tripo)
- [three.js](https://threejs.org) for the 3D viewer, [FastAPI](https://fastapi.tiangolo.com) for the server
