# Forma3D Studio

A self-hosted image-to-3D generator in the style of Tripo AI. Upload an image, choose **Individual** (one object) or **Group** (several objects / a scene), and get a `.glb` model you can view, rotate and download.

| Mode | Model | What you get |
|---|---|---|
| Individual | [TripoSG](https://github.com/VAST-AI-Research/TripoSG) (VAST / Tripo, 1.5B) | one mesh |
| Group | [MIDI-3D](https://github.com/VAST-AI-Research/MIDI-3D) (VAST, CVPR 2025) | one GLB with a separate node per object |
| Mock (default) | built-in relief generator, CPU only | a quick placeholder, for building the UI |

## Project layout

```
frontend/index.html     Web UI (three.js viewer, upload, Individual/Group, settings, history)
backend/server.py       FastAPI job API + serves the UI
backend/pipelines.py    Mock engine and TripoSG / MIDI-3D engine
backend/setup_gpu.sh    Clones the model repos and installs their dependencies
```

## Run it in 2 minutes (no GPU)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --reload --port 8000
```

Open http://localhost:8000. The header shows **Engine: mock**.

### No server? Pick an engine in the UI
Without a backend (on GitHub Pages, or opening `index.html` directly), *Settings → Engine* offers:

| Engine | What it does | Notes |
|---|---|---|
| **Cloud AI** | Calls the public [TripoSG](https://huggingface.co/spaces/VAST-AI/TripoSG) / [MIDI-3D](https://huggingface.co/spaces/VAST-AI/MIDI-3D) Hugging Face Spaces from the browser | Real 3D models. Free ZeroGPU quota per day; a free HF token (stored only in your browser) raises it |
| **In-browser AI** | RMBG-1.4 background removal + Depth Anything V2 depth, via transformers.js | About 70 MB download the first time. Front-facing 2.5D relief |
| **Basic demo** | Corner-colour background removal and an inflated relief | Instant, offline, plain backgrounds only |

## Real AI models (GPU)

Needs Linux + an NVIDIA GPU with at least 8 GB VRAM (a 24 GB card is comfortable for Group mode). Rented options: RunPod, Lambda, Vast.ai, or a Colab/Kaggle GPU for testing.

```bash
cd backend
bash setup_gpu.sh
FORMA3D_ENGINE=triposg TRIPOSG_DIR=third_party/TripoSG MIDI_DIR=third_party/MIDI-3D \
  uvicorn server:app --host 0.0.0.0 --port 8000
```

The first request downloads the weights from Hugging Face (`VAST-AI/TripoSG`, `briaai/RMBG-1.4`, `VAST-AI/MIDI-3D`), so it takes a few minutes.

### How Group mode works
MIDI-3D needs an *instance mask*: a PNG where each object's pixels have its own number (1, 2, 3…). You can upload one in the UI. Without one, the backend makes one by removing the background and splitting the foreground into connected regions. That works when objects don't touch. For crowded scenes, add Grounded-SAM / SAM 2 in `pipelines.py → TripoEngine._group`.

### Textures
TripoSG and MIDI-3D produce **geometry**. The *Texture* switch colours the mesh by projecting your photo from the front. That's quick, but the back of the object isn't painted properly. For full textures, add a texturing model such as [MV-Adapter](https://github.com/huanngzh/MV-Adapter) in `colour_from_image()`.

## Free realistic models (no paid services)

| Route | Quality | Limit | Setup |
|---|---|---|---|
| **Kaggle GPU, recommended** ([notebook](kaggle/Forma3D_GPU_Server_Kaggle.ipynb)) | Hunyuan3D-2 shape + texture, painting on its own GPU | ~30 GPU hours / week, 30 GB RAM, 2 × T4 | Verify phone → New Notebook → File → Import Notebook → GPU T4 x2 + Internet on → Run All |
| **Google Colab GPU** ([open notebook](https://colab.research.google.com/github/raj-anand-14/Forma3d-Studio/blob/main/colab/Forma3D_GPU_Server.ipynb)) | Hunyuan3D-2 shape + texture | none per day; Colab sessions last a few hours | Runtime → T4 GPU → Run all → click the link it prints |
| **Hugging Face Spaces** | TRELLIS, Hunyuan3D-2, TripoSG, Stable Fast 3D | about 3 runs / 5 GPU-min a day with a free account (2 min without) | Paste a free Read token in Settings |
| **In-browser Quick Mesh** | front-facing relief | none | nothing |

The notebook runs `backend/server.py` with `FORMA3D_ENGINE=hunyuan` and exposes it through a free Cloudflare quick tunnel. Opening the printed link (`…/frontend/?server=https://…trycloudflare.com`) connects the studio, and **HD Model** then uses that GPU.

## Multi-view: accurate backs

Pick **Multi-view** in the Generate card. Upload real back / left / right photos for the closest match, or press **AI-generate back & side views** (MV-Adapter by VAST draws them from the front image). The views go to **Hunyuan3D-2mv**, which builds the model from all of them, so the back is modelled instead of guessed. On Hugging Face this uses two of the free daily runs (views + model).

## Workspace features

- **Views:** Solid, Textured, Normal · smooth/flat shading · PBR on/off with metallic and roughness · styles: Unlit, Cartoon (toon + outline), Sketch (hatching), Hologram · 16 render modes in total
- **Canvas:** environment presets (Studio, Sunset, Night, Neon, White), HDR reflections, exposure, lighting presets, camera views and field of view, reset camera, grid, axis gizmo, Topology / Faces / Vertices readout
- **Segmentation:** *Custom* (type a prompt such as "separate the man and the woman"; the words are parsed into parts, found in the input image with CLIPSeg, and the mesh is cut to match) or *Auto* (connected pieces or spatial clusters)
- **Topology:** triangle or quad-dominant (triangle pairing); OBJ export keeps the quads · retopology (simplify) · Smart UV unwrap
- **Actions:** undo/redo (Ctrl+Z / Ctrl+Y), regenerate, 3D print check (watertight, open and non-manifold edges, size in mm, volume) with scaled STL export, favourites, export GLB / OBJ / STL / PNG

## API

```
POST /api/generate   form-data: image, mode=individual|group, quality=low|medium|high,
                     texture=true|false, seed, max_objects, mask (optional)
                     -> {"job_id": "..."}
GET  /api/jobs/{id}  -> {"status": "queued|running|done|failed", "progress", "stage", "result_url"}
GET  /api/files/{id}.glb
GET  /api/health     -> {"engine": "mock|triposg"}
```

To host the UI somewhere else (e.g. GitHub Pages) and point it at your GPU server, add this before the scripts in `index.html`:
`<script>window.FORMA3D_API = "https://your-gpu-server:8000"</script>`

## Ideas for next steps
- Text-to-3D: generate an image with FLUX / SDXL first, then send it through the same pipeline
- Auto-rigging with [UniRig](https://github.com/VAST-AI-Research/UniRig)
- Accounts, credits and a job queue (Redis + RQ) for many users

## Licenses
TripoSG is MIT and MIDI-3D is Apache-2.0. Check each model's license before commercial use. This project is MIT.
