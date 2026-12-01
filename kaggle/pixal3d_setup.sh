#!/usr/bin/env bash
# Forma3D: install Pixal3D (pixel-aligned image-to-3D, SIGGRAPH 2026, TRELLIS.2 backbone) on a free
# Kaggle / Colab T4 GPU, in its own virtual environment so the Hunyuan3D server keeps its packages.
#
#   bash kaggle/pixal3d_setup.sh            # ~20-40 min the first time (compiles CUDA extensions)
#   tail -f /kaggle/working/px/setup.log    # progress
#
# The last line of the log is "PIXAL3D READY" or "PIXAL3D NOT READY: <what failed>".
set -u
PX=${PX_DIR:-/kaggle/working/px}
mkdir -p "$PX/ext" && cd "$PX" || exit 1
exec > >(tee -a "$PX/setup.log") 2>&1
step() { echo; echo "=== $(date +%T) $*"; }
FAILED=""
fail() { echo "FAIL $1"; FAILED="$FAILED $1"; }

# T4 = compute capability 7.5. Build only for the GPU we have (much faster).
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(python -c 'import torch;c=torch.cuda.get_device_capability(0);print(f"{c[0]}.{c[1]}")' 2>/dev/null || echo 7.5)}"
# CUDA compiles take ~3-4 GB RAM per job. Leave room for the GPU server running next to us (Kaggle has
# 31 GB, and the server needs ~15 GB while painting): 2 jobs unless MAX_JOBS says otherwise.
export MAX_JOBS=${MAX_JOBS:-2}
echo "CUDA arch $TORCH_CUDA_ARCH_LIST, $MAX_JOBS build jobs"

step "virtual environment (shares the system PyTorch)"
# Kaggle's Python has no ensurepip, so the venv is made without its own pip and uses the system pip
# module, which installs into the venv (sys.prefix). Never continue outside the venv: that would change
# the packages the Hunyuan server depends on.
[ -f env/bin/activate ] || { rm -rf env; python -m venv --system-site-packages --without-pip env; }
if [ ! -f env/bin/activate ]; then echo "PIXAL3D NOT READY: could not create the virtual environment"; exit 1; fi
. env/bin/activate
pip() { "$PX/env/bin/python" -m pip "$@"; }
case "$(python -c 'import sys;print(sys.prefix)')" in
  "$PX/env") ;;
  *) echo "PIXAL3D NOT READY: not inside the virtual environment"; exit 1 ;;
esac
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"

step "python packages"
pip install -q imageio imageio-ffmpeg easydict ninja zstandard kornia timm plyfile lpips tqdm trimesh \
    opencv-python-headless "transformers==4.57.3" "diffusers==0.37.1" "accelerate==1.13.0" "huggingface_hub<1.0" || fail pip
pip install -q "git+https://github.com/microsoft/MoGe.git" || fail moge
pip install -q https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl || fail utils3d

step "sources"
[ -d Pixal3D ] || git clone -q --depth 1 https://github.com/TencentARC/Pixal3D.git || fail clone-pixal3d
[ -d TRELLIS.2 ] || git clone -q --depth 1 --recursive https://github.com/microsoft/TRELLIS.2.git || fail clone-trellis2

build() {  # build <module to import as the check> <pip args...>; OPTIONAL=1 only warns on failure
  local mod=$1; shift
  local log="ext/${mod%%.*}.log"
  if python -c "import $mod" 2>/dev/null; then echo "OK   $mod (already installed)"; return; fi
  step "build $mod"
  if pip install -v --no-build-isolation "$@" > "$log" 2>&1 && python -c "import $mod" 2>>"$log"; then
    echo "OK   $mod"
  else
    grep -iE "error|fatal" "$log" | grep -v "^ *warning" | tail -15; tail -8 "$log"
    if [ "${OPTIONAL:-0}" = 1 ]; then echo "SKIP $mod (optional)"; else fail "$mod"; fi
  fi
}
[ -d ext/nvdiffrast ] || git clone -q -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git ext/nvdiffrast
build nvdiffrast ext/nvdiffrast
[ -d ext/nvdiffrec ] || git clone -q -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git ext/nvdiffrec
# only used for environment-lit preview renders, not for making the model
OPTIONAL=1 build nvdiffrec_render ext/nvdiffrec
[ -d ext/CuMesh ] || git clone -q --recursive https://github.com/JeffreyXiang/CuMesh.git ext/CuMesh
build cumesh ext/CuMesh
[ -d ext/FlexGEMM ] || git clone -q --recursive https://github.com/JeffreyXiang/FlexGEMM.git ext/FlexGEMM
# Kaggle's system Python ships an unrelated older "flex_gemm"; check for the part o-voxel needs and
# install the real one into the venv (which comes first on the path)
build flex_gemm.ops.grid_sample --force-reinstall --no-deps ext/FlexGEMM
build o_voxel --no-deps TRELLIS.2/o-voxel

# NATTEN runs the NAF feature upsampler, which the Pixal3D models were trained with: required.
# Building it takes 30-60 min on Kaggle (CUDA kernels for this GPU only).
step "natten (30-60 min)"
if python -c "import natten" 2>/dev/null; then echo "OK   natten (already installed)"
elif NATTEN_CUDA_ARCH="$TORCH_CUDA_ARCH_LIST" NATTEN_N_WORKERS=$MAX_JOBS \
     pip install --no-build-isolation "natten==0.21.0" > ext/natten.log 2>&1 && python -c "import natten"; then
  echo "OK   natten"
else
  tail -15 ext/natten.log; fail natten
fi

step "model weights (about 13 GB, downloaded once)"
python - <<'EOF' || fail weights
from huggingface_hub import snapshot_download
for repo in ["TencentARC/Pixal3D", "camenduru/dinov3-vitl16-pretrain-lvd1689m", "Ruicheng/moge-2-vitl"]:
    print("downloading", repo, flush=True)
    snapshot_download(repo)
print("weights ready")
EOF

# packages installed later (MoGe, utils3d) can pull a newer huggingface_hub than transformers accepts
pip install -q "huggingface_hub<1.0" || fail hub-pin

step "import check"
cd "$PX/Pixal3D" && ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa python -c "
import pixal3d, o_voxel, cumesh, flex_gemm, nvdiffrast.torch, natten
from pixal3d.pipelines import Pixal3DImageTo3DPipeline
print('imports fine')" || fail imports
cd "$PX"

echo
if [ -z "$FAILED" ]; then echo "PIXAL3D READY"; else echo "PIXAL3D NOT READY:$FAILED"; fi
