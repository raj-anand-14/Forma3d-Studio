#!/usr/bin/env bash
# One-time setup for real AI generation on a Linux machine with an NVIDIA GPU (>= 8 GB VRAM).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party

git clone https://github.com/VAST-AI-Research/TripoSG.git third_party/TripoSG || true
git clone https://github.com/VAST-AI-Research/MIDI-3D.git third_party/MIDI-3D || true

# Install PyTorch for your CUDA version first, e.g.:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt huggingface_hub
pip install -r third_party/TripoSG/requirements.txt
pip install -r third_party/MIDI-3D/requirements.txt

echo
echo "Done. Start the server with:"
echo "  FORMA3D_ENGINE=triposg TRIPOSG_DIR=third_party/TripoSG MIDI_DIR=third_party/MIDI-3D uvicorn server:app --host 0.0.0.0 --port 8000"
