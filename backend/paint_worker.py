"""Texture painting in its own process (Hunyuan3D-Paint).

Run by HunyuanEngine so that, if painting runs out of memory on a small GPU/RAM machine,
only this process dies and the server still returns the untextured shape.

    python paint_worker.py shape.glb subject.png textured.glb
"""
import sys


def main(mesh_path, image_path, out_path):
    import torch
    import trimesh
    from PIL import Image
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    print("[paint] loading Hunyuan3D-Paint (first time downloads several GB)", flush=True)
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    print("[paint] painting", flush=True)
    mesh = trimesh.load(mesh_path, force="mesh")
    with torch.inference_mode():
        mesh = paint(mesh, image=Image.open(image_path))
    mesh.export(out_path)
    print("[paint] done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
