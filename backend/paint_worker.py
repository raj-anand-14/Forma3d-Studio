"""Texture painting in its own process (Hunyuan3D-Paint).

Run by HunyuanEngine so that, if painting runs out of memory on a small GPU/RAM machine,
only this process dies and the server still returns the untextured shape.

    python paint_worker.py shape.glb subject.png textured.glb [back.png]
"""
import sys


def main(mesh_path, image_path=None, out_path=None, back_path=None):
    """One job (argv: shape.glb subject.png textured.glb [back.png]) or several from a JSON file
    (argv: jobs.json; [{"mesh", "image", "out", "photo"?, "back"?}, ...]) with the model loaded once."""
    import torch
    import trimesh
    from PIL import Image
    from hd_paint import load_painter

    if mesh_path.endswith(".json"):
        import json
        jobs = json.load(open(mesh_path))
    else:
        jobs = [{"mesh": mesh_path, "image": image_path, "out": out_path, "back": back_path}]
    print("[paint] loading Hunyuan3D-Paint (first time downloads several GB)", flush=True)
    paint = load_painter()
    for k, job in enumerate(jobs):
        print(f"[paint] painting {k + 1}/{len(jobs)}", flush=True)
        mesh = trimesh.load(job["mesh"], force="mesh")
        with torch.inference_mode():
            mesh = paint(mesh, image=Image.open(job["image"]),
                         back=Image.open(job["back"]) if job.get("back") else None,
                         photo=Image.open(job["photo"]) if job.get("photo") else None)
        mesh.export(job["out"])
        print(f"[paint] done {k + 1}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
