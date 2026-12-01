"""Check photo pasting + parts on an existing Pixal3D model (run with the Pixal3D environment's python).
    /kaggle/working/px/env/bin/python kaggle/test_photo_bake.py <job dir with pixal.glb, subject.png, labels.png?> <camera_angle_x> <distance>
"""
import os
import shutil
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from photo_bake import bake, split_parts  # noqa: E402

d, fov, dist = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
cam = {"camera_angle_x": fov, "distance": dist, "mesh_scale": 1.0}
src, out = os.path.join(d, "pixal.glb"), os.path.join(d, "test_baked.glb")
shutil.copyfile(src, out)
print("bake:", bake(out, os.path.join(d, "subject.png"), cam, out))
lab = sys.argv[4] if len(sys.argv) > 4 else os.path.join(d, "labels.png")
if os.path.exists(lab):
    print("parts:", split_parts(out, os.path.join(d, "subject.png"), lab, cam, out))
