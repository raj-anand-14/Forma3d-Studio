"""Complete each person in a group photo before 3D: who they are (CLIP) and their hidden body parts (SDXL inpaint).

Runs as its own process (on the painting GPU on Kaggle), so its models never share memory with the shape model:
    python amodal_worker.py job.json
job.json: {"image": rgba.png, "masks": masks.npy (N x H x W bool), "out": dir, "seed": int}
Writes out/person{i}_comp.png, person{i}_vis.png, person{i}_full.npy and out/people.json ([{"who", "conf", "ai"}]).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from group import _bbox, amodal_mask, classify_people, front_order, occluded, person_image  # noqa: E402


def main(job_file):
    job = json.loads(Path(job_file).read_text())
    out = Path(job["out"])
    image = Image.open(job["image"]).convert("RGBA")
    masks = np.load(job["masks"])
    n = len(masks)
    rgba = np.asarray(image)

    from group import enhance
    rgb_enh, _ = enhance(rgba[..., :3].copy(), rgba[..., 3] > 127, log=lambda *a: None)
    crops = []
    for m in masks:
        x0, y0, x1, y1 = _bbox(m)
        crops.append(Image.fromarray(np.dstack([rgb_enh, m * 255]).astype(np.uint8)).crop((x0, y0, x1 + 1, y1 + 1)))
    t = time.time()
    try:
        who = classify_people(crops)
    except Exception as e:
        print(f"[amodal] could not tell who is who ({e!r})", flush=True)
        who = [("person", 0.0)] * n
    print("[amodal] people: " + ", ".join(f"{w} ({c:.0%})" for w, c in who) + f" in {time.time() - t:.0f}s", flush=True)

    order = front_order(list(masks))  # 0 = furthest back: only people in front of someone can hide them
    front = [[masks[j] for j in range(n) if j != i and order[j] > order[i]] for i in range(n)]
    print(f"[amodal] back-to-front order {order}", flush=True)
    hidden = []
    for i, m in enumerate(masks):
        others = front[i]
        if not others:
            hidden.append(0.0)
            continue
        hidden.append(max((amodal_mask(m, others) & ~m).sum() / max(1, m.sum()), 0.2 * occluded(m, others)))
    inp = rembg = None
    if max(hidden) > 0.03:
        t = time.time()
        try:
            from group import Inpainter
            inp = Inpainter()
            from hy3dgen.rembg import BackgroundRemover
            rembg = BackgroundRemover()
            print(f"[amodal] completion model ready in {time.time() - t:.0f}s ({inp.res}px)", flush=True)
        except Exception as e:
            print(f"[amodal] no generative completion ({e!r}); using the geometric guess", flush=True)
            inp = rembg = None

    info = []
    for i, m in enumerate(masks):
        print(f"[amodal] person {i + 1}/{n}: {who[i][0]}, {hidden[i]:.0%} hidden", flush=True)
        if inp is not None:
            inp.who = who[i][0] if who[i][1] > 0.25 else "person"
        t = time.time()
        comp, vis, full = person_image(image, m, front[i],
                                       inpaint=inp if hidden[i] > 0.03 else None, rembg=rembg, seed=job.get("seed", 0) + i)
        comp.save(out / f"person{i + 1}_comp.png")
        vis.save(out / f"person{i + 1}_vis.png")
        np.save(out / f"person{i + 1}_full.npy", full)
        info.append({"who": who[i][0], "conf": who[i][1], "hidden": float(hidden[i]),
                     "ai": bool(inp is not None and hidden[i] > 0.03)})
        print(f"[amodal] person {i + 1} done in {time.time() - t:.0f}s", flush=True)
    (out / "people.json").write_text(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1])
