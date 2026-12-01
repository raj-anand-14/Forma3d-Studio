"""Paste the photo onto a Pixal3D model where the camera saw it (faces, hands, costume print).

Pixal3D is pixel-aligned: it knows the camera (field of view + distance) that maps every 3D point to a
pixel of the cropped photo. Its own texture is learned and slightly soft, so for every texel that faces
the camera and is not hidden behind something else, we take the real photo pixel instead, fading back to
the generated texture towards the sides and edges. Runs inside the Pixal3D environment (torch + nvdiffrast).
"""
import numpy as np
import torch
import trimesh
from PIL import Image

# Pixal3D's coordinate frames (see Pixal3D inference.py and ProjGrid)
GLB_ROT = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], np.float64)   # applied to the mesh before export
GRID_ROT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)   # mesh -> camera world frame


def preprocess_crop(image_path):
    """The same square crop Pixal3D makes of an RGBA photo (inference: preprocess_image)."""
    im = Image.open(image_path).convert("RGBA")
    s = min(1, 1024 / max(im.size))
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
    a = np.array(im)[:, :, 3]
    yx = np.argwhere(a > 0.8 * 255)
    x0, y0, x1, y1 = yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max(), yx[:, 0].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = int(max(x1 - x0, y1 - y0) * 1.1)
    return np.asarray(im.crop((cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2))).astype(np.float32) / 255


def _project(Vb, cam, S):
    T = np.array([[1, 0, 0, 0], [0, 0, -1, -cam["distance"]], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)
    w2c = np.linalg.inv(T)
    pc = np.c_[Vb, np.ones(len(Vb))] @ w2c.T
    z = pc[:, 2]
    f = (16.0 / np.tan(cam["camera_angle_x"] / 2)) * S / 32.0
    x = f * pc[:, 0] / (-z + 1e-8) + S / 2
    y = -f * pc[:, 1] / (-z + 1e-8) + S / 2
    return x, y, -z, pc[:, :3], w2c[:3, :3]


def bake(glb_path, image_path, cam, out_path, log=print, strength=1.0):
    import nvdiffrast.torch as dr
    dev = "cuda"
    scene = trimesh.load(glb_path)
    name = list(scene.geometry)[0]
    g = scene.geometry[name]
    xf = scene.graph[scene.graph.nodes_geometry[0]][0]
    V = trimesh.transform_points(g.vertices, xf)
    Fc = np.asarray(g.faces, np.int32)
    uv = np.asarray(g.visual.uv, np.float32)
    mat = g.visual.material
    tex = np.asarray(mat.baseColorTexture.convert("RGBA")).astype(np.float32) / 255
    H, W = tex.shape[:2]
    photo = preprocess_crop(image_path)
    S = photo.shape[0]
    N = trimesh.Trimesh(V, Fc, process=False).vertex_normals
    glctx = dr.RasterizeCudaContext()
    tri = torch.from_numpy(Fc).to(dev)
    alpha_t = torch.from_numpy(photo[:, :, 3]).to(dev)

    # pick the frame that lines the model up with the photo (silhouette overlap), in case a frame differs
    best = None
    for label, M in (("pixal", GRID_ROT @ GLB_ROT), ("no-glb-rot", GRID_ROT), ("flip-x", GRID_ROT @ GLB_ROT @ np.diag([-1, 1, 1]))):
        Vb, Nb = V @ M.T, N @ M.T
        x, y, d, pc, Rc = _project(Vb, cam, S)
        d0, d1 = d.min(), d.max()
        clip = np.c_[x / S * 2 - 1, y / S * 2 - 1, (d - d0) / (d1 - d0 + 1e-9) * 2 - 1, np.ones(len(x))]
        clip_t = torch.from_numpy(clip.astype(np.float32)).to(dev)[None]
        rast, _ = dr.rasterize(glctx, clip_t, tri, resolution=[S, S])
        cover = rast[0, :, :, 3] > 0
        iou = float((cover & (alpha_t > 0.5)).sum() / ((cover | (alpha_t > 0.5)).sum() + 1))
        if best is None or iou > best[0]:
            best = (iou, label, x, y, d, pc, Nb @ Rc.T, rast, clip)
    iou, label, x, y, d, pc, Nc, rast_img, clip = best
    log(f"[photo] model/photo overlap {iou:.2f} ({label})")
    if iou < 0.6:
        log("[photo] the model does not line up with the photo: keeping the generated texture")
        return False

    zbuf = rast_img[0, :, :, 2]  # depth (NDC) of the front-most surface per photo pixel
    hit = (rast_img[0, :, :, 3] > 0).float()
    # per-vertex attributes to interpolate in texture space
    view = -pc / (np.linalg.norm(pc, axis=1, keepdims=True) + 1e-9)
    facing = np.sum(Nc / (np.linalg.norm(Nc, axis=1, keepdims=True) + 1e-9) * view, axis=1)
    attrs = np.c_[x / S, y / S, clip[:, 2], facing].astype(np.float32)
    uv_clip = np.c_[uv[:, 0] * 2 - 1, (1 - uv[:, 1]) * 2 - 1, np.zeros(len(uv)), np.ones(len(uv))].astype(np.float32)
    rast_uv, _ = dr.rasterize(glctx, torch.from_numpy(uv_clip).to(dev)[None], tri, resolution=[H, W])
    att, _ = dr.interpolate(torch.from_numpy(attrs).to(dev)[None], rast_uv, tri)
    att = att[0]
    covered = rast_uv[0, :, :, 3] > 0
    px, py, pz, fac = att[..., 0], att[..., 1], att[..., 2], att[..., 3]
    # hidden-surface test against the photo-space depth buffer
    gx, gy = (px * 2 - 1), (py * 2 - 1)
    grid = torch.stack([gx, gy], -1)[None]
    front = torch.nn.functional.grid_sample(zbuf[None, None], grid, mode="nearest", align_corners=False)[0, 0]
    hit_s = torch.nn.functional.grid_sample(hit[None, None], grid, mode="nearest", align_corners=False)[0, 0]
    visible = (pz <= front + 0.01) & (hit_s > 0)
    photo_t = torch.from_numpy(photo).to(dev).permute(2, 0, 1)[None]
    sample = torch.nn.functional.grid_sample(photo_t, grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    # eroded alpha so the photo's background never bleeds in at the outline
    a_er = -torch.nn.functional.max_pool2d(-alpha_t[None, None], 7, 1, 3)
    a_s = torch.nn.functional.grid_sample(a_er, grid, mode="bilinear", align_corners=False)[0, 0]
    w = torch.clamp((fac - 0.25) / 0.35, 0, 1) * visible * covered * torch.clamp((a_s - 0.85) / 0.15, 0, 1) * strength
    tex_t = torch.from_numpy(tex).to(dev)
    out = tex_t.clone()
    out[..., :3] = tex_t[..., :3] * (1 - w[..., None]) + sample[..., :3] * w[..., None]
    share = float((w > 0.5).sum() / (covered.sum() + 1))
    log(f"[photo] photo used on {share * 100:.0f}% of the texture")
    mat.baseColorTexture = Image.fromarray((out.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), "RGBA")
    scene.export(out_path, file_type="glb")
    return True


def split_parts(glb_path, image_path, labels_path, cam, out_path, log=print):
    """Cut a Pixal3D model into one part per person (labels PNG: 0 = background, k = person k).

    Faces the camera sees take the person label under them in the photo; hidden faces (backs, sides)
    take the label of the nearest labelled face across the surface, so bodies split where they touch."""
    import collections
    import nvdiffrast.torch as dr
    dev = "cuda"
    scene = trimesh.load(glb_path)
    name = list(scene.geometry)[0]
    g = scene.geometry[name]
    xf = scene.graph[scene.graph.nodes_geometry[0]][0]
    g.apply_transform(xf)
    V, Fc = g.vertices, np.asarray(g.faces, np.int32)
    photo = preprocess_crop(image_path)
    S = photo.shape[0]
    # the labels get exactly the crop the photo got
    lab_full = Image.open(labels_path)
    rgba = Image.open(image_path).convert("RGBA")
    s = min(1, 1024 / max(rgba.size))
    a = np.asarray(rgba.resize((int(rgba.width * s), int(rgba.height * s))) if s < 1 else rgba)[:, :, 3]
    lab = np.asarray(lab_full.resize((a.shape[1], a.shape[0]), Image.NEAREST))
    yx = np.argwhere(a > 0.8 * 255)
    x0, y0, x1, y1 = yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max(), yx[:, 0].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = int(max(x1 - x0, y1 - y0) * 1.1)
    lab = np.asarray(Image.fromarray(lab).crop((cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)))
    n_people = int(lab.max())
    if n_people < 2:
        return False
    best = None
    for M in (GRID_ROT @ GLB_ROT, GRID_ROT, GRID_ROT @ GLB_ROT @ np.diag([-1, 1, 1])):
        x, y, d, pc, Rc = _project(V @ M.T, cam, S)
        d0, d1 = d.min(), d.max()
        clip = np.c_[x / S * 2 - 1, y / S * 2 - 1, (d - d0) / (d1 - d0 + 1e-9) * 2 - 1, np.ones(len(x))].astype(np.float32)
        glctx = dr.RasterizeCudaContext()
        rast, _ = dr.rasterize(glctx, torch.from_numpy(clip).to(dev)[None], torch.from_numpy(Fc).to(dev), resolution=[S, S])
        tid = rast[0, :, :, 3].long().cpu().numpy()  # triangle id + 1 seen at each pixel
        cover = tid > 0
        iou = (cover & (lab > 0)).sum() / ((cover | (lab > 0)).sum() + 1)
        if best is None or iou > best[0]:
            best = (iou, tid)
    iou, tid = best
    face_lab = np.zeros(len(Fc), np.int32)
    seen = tid > 0
    # majority label per visible face
    votes = collections.defaultdict(collections.Counter)
    for f, l in zip(tid[seen & (lab > 0)] - 1, lab[seen & (lab > 0)]):
        votes[f][l] += 1
    for f, c in votes.items():
        face_lab[f] = c.most_common(1)[0][0]
    log(f"[parts] {len(votes)} faces labelled from the photo (overlap {iou:.2f}); spreading to the rest")
    # spread labels over the surface (multi-source breadth-first search on face adjacency)
    adj = collections.defaultdict(list)
    for a_, b_ in g.face_adjacency:
        adj[a_].append(b_)
        adj[b_].append(a_)
    queue = collections.deque(np.nonzero(face_lab)[0].tolist())
    while queue:
        f = queue.popleft()
        for nb in adj[f]:
            if face_lab[nb] == 0:
                face_lab[nb] = face_lab[f]
                queue.append(nb)
    face_lab[face_lab == 0] = np.bincount(face_lab[face_lab > 0]).argmax() if (face_lab > 0).any() else 1
    out = trimesh.Scene()
    for k in range(1, n_people + 1):
        idx = np.nonzero(face_lab == k)[0]
        if len(idx) < 100:
            continue
        part = g.submesh([idx], append=True)
        out.add_geometry(part, node_name=f"person_{k}", geom_name=f"person_{k}")
    if len(out.geometry) < 2:
        return False
    out.export(out_path, file_type="glb")
    log(f"[parts] {len(out.geometry)} parts: " + ", ".join(f"{(face_lab == k).sum()} faces" for k in range(1, n_people + 1)))
    return True
