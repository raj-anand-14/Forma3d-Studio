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


def _signed_perms():
    import itertools
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for r, (c, sg) in enumerate(zip(perm, signs)):
                M[r, c] = sg
            yield M


def align(V, N, Fc, cam, S, target, glctx, log=print):
    """Find how the exported model sits in Pixal3D's camera frame: try all 48 axis orientations, keep the
    one whose silhouette best matches the photo's, then fix any leftover shift/scale in image space.
    Returns dict(x, y, d, pc, Nc, rast, clip, iou) or None."""
    import nvdiffrast.torch as dr
    dev = "cuda"
    tri = torch.from_numpy(Fc).to(dev)
    tgt = torch.from_numpy(target).to(dev)

    def raster(x, y, d):
        d0, d1 = d.min(), d.max()
        clip = np.c_[x / S * 2 - 1, y / S * 2 - 1, (d - d0) / (d1 - d0 + 1e-9) * 2 - 1, np.ones(len(x))].astype(np.float32)
        rast, _ = dr.rasterize(glctx, torch.from_numpy(clip).to(dev)[None], tri, resolution=[S, S])
        cover = rast[0, :, :, 3] > 0
        iou = float((cover & tgt).sum() / ((cover | tgt).sum() + 1))
        return rast, clip, cover, iou
    best = None
    # quick pass on a coarse silhouette check with vertices only (cheap), then rasterize the top few
    cands = []
    ty, tx = np.nonzero(target)
    for M in _signed_perms():
        x, y, d, pc, Rc = _project(V @ M.T, cam, S)
        if not (np.isfinite(x).all() and (d > 0).all()):
            continue
        ix, iy = np.clip(x.astype(int), 0, S - 1), np.clip(y.astype(int), 0, S - 1)
        inside = target[iy[::50], ix[::50]].mean()
        cands.append((inside, M))
    cands.sort(key=lambda c: -c[0])
    for _, M in cands[:8]:
        x, y, d, pc, Rc = _project(V @ M.T, cam, S)
        rast, clip, cover, iou = raster(x, y, d)
        # leftover shift / scale: match the silhouettes' bounding boxes
        cy, cx = torch.nonzero(cover, as_tuple=True)
        if len(cx):
            cx, cy = cx.float().cpu().numpy(), cy.float().cpu().numpy()
            sx = (tx.max() - tx.min()) / max(1, cx.max() - cx.min())
            sy = (ty.max() - ty.min()) / max(1, cy.max() - cy.min())
            k = (sx + sy) / 2
            x2 = (x - cx.min()) * k + tx.min()
            y2 = (y - cy.min()) * k + ty.min()
            r2, c2, cov2, iou2 = raster(x2, y2, d)
            if iou2 > iou:
                x, y, rast, clip, iou = x2, y2, r2, c2, iou2
        if best is None or iou > best["iou"]:
            best = dict(x=x, y=y, d=d, pc=pc, Nc=(N @ M.T) @ Rc.T, rast=rast, clip=clip, iou=iou, M=M)
    if best:
        log(f"[align] model/photo overlap {best['iou']:.2f} (axes {best['M'].astype(int).tolist()})")
    return best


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

    a = align(V, N, Fc, cam, S, photo[:, :, 3] > 0.5, glctx, log)
    if a is None or a["iou"] < 0.75:
        log("[photo] the model does not line up with the photo: keeping the generated texture")
        return False
    x, y, d, pc, Nc, rast_img, clip = a["x"], a["y"], a["d"], a["pc"], a["Nc"], a["rast"], a["clip"]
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
    scene.export(out_path, file_type="glb", include_normals=True)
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
    glctx = dr.RasterizeCudaContext()
    a = align(V, np.asarray(g.vertex_normals), Fc, cam, S, lab > 0, glctx, log)
    if a is None or a["iou"] < 0.75:
        log("[parts] the model does not line up with the photo: one part")
        return False
    iou = a["iou"]
    tid = a["rast"][0, :, :, 3].long().cpu().numpy()
    face_lab = np.zeros(len(Fc), np.int32)
    seen = tid > 0
    # majority label per visible face
    votes = collections.defaultdict(collections.Counter)
    for f, l in zip(tid[seen & (lab > 0)] - 1, lab[seen & (lab > 0)]):
        votes[f][l] += 1
    for f, c in votes.items():
        face_lab[f] = c.most_common(1)[0][0]
    log(f"[parts] {len(votes)} faces labelled from the photo (overlap {iou:.2f}); spreading to the rest")
    # hidden faces (backs, sides) take the label of the nearest labelled face in 3D: across the body's
    # own thickness rather than along the surface, which would leak through the spots where bodies touch
    from scipy.spatial import cKDTree
    cen = np.asarray(g.triangles_center)
    known = np.nonzero(face_lab)[0]
    if len(known):
        _, nn = cKDTree(cen[known]).query(cen[face_lab == 0], k=8)
        votes_n = face_lab[known][nn]
        face_lab[face_lab == 0] = np.array([np.bincount(v).argmax() for v in votes_n])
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
    out.export(out_path, file_type="glb", include_normals=True)
    log(f"[parts] {len(out.geometry)} parts: " + ", ".join(f"{(face_lab == k).sum()} faces" for k in range(1, n_people + 1)))
    return True
