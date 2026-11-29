"""Turn a textured mesh into a much denser one (2-3 million faces) without re-texturing.

UV-unwrapping and painting a 3M-face mesh takes far too long on a free GPU, so we paint a
500k-750k mesh as usual and then:
  1. subdivide every triangle into 4 (UVs are interpolated, so the texture stays exact), and
  2. snap every vertex onto the full-resolution surface straight out of marching cubes
     (point-to-plane onto the nearest dense vertex with a matching normal).
The result has the dense surface detail and the painted texture.
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _as_mesh(obj):
    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.dump() if isinstance(g, trimesh.Trimesh)]
        return geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(geoms)
    return obj


def snap(vertices, normals, dense, max_dist, k=8, min_dot=0.3):
    """Move each vertex onto the dense surface along the dense normal; leave it where it is if no
    dense point close enough faces the same way (protects thin parts such as fingers)."""
    dv = np.asarray(dense.vertices, dtype=np.float64)
    dn = np.asarray(dense.vertex_normals, dtype=np.float64)
    tree = cKDTree(dv)
    out = vertices.copy()
    step = 500_000
    for s in range(0, len(vertices), step):
        p, n = vertices[s:s + step], normals[s:s + step]
        dist, idx = tree.query(p, k=k, workers=-1)
        ok = (np.einsum("ijk,ik->ij", dn[idx], n) > min_dot) & (dist < max_dist)
        first = np.where(ok.any(1), ok.argmax(1), -1)
        rows = np.nonzero(first >= 0)[0]
        j = idx[rows, first[rows]]
        q, m = dv[j], dn[j]
        d = np.einsum("ij,ij->i", q - p[rows], m)
        moved = p[rows] + m * d[:, None]
        # point-to-plane can overshoot on curved areas: never move further than the nearest point is
        lim = dist[rows, first[rows]] * 1.5 + 1e-9
        bad = np.linalg.norm(moved - p[rows], axis=1) > lim
        moved[bad] = q[bad]
        out[s + rows] = moved
    return out


def densify(textured_path, dense, out_path, target_faces, log=print):
    mesh = _as_mesh(trimesh.load(textured_path, process=False))
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces)
    uv = getattr(mesh.visual, "uv", None)
    attrs = {"uv": np.asarray(uv, dtype=np.float64)} if uv is not None else None
    rounds = 0
    while len(f) * 4 <= target_faces * 1.15 and rounds < 2:
        if attrs:
            v, f, attrs = trimesh.remesh.subdivide(v, f, vertex_attributes=attrs)
        else:
            v, f = trimesh.remesh.subdivide(v, f)
        rounds += 1
    if rounds == 0:
        log(f"[densify] {len(f):,} faces already near target, skipped")
        return False
    tmp = trimesh.Trimesh(v, f, process=False)
    edge = float(np.median(tmp.edges_unique_length))
    # vertices split along UV seams sit at the same spot, so they get the same normal and the same snap:
    # merge-by-position normals keep the seams closed
    key = np.round(v / (edge * 1e-3)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    acc = np.zeros((inv.max() + 1, 3))
    np.add.at(acc, inv, tmp.vertex_normals)
    n = acc[inv]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    v2 = snap(v, n, dense, max_dist=edge * 6)
    moved = np.linalg.norm(v2 - v, axis=1)
    log(f"[densify] {len(f):,} faces ({rounds}x subdivided), mean snap {moved.mean() / edge:.2f} edges")
    visual = trimesh.visual.TextureVisuals(uv=attrs["uv"], material=mesh.visual.material) if attrs else mesh.visual
    res = trimesh.Trimesh(v2, f, visual=visual, process=False)
    # smooth shading that stays continuous across UV seams
    acc = np.zeros((inv.max() + 1, 3))
    np.add.at(acc, inv, res.vertex_normals)
    vn = acc[inv]
    res.vertex_normals = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
    res.export(out_path, include_normals=True)
    return True
