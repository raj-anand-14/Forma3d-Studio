"""Turn a textured mesh into a much denser one (2-5 million faces) without re-texturing.

UV-unwrapping and painting a multi-million-face mesh takes far too long on a free GPU, so we paint a
300k-750k mesh as usual and then:
  1. subdivide every triangle into 4 (once, or twice for 5M); UVs are interpolated, so the texture stays exact
  2. snap every vertex onto the full-resolution surface straight out of marching cubes
     (point-to-plane onto the nearest dense vertex with a matching normal).
The result has the dense surface detail and the painted texture. Memory is kept low (float32, no
trimesh caches) so 5M faces fit next to the models on a 30 GB Kaggle machine.
"""
import gc

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _as_mesh(obj):
    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.dump() if isinstance(g, trimesh.Trimesh)]
        return geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(geoms)
    return obj


def _vertex_normals(v, f, n_vertices):
    """Area-weighted vertex normals, float32, without building a Trimesh."""
    out = np.zeros((n_vertices, 3), np.float32)
    for s in range(0, len(f), 2_000_000):
        ff = f[s:s + 2_000_000]
        a, b, c = v[ff[:, 0]], v[ff[:, 1]], v[ff[:, 2]]
        fn = np.cross(b - a, c - a).astype(np.float32)
        for k in range(3):
            np.add.at(out, ff[:, k], fn)
    return out


def _weld_ids(v, tol):
    """Same id for vertices at the same spot (copies made along UV seams)."""
    q = np.round(v / tol).astype(np.int64)
    q -= q.min(0)
    if q.max() < (1 << 21):  # exact: pack the three cells into one 63-bit key
        key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
        _, inv = np.unique(key, return_inverse=True)
    else:
        _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.ravel()


def _welded(n, inv):
    acc = np.zeros((inv.max() + 1, 3), np.float32)
    np.add.at(acc, inv, n)
    acc = acc[inv]
    acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12
    return acc


def snap(vertices, normals, dense_v, dense_n, max_dist, k=8, min_dot=0.3):
    """Move each vertex onto the dense surface along the dense normal; leave it where it is if no
    dense point close enough faces the same way (protects thin parts such as fingers)."""
    tree = cKDTree(dense_v)
    out = vertices.copy()
    step = 400_000
    for s in range(0, len(vertices), step):
        p, n = vertices[s:s + step], normals[s:s + step]
        dist, idx = tree.query(p, k=k, workers=-1)
        ok = (np.einsum("ijk,ik->ij", dense_n[idx], n) > min_dot) & (dist < max_dist)
        first = np.where(ok.any(1), ok.argmax(1), -1)
        rows = np.nonzero(first >= 0)[0]
        j = idx[rows, first[rows]]
        q, m = dense_v[j], dense_n[j]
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
    f = np.asarray(mesh.faces, dtype=np.int64)
    uv = getattr(mesh.visual, "uv", None)
    material = getattr(mesh.visual, "material", None)
    attrs = {"uv": np.asarray(uv, dtype=np.float64)} if uv is not None else None
    del mesh
    rounds = 0
    while len(f) * 4 <= target_faces * 1.15 and rounds < 2:
        if attrs:
            v, f, attrs = trimesh.remesh.subdivide(v, f, vertex_attributes=attrs)
        else:
            v, f = trimesh.remesh.subdivide(v, f)
        rounds += 1
        gc.collect()
    if rounds == 0:
        log(f"[densify] {len(f):,} faces already near target, skipped")
        return False
    v = v.astype(np.float32)
    f = f.astype(np.int32)
    e = v[f[:, 1]] - v[f[:, 0]]
    edge = float(np.median(np.linalg.norm(e[:: max(1, len(e) // 200_000)], axis=1)))
    del e
    inv = _weld_ids(v, edge * 1e-3)
    n = _welded(_vertex_normals(v, f, len(v)), inv)

    dense_v = np.asarray(dense.vertices, dtype=np.float32)
    dense_f = np.asarray(dense.faces, dtype=np.int64)
    dense_n = _vertex_normals(dense_v, dense_f, len(dense_v))
    dense_n /= np.linalg.norm(dense_n, axis=1, keepdims=True) + 1e-12
    del dense_f
    v2 = snap(v, n, dense_v, dense_n, max_dist=edge * 6)
    del dense_v, dense_n, n
    gc.collect()
    moved = np.linalg.norm(v2 - v, axis=1)
    log(f"[densify] {len(f):,} faces ({rounds}x subdivided), mean snap {moved.mean() / edge:.2f} edges")
    del v, moved
    vn = _welded(_vertex_normals(v2, f, len(v2)), inv)  # smooth shading, continuous across UV seams
    visual = (trimesh.visual.TextureVisuals(uv=attrs["uv"].astype(np.float32), material=material)
              if attrs else None)
    res = trimesh.Trimesh(v2, f, visual=visual, vertex_normals=vn, process=False, validate=False)
    res.export(out_path, include_normals=True)
    return True
