"""Smart Mesh: a clean, low-poly, all-quad version of a generated model (like an artist's retopology).

Uses Instant Meshes (field-aligned quad remeshing, Jakob et al. 2015) through the PyNanoInstantMeshes
binding. Colours are carried over from the textured model as vertex colours. Writes a GLB (quads split
into triangle pairs, in order, so the studio's quad view shows the real quads) and an OBJ with true quads.
"""
import numpy as np
import trimesh


def _colors(src, points):
    """Texture colour of the closest point on the textured source mesh, per point."""
    try:
        tex = src.visual.material.baseColorTexture
        uv = src.visual.uv
    except AttributeError:
        return None
    if tex is None or uv is None:
        return None
    from scipy.spatial import cKDTree
    _, vi = cKDTree(src.vertices).query(points, k=1)  # nearest source vertices (dense mesh: close enough)
    puv = uv[vi]  # the nearest one's UV (averaging UVs across seams would smear)
    img = np.asarray(tex.convert("RGB"))
    h, w = img.shape[:2]
    px = np.clip((puv[:, 0] % 1) * (w - 1), 0, w - 1).astype(int)
    py = np.clip((1 - puv[:, 1] % 1) * (h - 1), 0, h - 1).astype(int)
    return img[py, px]


def _clean(g, max_faces=150_000):
    """A light, welded copy for the remesher: Instant Meshes fails on ~1M-face meshes with UV seams."""
    m = trimesh.Trimesh(g.vertices, g.faces, process=True)  # welds the duplicate seam vertices
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    if len(m.faces) > max_faces:
        try:
            import fast_simplification
            v, f = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                                target_reduction=1 - max_faces / len(m.faces))
            m = trimesh.Trimesh(v, f, process=True)
        except Exception:
            m = m.simplify_quadric_decimation(face_count=max_faces)
    return m


def _remesh(PyNIM, g, count, log):
    m = _clean(g)
    tries = [(count, True, 2), (count, False, 2), (int(count * 0.7), False, 0)]
    for n, align, smooth in tries:
        try:
            V, Q = PyNIM.remesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32), max(100, n),
                                rosy=4, posy=4, creaseAngle=0.0, align_to_boundaries=align, smooth_iter=smooth)
            V, Q = np.asarray(V, np.float64), np.asarray(Q, np.int64)
            if len(Q) and Q.max() < len(V):
                return V, Q
        except Exception as e:
            log(f"[smart mesh] retrying ({e})")
    raise RuntimeError("quad remeshing failed")


def smart_mesh(glb_in, glb_out, obj_out, target_faces=6000, log=print):
    import pynanoinstantmeshes as PyNIM
    scene = trimesh.load(glb_in)
    if isinstance(scene, trimesh.Trimesh):
        scene = trimesh.Scene(scene)
    parts = []
    for node in scene.graph.nodes_geometry:
        xf, gname = scene.graph[node]
        g = scene.geometry[gname].copy()
        g.apply_transform(xf)
        parts.append((node, g))
    total = sum(len(g.faces) for _, g in parts)
    out = trimesh.Scene()
    obj = ["# Forma3D Smart Mesh (quads)"]
    base = 1
    n_quads = 0
    for node, g in parts:
        # Instant Meshes' count is in vertices and comes out at ~2.2 quads per target: aim for half
        share = max(200, int(0.45 * target_faces * len(g.faces) / total))
        V, Q = _remesh(PyNIM, g, share, log)
        order = np.empty((len(Q) * 2, 3), np.int64)
        order[0::2], order[1::2] = Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]  # keep each quad's two triangles together
        col = _colors(g, V)
        m = trimesh.Trimesh(V, order, process=False)
        if col is not None:
            m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.c_[col, np.full(len(col), 255)].astype(np.uint8))
        out.add_geometry(m, node_name=str(node), geom_name=str(node))
        obj.append(f"o {node}")
        for i, v in enumerate(V):
            c = f" {col[i][0] / 255:.4f} {col[i][1] / 255:.4f} {col[i][2] / 255:.4f}" if col is not None else ""
            obj.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}{c}")
        obj.extend(f"f {a + base} {b + base} {c_ + base} {d + base}" for a, b, c_, d in Q)
        base += len(V)
        n_quads += len(Q)
    out.export(glb_out, file_type="glb")
    with open(obj_out, "w") as f:
        f.write("\n".join(obj) + "\n")
    log(f"[smart mesh] {n_quads} quads in {len(parts)} part(s)")
    return n_quads
