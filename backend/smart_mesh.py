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


def _open_edges(Q):
    """Number of edges used by only one face: each one is a crack or the rim of a hole."""
    e = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    _, cnt = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    return int((cnt == 1).sum())


def _remesh(PyNIM, g, count, log):
    """Instant Meshes, keeping the try with the fewest cracks (its extraction can leave holes on thin parts)."""
    m = _clean(g)
    base = _open_edges(np.c_[m.faces, m.faces[:, 2]])  # cracks already in the input
    best = None
    tries = [(count, True, 2), (int(count * 1.6), True, 2), (count, False, 3), (int(count * 2.4), False, 2)]
    for n, align, smooth in tries:
        try:
            V, Q = PyNIM.remesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32), max(100, n),
                                rosy=4, posy=4, creaseAngle=0.0, align_to_boundaries=align, smooth_iter=smooth)
            V, Q = np.asarray(V, np.float64), np.asarray(Q, np.int64)
        except Exception as e:
            log(f"[smart mesh] retrying ({e})")
            continue
        if not len(Q) or Q.min() < 0 or Q.max() >= len(V):
            continue
        holes = _open_edges(Q)
        log(f"[smart mesh] {len(Q)} quads, {holes} open edges (input {base})")
        if best is None or holes < best[2]:
            best = (V, Q, holes)
        if holes <= base + max(12, len(Q) // 400):  # clean enough: stop early, this is the fast path
            break
    if best is None:
        raise RuntimeError("quad remeshing failed")
    return best[0], best[1]


def _repair(V, Q, log, max_loop=80):
    """Close the holes the remesher left (quad fans around each hole), drop crumbs, orient faces outwards."""
    e = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    border = e[cnt[inv.ravel()] == 1]
    nxt = {}  # undirected: the remesher's quads are not always wound the same way; winding is fixed below
    for a, b in border:
        nxt.setdefault(int(a), []).append(int(b))
        nxt.setdefault(int(b), []).append(int(a))
    V = list(map(tuple, V))
    newq, filled, used = [], 0, set()
    for start in list(nxt):
        if start in used or len(nxt[start]) != 2:
            continue
        loop, prev, cur = [start], None, start
        while len(loop) <= max_loop:
            nb = [x for x in nxt[cur] if x != prev]
            if len(nxt[cur]) != 2 or not nb:
                loop = []
                break
            prev, cur = cur, nb[0]
            if cur == start:
                break
            loop.append(cur)
        if cur != start or len(loop) < 3 or len(loop) > max_loop:
            continue
        used.update(loop)
        P = np.array([V[i] for i in loop])
        c = len(V)
        V.append(tuple(P.mean(0)))
        k = len(loop)
        for j in range(0, k, 2):  # two rim edges per quad: (centre, a, b, c)
            a, b, d = loop[j], loop[(j + 1) % k], loop[(j + 2) % k]
            newq.append((c, a, b, d) if k - j >= 2 else (c, a, b, b))
        filled += 1
    V = np.asarray(V)
    if newq:
        Q = np.vstack([Q, np.asarray(newq, np.int64)])
    # crumbs: pieces under 1% of the faces are remesher debris, not parts of the model
    tri = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    m = trimesh.Trimesh(V, tri, process=False)
    comp = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(tri)), min_len=1)
    nq = len(Q)
    keep_q = np.zeros(nq, bool)
    for cpt in comp:
        if len(cpt) >= 0.01 * len(tri):
            keep_q[cpt % nq] = True
    dropped = int((~keep_q).sum())
    Q = Q[keep_q]
    # consistent winding, outward when closed
    order = np.empty((len(Q) * 2, 3), np.int64)
    order[0::2], order[1::2] = Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]
    m = trimesh.Trimesh(V, order.copy(), process=False)
    try:
        trimesh.repair.fix_normals(m)
        flipped = ~(m.faces[0::2] == order[0::2]).all(1)
        Q[flipped] = Q[flipped][:, [0, 3, 2, 1]]  # same diagonal, other way round
    except Exception as ex:
        log(f"[smart mesh] winding not fixed ({ex})")
    log(f"[smart mesh] filled {filled} holes, dropped {dropped} stray quads, {_open_edges(Q)} open edges left")
    return V, Q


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
        V, Q = _repair(V, Q, log)
        used = np.unique(Q)  # the fill centres are new vertices; drop any left unreferenced
        remap = np.full(len(V), -1, np.int64); remap[used] = np.arange(len(used))
        V, Q = V[used], remap[Q]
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
    out.export(glb_out, file_type="glb", include_normals=True)  # without normals viewers draw it black
    with open(obj_out, "w") as f:
        f.write("\n".join(obj) + "\n")
    log(f"[smart mesh] {n_quads} quads in {len(parts)} part(s)")
    return n_quads
