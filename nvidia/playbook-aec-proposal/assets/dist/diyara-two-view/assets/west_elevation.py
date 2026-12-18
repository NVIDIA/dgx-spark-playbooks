"""West orthographic linework for the ruled profile solids used in the native BIM.

Coordinates are millimetres. The observer is west (negative X). Paper axes are
world Y and world Z, matching the original UB-03 coordination drawings.
"""
import numpy as np

from sheet_layout import ACCENT, INK


def native_profiles(operation):
    """The millimetre profiles used for the native mass, terrace or facade band."""
    kind = operation["kind"]
    if kind == "ellipse_extrusion":
        angle = np.arange(96) * np.pi / 48
        outline = np.column_stack((operation["rx"]*np.cos(angle), operation["ry"]*np.sin(angle),
                                   np.full(96, operation.get("z", 0.))))
        rings = [outline, outline + (0., 0., operation["height"])]
    elif kind == "smooth_extrusion":
        outline = np.asarray(operation["ring"])
        rings = [outline, outline + (0., 0., operation["height"])]
    else:
        source = operation["rings"]
        step = 5 if kind == "smooth_loft" else 8
        indices = set(range(0, len(source), step)) | {len(source)-1}
        if kind == "smooth_loft":
            # Keep closely spaced shoulder and belt profiles either side of a
            # setback. The final ring carries the individual sloping roof vertices.
            for i in range(1, len(source)):
                if abs(min(p[2] for p in source[i])-min(p[2] for p in source[i-1])) <= .5:
                    indices.update((i-1, i))
        rings = [source[i] for i in sorted(indices)]
    return np.asarray(rings, dtype=float)*1000.


def _solid(rings):
    vertices = np.asarray(rings, dtype=float)
    count, width, _ = vertices.shape
    lower = np.arange((count - 1) * width).reshape(-1, width)
    upper = lower + width
    next_lower = np.roll(lower, -1, axis=1)
    sides = np.stack((lower, next_lower, next_lower + width, upper), axis=-1).reshape(-1, 4)
    vertices = vertices.reshape(-1, 3)
    quads = vertices[sides]
    side_normals = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    # Only profile edges are candidates. The split of a ruled face into two
    # triangles serves visibility; its diagonal never appears on the drawing.
    caps = [np.arange(width)[::-1], np.arange(width) + (count - 1) * width]
    triangles = [sides[:, [0, 1, 2]], sides[:, [0, 2, 3]]]
    normals = list(side_normals)
    edges = {}
    for i, face in enumerate([*sides, *caps]):
        if i >= len(sides):
            fan = np.stack((np.full(width-2, face[0]), face[1:-1], face[2:]), axis=1)
            triangles.append(fan)
            pts = vertices[fan]
            normals.append(np.cross(pts[:, 1]-pts[:, 0], pts[:, 2]-pts[:, 0]).sum(axis=0))
        for a, b in zip(face, np.roll(face, -1)):
            edges.setdefault(tuple(sorted((a, b))), []).append(i)
    normals = np.asarray(normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    indices = np.array(list(edges))
    pairs = np.array(list(edges.values()))
    left, right = normals[pairs[:, 0]], normals[pairs[:, 1]]
    outline = (left[:, 0] < -1e-8) != (right[:, 0] < -1e-8)
    crease = np.sum(left * right, axis=1) < np.cos(np.deg2rad(18.0))
    return vertices[np.vstack(triangles)], vertices[indices[outline | crease]]


class _Depth:
    def __init__(self, triangles):
        edges = triangles[:, 1:] - triangles[:, :1]
        det = edges[:, 0, 1]*edges[:, 1, 2] - edges[:, 0, 2]*edges[:, 1, 1]
        ok = np.abs(det) > 1e-6
        tri, edges, det = triangles[ok], edges[ok], det[ok]
        self.lo, self.hi = tri.min(axis=1), tri.max(axis=1)
        self.origin = tri[:, 0]
        self.transform = np.stack((edges[:, 1, 2], -edges[:, 1, 1],
                                   -edges[:, 0, 2], edges[:, 0, 1]), axis=1).reshape(-1, 2, 2) / det[:, None, None]
        self.x = edges[:, :, 0]

    def visible(self, edge):
        lo, hi = edge.min(axis=0), edge.max(axis=0)
        if np.linalg.norm(hi[1:] - lo[1:]) < .01:
            return []
        hits = ((self.lo[:, 0] < hi[0] - .05) & (self.lo[:, 1] <= hi[1]) &
                (self.hi[:, 1] >= lo[1]) & (self.lo[:, 2] <= hi[2]) & (self.hi[:, 2] >= lo[2]))
        if not hits.any():
            return [edge[:, 1:]]
        origin = self.origin[hits]
        uv = np.einsum("nij,nkj->nki", self.transform[hits], edge[None, :, 1:] - origin[:, None, 1:])
        depth = origin[:, 0, None] + np.einsum("nki,ni->nk", uv, self.x[hits])
        # Clip against the triangle's three sides and its depth plane. Equal
        # depth is visible so true coincident outlines survive numerical noise.
        bounds = np.concatenate((uv, 1-uv.sum(axis=2, keepdims=True),
                                 (edge[None, :, 0] - depth - .05)[:, :, None]), axis=2)
        start, change = bounds[:, 0], bounds[:, 1]-bounds[:, 0]
        valid = ~np.any((np.abs(change) < 1e-12) & (start < -1e-10), axis=1)
        cut = np.divide(-start, change, out=np.zeros_like(start), where=np.abs(change) >= 1e-12)
        lower = np.maximum(0, np.max(np.where(change > 1e-12, cut, -np.inf), axis=1))
        upper = np.minimum(1, np.min(np.where(change < -1e-12, cut, np.inf), axis=1))
        valid &= upper > lower
        front = 0.
        result = []
        p, q = edge[:, 1:]
        for a, b in sorted(zip(lower[valid], upper[valid])):
            if a > front + 1e-9:
                result.append([p + front*(q-p), p+a*(q-p)])
            front = max(front, b)
            if front >= 1.: break
        if front < 1.:
            result.append([p+front*(q-p), q])
        return result


def elevation_layers(masses, bands, floors=()):
    """Return visible exterior profiles, sharp edges and exposed slab edges."""
    bodies, candidates = [], []
    for profiles, style in ((masses, INK), (bands, ACCENT)):
        for rings in profiles:
            triangles, lines = _solid(rings)
            bodies.append(triangles)
            candidates.append((lines, style))
    depth = _Depth(np.vstack(bodies))
    visible = {key: {} for key in ("#63808a", INK, ACCENT)}
    for ring in floors:
        points = np.asarray(ring, dtype=float)
        if points[:, 2].min() >= 0:
            candidates.append((np.stack((points, np.roll(points, -1, axis=0)), axis=1), "#63808a"))
    for lines, style in candidates:
        for edge in lines:
            for a, b in depth.visible(edge):
                # A2 at 1:750: 0.5 mm of model space is below one micron on paper.
                if np.linalg.norm(np.asarray(a)-b) < .5:
                    continue
                pair = tuple(sorted((tuple(np.round(a, 3)), tuple(np.round(b, 3)))))
                visible[style][pair] = None
    if not visible[INK] or not visible[ACCENT]:
        raise ValueError("No visible West elevation outline or facade band edges")
    # A plan perimeter projects to intervals on a single floor line. Combine
    # abutting polygon facets and omit isolated marks smaller than one printed
    # line width at the issued 1:750 scale. The silhouette and bands stay intact.
    floors_by_height = {}
    for (y0, z), (y1, _) in visible["#63808a"]:
        floors_by_height.setdefault(z, []).append((y0, y1))
    floor_lines = []
    for z, intervals in floors_by_height.items():
        merged = []
        for y0, y1 in sorted(intervals):
            if merged and y0 <= merged[-1][1] + .1:
                merged[-1][1] = max(merged[-1][1], y1)
            else:
                merged.append([y0, y1])
        floor_lines.extend([[(y0, z), (y1, z)] for y0, y1 in merged if y1-y0 >= 170.])
    return [(floor_lines, "#63808a"), (list(visible[INK]), INK), (list(visible[ACCENT]), ACCENT)]
