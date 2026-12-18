"""Area of horizontal FreeCAD faces in mm², using their trimmed native boundary curves."""
from math import fsum, isfinite

# Four-point Gauss-Legendre integrates a cubic spline's polynomial area
# integrand exactly within each knot span. Subdivision handles rational curves.
GAUSS = ((-0.8611363115940526, 0.3478548451374539),
         (-0.3399810435848563, 0.6521451548625461),
         (0.3399810435848563, 0.6521451548625461),
         (0.8611363115940526, 0.3478548451374539))


def _quadrature(fn, a, b):
    mid, half = (a + b) / 2, (b - a) / 2
    return half * fsum(w * fn(mid + half * x) for x, w in GAUSS)


def _refine(fn, a, b, coarse, epsilon, depth=0):
    mid = (a + b) / 2
    left = _quadrature(fn, a, mid)
    right = _quadrature(fn, mid, b)
    total = left + right
    difference = abs(total - coarse)
    if difference <= max(1e-8, epsilon * abs(total)):
        return total, difference
    if depth >= 16 or not isfinite(difference):
        raise ArithmeticError("Native curve area integration did not converge")
    a1, e1 = _refine(fn, a, mid, left, epsilon, depth + 1)
    a2, e2 = _refine(fn, mid, b, right, epsilon, depth + 1)
    return a1 + a2, e1 + e2


def _edge_area(edge, origin, epsilon):
    # The boundary integral of a straight segment is exactly half the
    # signed cross product of its endpoints relative to the same origin.
    if getattr(edge.Curve, "TypeId", None) in ("Part::GeomLine", "Part::GeomLineSegment"):
        start = edge.valueAt(edge.FirstParameter)
        end = edge.valueAt(edge.LastParameter)
        value = ((start.x-origin.x)*(end.y-origin.y) - (start.y-origin.y)*(end.x-origin.x)) / 2
        return (-value if edge.Orientation == "Reversed" else value), 0.0

    def integrand(t):
        point = edge.valueAt(t)
        deriv = edge.derivative1At(t)
        return ((point.x - origin.x) * deriv.y - (point.y - origin.y) * deriv.x) / 2

    a, b = edge.FirstParameter, edge.LastParameter
    knots = getattr(edge.Curve, "getKnots", lambda: ())()
    breaks = [a, *sorted({k for k in knots if a < k < b}), b]
    parts = [_refine(integrand, lo, hi, _quadrature(integrand, lo, hi), epsilon)
             for lo, hi in zip(breaks, breaks[1:])]
    value = fsum(v for v, _ in parts)
    return (-value if edge.Orientation == "Reversed" else value), fsum(e for _, e in parts)


def area(shape, epsilon=1e-9):
    """Return area and relative integration error estimate for the floor allocator."""
    faces, errors = [], []
    for face in shape.Faces:
        if face.BoundBox.ZLength > 0.001:
            raise ValueError("Floor-area measurement requires a horizontal face")
        outer = face.OuterWire
        origin = face.Vertexes[0].Point
        loops = []
        for wire in face.Wires:
            segments = [_edge_area(e, origin, epsilon) for e in wire.Edges]
            value = abs(fsum(v for v, _ in segments))
            loops.append(value if wire.isSame(outer) else -value)
            errors.extend(error for _, error in segments)
        net = fsum(loops)
        if not isfinite(net) or net <= 0:
            raise ValueError("Invalid floor boundary or hole area")
        faces.append(net)
    total = fsum(faces)
    relative_error = fsum(errors) / total if total > 0 else float("inf")
    if not isfinite(total) or not 0 <= relative_error < 1e-6:
        raise ArithmeticError(f"Invalid native floor area: {total}, relative error {relative_error}")
    return total, relative_error
