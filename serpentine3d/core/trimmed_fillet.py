"""A fillet that is trimmed where it cannot fit, as Fusion 360 makes it.

A fillet is what a ball of its radius leaves when rolled along the edge,
touching both faces. Where a wall bends tighter than the ball, or two
fillets come closer than two radii, the surface the ball traces folds over
itself, and the kernel's fillet refuses. Fusion keeps the full radius
wherever the ball fits and cuts the fold away: the faces left meet in a
crease, or a ridge where two fillets meet.

This makes that fillet for the common case where it is needed most: edges
around a flat face (a top) over walls that rise square to it (an
extrusion), for at least the radius. Seen from above, every point of the
top is then lowered by an amount that depends only on how far it is from
the nearest picked edge: by the radius at the edge, by nothing a radius
away, on a quarter circle between. That height field is the trimmed fillet,
folds and ridges included, with no special cases: a point near two edges
is lowered for the nearer one. It is laid as one smooth surface over the
top, and everything above it is cut away.

The surface is approximated through a grid of the field, so it is close to
a true rolling-ball fillet rather than exact: `deviation` says how close.
"""

from __future__ import annotations

import numpy as np

from .geometry import GeometryError

_SQUARE = 1e-3          # how far from square to the top a wall may be
EDGE_SHIFT = 1.25e-3    # of the radius: 0.01 mm at 8 mm (see plan)


def _beside(shape, edge):
    """The faces an edge lies between."""
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from . import occ
    amap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, occ.EDGE, occ.FACE, amap)
    for i in range(1, amap.Extent() + 1):
        if amap.FindKey(i).IsSame(edge):
            return [occ.to_face(f) for f in amap.FindFromIndex(i)]
    return []


def _flat(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_SurfaceType
    return BRepAdaptor_Surface(face).GetType() == \
        GeomAbs_SurfaceType.GeomAbs_Plane


def _samples(shape, count):
    from .geometry import sample_curve
    return np.asarray(sample_curve(shape, max(2, int(count))), float)


def _length(edge):
    from . import occ
    return float(occ.linear_properties(edge).Mass())


def _loops(face, step):
    """Every boundary loop of a face, as sampled closed polylines."""
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_Orientation
    from . import occ
    loops = []
    exp = occ.TopExp_Explorer(face, occ.WIRE)
    while exp.More():
        wire = occ.to_wire(exp.Current())
        pts = []
        walk = BRepTools_WireExplorer(wire, face)
        while walk.More():
            edge = walk.Current()
            seg = _samples(edge, _length(edge) / step + 2)
            if edge.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
                seg = seg[::-1]
            pts.extend(seg[:-1])
            walk.Next()
        if len(pts) >= 3:
            loops.append(np.asarray(pts))
        exp.Next()
    return loops


def _inside(points, loops):
    """Even-odd test of 2D points against 2D loops."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    for loop in loops:
        a = loop
        b = np.roll(loop, -1, axis=0)
        for (x0, y0), (x1, y1) in zip(a, b):
            if y0 == y1:
                continue
            crosses = (y0 > y) != (y1 > y)
            xs = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            inside ^= crosses & (x < xs)
    return inside


def _distance(points, polylines, chunk=20000):
    """The distance from each 2D point to the nearest of the polylines."""
    segs = np.concatenate([np.stack([p[:-1], p[1:]], axis=1)
                           for p in polylines])
    a, d = segs[:, 0], segs[:, 1] - segs[:, 0]
    dd = np.maximum((d * d).sum(axis=1), 1e-30)
    out = np.empty(len(points))
    for s in range(0, len(points), chunk):
        q = points[s:s + chunk, None, :]
        t = np.clip(((q - a) * d).sum(axis=2) / dd, 0, 1)
        near = a + t[..., None] * d
        out[s:s + chunk] = np.sqrt(((q - near) ** 2).sum(axis=2)).min(axis=1)
    return out


def _frame(normal):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else \
        np.array([0.0, 1.0, 0.0])
    u = ref - (ref @ n) * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def drop(t, radius):
    """How far below the top a point `t` from the edge is lowered: the
    quarter circle of the rolling ball, from the radius at the edge to
    nothing a radius away."""
    t = np.clip(np.asarray(t, float), 0.0, radius)
    return radius - np.sqrt(np.maximum(radius ** 2 - (radius - t) ** 2, 0))


def top_of(shape, edges):
    """(top face, its outward normal) that every edge borders, with the
    walls beside them square to it; GeometryError otherwise."""
    from .geometry import face_normal
    common = None
    for edge in edges:
        flat = [f for f in _beside(shape, edge) if _flat(f)]
        if common is None:
            common = flat
        else:
            common = [f for f in common if any(f.IsSame(g) for g in flat)]
    if not common:
        raise GeometryError("the edges don't all border one flat face")
    best = None
    for top in common:
        n = np.asarray(face_normal(top), float)
        ok = True
        for edge in edges:
            walls = [f for f in _beside(shape, edge) if not f.IsSame(top)]
            for wall in walls:
                if not _square(wall, n):
                    ok = False
        if ok:
            best = (top, n)
            break
    if best is None:
        raise GeometryError("the faces beside those edges don't rise square "
                            "to the face they border")
    return best


def _square(wall, n):
    """Whether a face's normal lies square to `n` everywhere."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    s = BRepAdaptor_Surface(wall)
    u0, u1 = s.FirstUParameter(), s.LastUParameter()
    v0, v1 = s.FirstVParameter(), s.LastVParameter()
    for u in np.linspace(u0, u1, 9):
        for v in np.linspace(v0, v1, 5):
            props = BRepLProp_SLProps(s, float(u), float(v), 1, 1e-9)
            if not props.IsNormalDefined():
                continue
            d = props.Normal()
            if abs(d.X() * n[0] + d.Y() * n[1] + d.Z() * n[2]) > _SQUARE:
                return False
    return True


def plan(shape, edges, radius, step=None):
    """The height field the fillet is cut from: (grid u, grid v, heights
    above the top's plane, frame, top height). Heights are 0 on the top
    away from the edges and -radius at them."""
    if radius <= 0:
        raise GeometryError("the radius must be more than 0")
    top, n = top_of(shape, edges)
    u, v, n = _frame(n)
    from . import occ
    from .geometry import pnt_tuple
    centre = np.asarray(pnt_tuple(
        occ.surface_properties(top).CentreOfMass()), float)
    h = float(centre @ n)
    lo = np.full(2, np.inf)
    hi = np.full(2, -np.inf)
    loops2 = []
    size = None
    for loop in _loops(top, radius / 8):
        flat2 = np.column_stack((loop @ u, loop @ v))
        loops2.append(flat2)
        lo = np.minimum(lo, flat2.min(axis=0))
        hi = np.maximum(hi, flat2.max(axis=0))
    size = float((hi - lo).max())
    if step is None:
        step = max(radius / 16, size / 240)
    # the picked edges, run on past an end no other picked edge shares, so
    # the fillet ends square at a face beside it rather than rounding off
    ends = {}
    lines = []
    for edge in edges:
        pts = _samples(edge, _length(edge) / (step / 4) + 2)
        lines.append(np.column_stack((pts @ u, pts @ v)))
        for p in (pts[0], pts[-1]):
            key = tuple(np.round(p, 6))
            ends[key] = ends.get(key, 0) + 1
    reach = 2 * radius + 2 * step
    longer = []
    for edge, line in zip(edges, lines):
        pts = _samples(edge, 3)
        first, last = tuple(np.round(pts[0], 6)), tuple(np.round(pts[-1], 6))
        if ends.get(first, 0) == 1:
            d = line[0] - line[1]
            line = np.vstack([line[0] + reach * d / np.linalg.norm(d), line])
        if ends.get(last, 0) == 1:
            d = line[-1] - line[-2]
            line = np.vstack([line, line[-1] + reach * d / np.linalg.norm(d)])
        longer.append(line)
    margin = 2 * step
    gu = np.arange(lo[0] - margin, hi[0] + margin + step / 2, step)
    gv = np.arange(lo[1] - margin, hi[1] + margin + step / 2, step)
    uu, vv = np.meshgrid(gu, gv, indexing="ij")
    pts = np.column_stack((uu.ravel(), vv.ravel()))
    t = _distance(pts, longer)
    inside = _inside(pts, loops2)
    # A fillet meets the wall tangent to it, and a cutter that only touches
    # a face is what booleans handle worst. Measured from EDGE_SHIFT
    # outside the wall instead, the arc crosses the wall at a slight angle
    # a little above where the ball would touch it; the surface moves
    # outward by no more than that. Outside the top it carries on down the
    # line it crossed the wall on: there is nothing there to cut.
    eps = EDGE_SHIFT * radius
    signed = np.where(inside, t, -t) + eps
    heights = -drop(signed, radius)
    steep = (radius - eps) / np.sqrt(radius ** 2 - (radius - eps) ** 2)
    out = signed < eps
    heights[out] = (-drop(eps, radius)
                    + steep * (signed[out] - eps)).clip(min=-3 * radius)
    return gu, gv, heights.reshape(uu.shape), (u, v, n), h, top


def _surface(gu, gv, heights, frame, h, lift):
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.gp import gp_Pnt
    u, v, n = frame
    arr = TColgp_Array2OfPnt(1, len(gu), 1, len(gv))
    # lifted just above the top where nothing is cut, fading to nothing
    # down the arc, so the cutter crosses the top cleanly, a hair inside
    # where the fillet meets it, and the arc itself is not moved
    rise = lift * (1.0 + np.clip(heights, -lift * 50, 0) / (lift * 50))
    for i, a in enumerate(gu):
        for j, b in enumerate(gv):
            p = a * u + b * v + (h + rise[i, j] + heights[i, j]) * n
            arr.SetValue(i + 1, j + 1, gp_Pnt(*map(float, p)))
    # Through every point, straight between them: a smooth fit through a
    # grid with a near-vertical drop at the wall rings, overshooting by far
    # more than the fillet is deep. Straight across a cell, the surface
    # stays within a cell's sagitta of the arc: step² / 8r, 0.004 mm for a
    # 0.5 mm grid on an 8 mm fillet.
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    def knots(count):
        k = TColStd_Array1OfReal(1, count)
        m = TColStd_Array1OfInteger(1, count)
        for i in range(count):
            k.SetValue(i + 1, float(i))
            m.SetValue(i + 1, 2 if i in (0, count - 1) else 1)
        return k, m

    ku, mu = knots(len(gu))
    kv, mv = knots(len(gv))
    return Geom_BSplineSurface(arr, ku, kv, mu, mv, 1, 1)


def _outward(solid):
    """A solid with its faces turned outward: a prism swept from a face can
    come out inside out, and then holds everything but itself."""
    from OCP.BRepLib import BRepLib
    from OCP.TopoDS import TopoDS
    from . import occ
    exp = occ.TopExp_Explorer(solid, occ.SOLID)
    if not exp.More():
        return solid
    s = TopoDS.Solid_s(exp.Current())
    BRepLib.OrientClosedSolid_s(s)
    return s


def trimmed_fillet(shape, edges, radius, step=None):
    """`shape` with `edges` filleted at `radius`, trimmed wherever the
    rolling ball cannot fit. See the module's docstring for where it
    applies; GeometryError elsewhere."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    from .geometry import bbox, boolean_difference, is_valid, volume
    edges = list(edges)
    if not edges:
        raise GeometryError("pick the edges to fillet")
    gu, gv, heights, frame, h, top = plan(shape, edges, radius, step)
    u, v, n = frame
    # just above the top where nothing is cut, so the cutter crosses the
    # top a hair inside the fillet's edge instead of lying on it
    lift = 2e-3 * radius
    surface = _surface(gu, gv, heights, frame, h, lift)
    face = BRepBuilderAPI_MakeFace(surface, 1e-6).Face()
    tall = 4 * radius + float(np.ptp(np.asarray(bbox(shape)), axis=0).max())
    cutter = _outward(BRepPrimAPI_MakePrism(
        face, gp_Vec(*map(float, n * tall))).Shape())
    first = cutter
    out = boolean_difference(shape, cutter)
    if not is_valid(out) or volume(out) >= volume(shape) - 1e-9:
        def say(s):
            try:
                return f"valid {is_valid(s)}, volume {volume(s):.3f}"
            except Exception as exc:                        # noqa: BLE001
                return f"unreadable ({exc})"
        from .geometry import bbox as _bb
        raise GeometryError(
            "the trimmed fillet did not come out clean "
            f"[top normal {np.round(n, 3).tolist()}, h {h:.3f}, heights "
            f"{heights.min():.3f}..{heights.max():.3f}, cutter box "
            f"{np.round(np.asarray(_bb(first)), 2).tolist()}] "
            f"[surface {len(gu)}x{len(gv)}; cutter: {say(first)}; shape: "
            f"{say(shape)}; result: {say(out)}]")
    return out

