"""A fillet that is trimmed where it cannot fit, as Fusion 360 makes it.

A fillet is what a ball of its radius leaves when rolled along the edge,
touching both faces. Where a wall bends tighter than the ball, or two
fillets come closer than two radii, the surface the ball traces folds over
itself and the kernel's fillet refuses. Fusion keeps the full radius
wherever the ball fits and cuts the fold away.

For edges around a flat face (a top) over walls that rise square to it (an
extrusion), the fold never has to be built:

1. The ball's centre travels a radius below the top, a radius in from the
   walls: on the outline of the top shrunk by the radius. Shrinking a flat
   outline is something the kernel does well in 2D, and it trims the loops
   a tight bend makes, and parts squeezed between two walls, by itself.
   Edges that are not being filleted are first pushed out, so the ball
   never comes near them and they stay square.
2. What the ball keeps is the shrunk top, a radius deep, and a half disc
   swept along its outline: a sweep along a path that is already trimmed,
   so it never folds.
3. Everything in the top's layer that the ball does not keep is cut away.

The swept disc is a hair larger than the ball (EDGE_SHIFT), so it crosses
the wall and the top at a slight angle rather than touching them, which is
what booleans handle worst: the fillet stays within that of a true one.
"""

from __future__ import annotations

import numpy as np

from .geometry import GeometryError

_SQUARE = 1e-3          # how far from square to the top a wall may be
SEW = 1e-4             # of the radius: how close edges must be to be sewn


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
    from .geometry import surface_area
    # where two faces would do (a box's edge), the larger is the top
    common.sort(key=surface_area, reverse=True)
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


def _outward(solid):
    """A solid with its faces turned outward: a prism swept from a face can
    come out inside out, and then holds everything but itself."""
    from OCP.BRepLib import BRepLib
    from OCP.TopoDS import TopoDS
    from . import occ
    from .geometry import volume
    exp = occ.TopExp_Explorer(solid, occ.SOLID)
    if not exp.More():
        return solid
    s = TopoDS.Solid_s(exp.Current())
    BRepLib.OrientClosedSolid_s(s)
    if volume(s) < 0:
        s = TopoDS.Solid_s(s.Reversed())
    return s


# --- the three steps --------------------------------------------------------

def _faces(shape):
    from . import occ
    out = []
    exp = occ.TopExp_Explorer(shape, occ.FACE)
    while exp.More():
        out.append(occ.to_face(exp.Current()))
        exp.Next()
    return out


def _wires(shape):
    from . import occ
    out = []
    exp = occ.TopExp_Explorer(shape, occ.WIRE)
    while exp.More():
        out.append(occ.to_wire(exp.Current()))
        exp.Next()
    return out


def _inside(face, point) -> bool:
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_State
    from OCP.gp import gp_Pnt
    from . import occ
    c = BRepClass_FaceClassifier(occ.to_face(face),
                                 gp_Pnt(*map(float, point)), 1e-7)
    return c.State() == TopAbs_State.TopAbs_IN


def _start(wire):
    """(point, unit tangent) where a wire starts."""
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve
    from OCP.gp import gp_Pnt, gp_Vec
    c = BRepAdaptor_CompCurve(wire)
    p, d = gp_Pnt(), gp_Vec()
    c.D1(c.FirstParameter(), p, d)
    t = np.array([d.X(), d.Y(), d.Z()])
    return np.array([p.X(), p.Y(), p.Z()]), t / np.linalg.norm(t)


def _fuse(shapes):
    from .geometry import boolean_union
    out = shapes[0]
    for s in shapes[1:]:
        out = boolean_union(out, s)
    return out


def _unified(shape):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    u.Build()
    return u.Shape()


def pushed_out(top, picked, normal, reach):
    """The top, with every edge that is not being filleted pushed out by
    `reach`: a face the ball rolls over at those edges instead of turning."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    from .geometry import edges_of, sample_curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pnt
    n = np.asarray(normal, float)
    pieces = [top]
    pushed = []                     # (end points, outward direction)
    for edge in edges_of(top):
        if any(edge.IsSame(p) for p in picked):
            continue
        a, mid, b = (np.asarray(p, float) for p in sample_curve(edge, 3))
        m = np.cross(b - a, n)
        if np.linalg.norm(m) < 1e-12:
            continue
        m /= np.linalg.norm(m)
        if _inside(top, mid + 1e-4 * reach * m):
            m = -m
        pieces.append(BRepPrimAPI_MakePrism(
            edge, gp_Vec(*map(float, m * reach))).Shape())
        pushed.append(((a, b), m))
    # where two pushed edges meet, the square between them, or the corner
    # is left as a notch that the shrink then rounds into a hole
    tol = 1e-6 * max(1.0, reach)
    for i, (ends1, m1) in enumerate(pushed):
        for ends2, m2 in pushed[i + 1:]:
            for v in ends1:
                if not any(np.linalg.norm(v - w) < tol for w in ends2):
                    continue
                if np.linalg.norm(np.cross(m1, m2)) < 1e-6:
                    continue
                quad = BRepBuilderAPI_MakePolygon()
                for q in (v, v + reach * m1, v + reach * (m1 + m2),
                          v + reach * m2):
                    quad.Add(gp_Pnt(*map(float, q)))
                quad.Close()
                pieces.append(BRepBuilderAPI_MakeFace(quad.Wire(),
                                                      True).Face())
    return _one_face(_fuse(pieces))


def _one_face(shape):
    """Flat faces lying side by side, as faces bounded by their outlines:
    shrinking each piece apart is not shrinking the whole."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from .geometry import boolean_difference, surface_area
    sew = BRepBuilderAPI_Sewing(1e-6)
    sew.Add(shape)
    sew.Perform()
    from OCP.BRepLib import BRepLib
    bounds = ShapeAnalysis_FreeBounds(sew.SewedShape(), 1e-6, False, False)
    closed = bounds.GetClosedWires()
    BRepLib.BuildCurves3d_s(closed)
    loops = [BRepBuilderAPI_MakeFace(w, True) for w in _wires(closed)]
    loops = [f.Face() for f in loops if f.IsDone()]
    if not loops:
        raise GeometryError("the top's outline could not be read")
    loops.sort(key=surface_area, reverse=True)
    outer = []
    for f in loops:
        probe = _start(_wires(f)[0])[0]
        holder = next((o for o in outer if _inside(o, probe)), None)
        if holder is None:
            outer.append(f)
        else:
            outer[outer.index(holder)] = _faces(
                boolean_difference(holder, f))[0]
    return outer


def shrunk(faces, radius):
    """Where the ball's centre can go: the faces shrunk by the radius, as
    faces (empty if nowhere is wide enough)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
    from OCP.GeomAbs import GeomAbs_JoinType
    from .geometry import surface_area
    out = []
    for face in faces:
        face = _polygonal(face, radius / 16)
        mk = BRepOffsetAPI_MakeOffset(face, GeomAbs_JoinType.GeomAbs_Arc)
        mk.Perform(-radius)
        if not mk.IsDone():
            raise GeometryError("the top could not be shrunk by the radius")
        from OCP.BRepLib import BRepLib
        shrunk_shape = mk.Shape()
        BRepLib.BuildCurves3d_s(shrunk_shape)
        loops = [BRepBuilderAPI_MakeFace(w, True) for w in
                 _wires(shrunk_shape)]
        loops = [f.Face() for f in loops if f.IsDone()]
        # a loop inside another is a hole in it
        loops.sort(key=surface_area, reverse=True)
        from .geometry import boolean_difference
        outer = []
        for f in loops:
            probe = _start(_wires(f)[0])[0]
            holder = next((o for o in outer if _inside(o, probe)), None)
            if holder is None:
                outer.append(f)
            else:
                outer[outer.index(holder)] = _faces(
                    boolean_difference(holder, f))[0]
        out.extend(outer)
    # the offset can hand the same loop back twice
    unique = []
    for f in out:
        key = (round(surface_area(f), 6),
               tuple(np.round(_start(_wires(f)[0])[0], 5)))
        if key not in [k for k, _f in unique]:
            unique.append((key, f))
    return [f for _k, f in unique]


def _polygonal(face, step):
    """A flat face with its outline replaced by straight chords `step`
    long. The kernel's 2D offset leaves cusps on a spline that bends
    tighter than the offset; on lines and arcs it trims them."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace,
                                    BRepBuilderAPI_MakePolygon)
    from OCP.gp import gp_Pnt
    from .geometry import boolean_difference, surface_area
    loops = []
    for pts in _sample_loop(face, step):
        poly = BRepBuilderAPI_MakePolygon()
        for q in pts:
            poly.Add(gp_Pnt(*map(float, q)))
        poly.Close()
        mk = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if mk.IsDone():
            loops.append(mk.Face())
    if not loops:
        return face
    loops.sort(key=surface_area, reverse=True)
    out = loops[0]
    for hole in loops[1:]:
        out = _faces(boolean_difference(out, hole))[0]
    return out


def _prism(faces, normal, below, height):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    from .geometry import translate
    n = np.asarray(normal, float)
    out = []
    for f in faces:
        base = translate(f, tuple(map(float, -below * n)))
        out.append(_outward(BRepPrimAPI_MakePrism(
            base, gp_Vec(*map(float, height * n))).Shape()))
    return _fuse(out)




# --- rails and profiles (the user's Rhino method) ---------------------------

def _plane_face(point, normal):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
    return BRepBuilderAPI_MakeFace(
        gp_Pln(gp_Pnt(*map(float, point)), gp_Dir(*map(float, normal)))
    ).Face()


def below(shape, normal, level):
    """The part of `shape` below the plane `level` along `normal`: a flat
    cut straight across the walls, which booleans handle well."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
    from OCP.gp import gp_Pnt
    from .geometry import boolean_intersection
    n = np.asarray(normal, float)
    origin = level * n
    half = BRepPrimAPI_MakeHalfSpace(
        _plane_face(origin, n), gp_Pnt(*map(float, origin - n))).Solid()
    return boolean_intersection(shape, half)


def _sample_loop(face, step):
    """Points along each loop of a flat face, `step` apart, in order."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_UniformAbscissa
    from OCP.TopAbs import TopAbs_Orientation
    loops = []
    for wire in _wires(face):
        pts = []
        walk = BRepTools_WireExplorer(wire, face)
        while walk.More():
            edge = walk.Current()
            c = BRepAdaptor_Curve(edge, face)
            ua = GCPnts_UniformAbscissa(c, float(step))
            if ua.IsDone() and ua.NbPoints() >= 2:
                us = [ua.Parameter(i) for i in range(1, ua.NbPoints() + 1)]
            else:
                us = [c.FirstParameter(), c.LastParameter()]
            seg = [c.Value(float(u)) for u in us]
            seg = np.array([[q.X(), q.Y(), q.Z()] for q in seg])
            if edge.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
                seg = seg[::-1]
            pts.extend(seg[:-1])
            walk.Next()
        if len(pts) >= 3:
            loops.append(np.asarray(pts))
    return loops


def _nearest(points, polylines):
    """For each point, (nearest point on the polylines, its distance)."""
    segs = np.concatenate([np.stack([p[:-1], p[1:]], axis=1)
                           for p in polylines])
    a, d = segs[:, 0], segs[:, 1] - segs[:, 0]
    dd = np.maximum((d * d).sum(axis=1), 1e-30)
    near = np.empty_like(points)
    dist = np.empty(len(points))
    for s in range(0, len(points), 2000):
        q = points[s:s + 2000, None, :]
        t = np.clip(((q - a) * d).sum(axis=2) / dd, 0, 1)
        on = a + t[..., None] * d
        gap = np.sqrt(((q - on) ** 2).sum(axis=2))
        k = gap.argmin(axis=1)
        near[s:s + 2000] = on[np.arange(len(k)), k]
        dist[s:s + 2000] = gap[np.arange(len(k)), k]
    return near, dist


def runs(path, edges, radius, step, notes=None):
    """The stretches of the top rail where the ball touches a picked wall,
    each as (top points, wall points) at the top's height: a stretch ends
    where the rail turns a corner (the ball jumps to another part of the
    wall) or leaves the picked walls."""
    from .geometry import sample_curve
    walls = []
    for e in edges:
        from . import occ
        length = float(occ.linear_properties(e).Mass())
        walls.append(np.asarray(sample_curve(e, max(8, int(length / step
                                                            * 4))), float))
    ends = _free_ends(walls, step)
    out = []
    for face in path:
        for loop in _sample_loop(face, step):
            near, dist = _nearest(loop, walls)
            for end, tangent in ends:
                along = (loop - end) @ tangent
                foot = end + along[:, None] * tangent
                gap = np.linalg.norm(loop - foot, axis=1)
                use = (along > 0) & (along < 2 * radius) & (gap < dist)
                near[use], dist[use] = foot[use], gap[use]
            on = np.abs(dist - radius) < 0.05 * radius
            if notes is not None:
                notes.append(f"loop of {len(loop)} points, {int(on.sum())} "
                             f"on a wall, distances {dist.min():.3f}.."
                             f"{dist.max():.3f}, off at " + " ".join(
                                 f"({q[0]:.1f},{q[1]:.1f}:{d:.2f})"
                                 for q, d, o in zip(loop, dist, on)
                                 if not o)[:900])
            # start the walk where the loop is off the walls, if anywhere,
            # so no stretch is split by where the loop happens to begin
            if not on.all():
                k = int(np.argmin(on))
                loop, near, on = (np.roll(loop, -k, 0), np.roll(near, -k, 0),
                                  np.roll(on, -k))
            stretch = []
            for i in range(len(loop) + (1 if on.all() else 0)):
                j = i % len(loop)
                jump = (stretch and np.linalg.norm(near[j] - stretch[-1][1])
                        > 3 * np.linalg.norm(loop[j] - stretch[-1][0]) + step)
                if not on[j] or jump:
                    if len(stretch) >= 3:
                        out.append(stretch)
                    stretch = []
                    if not on[j]:
                        continue
                stretch.append((loop[j], near[j]))
            if len(stretch) >= 3:
                out.append(stretch)
    return [(np.array([s[0] for s in st]), np.array([s[1] for s in st]))
            for st in out]


def _extended(walls, radius, step):
    """The picked edges as point lines, each free end carried straight on
    for twice the radius: the fillet runs on past an end until the face
    left square cuts it."""
    out = [w.copy() for w in walls]
    for end, tangent in _free_ends(walls, step):
        for i, w in enumerate(out):
            if np.linalg.norm(w[0] - end) < 1e-9:
                out[i] = np.vstack([[end + 2 * radius * tangent], w])
            elif np.linalg.norm(w[-1] - end) < 1e-9:
                out[i] = np.vstack([w, [end + 2 * radius * tangent]])
    return out


def _lens(edge, walls, normal, radius):
    """A flat face left square, in the fillet's layer: from the fillet's
    floor up to where the ball's surface meets it."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge,
                                    BRepBuilderAPI_MakeFace,
                                    BRepBuilderAPI_MakeWire)
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.gp import gp_Pnt
    from .geometry import sample_curve
    n = np.asarray(normal, float)
    pts = np.asarray(sample_curve(edge, 200), float)
    _near, d = _nearest(pts, walls)
    prof = pts - drop(d, radius)[:, None] * n
    floor = pts[[0, -1]] - radius * n
    arr = TColgp_Array1OfPnt(1, len(prof))
    for i, q in enumerate(prof):
        arr.SetValue(i + 1, gp_Pnt(*map(float, q)))
    fit = GeomAPI_PointsToBSpline(arr, 1, 1, GeomAbs_Shape.GeomAbs_C0, 1e-7)
    if not fit.IsDone():
        return None
    wire = BRepBuilderAPI_MakeWire()
    wire.Add(BRepBuilderAPI_MakeEdge(fit.Curve()).Edge())
    corners = [prof[-1], floor[1], floor[0], prof[0]]
    for a, b in zip(corners, corners[1:]):
        if np.linalg.norm(a - b) > 1e-7:
            wire.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(*map(float, a)),
                                             gp_Pnt(*map(float, b))).Edge())
    if not wire.IsDone():
        return None
    mk = BRepBuilderAPI_MakeFace(wire.Wire(), True)
    return mk.Face() if mk.IsDone() else None


def _free_ends(walls, step):
    """(end point, outward unit tangent) of each end of the picked edges
    that no other picked edge continues."""
    tol = 1e-3 * step
    out = []
    for i, w in enumerate(walls):
        for end, inner in ((w[0], w[1]), (w[-1], w[-2])):
            shared = any(np.linalg.norm(end - o[0]) < tol
                         or np.linalg.norm(end - o[-1]) < tol
                         for j, o in enumerate(walls) if j != i)
            if shared:
                continue
            t = end - inner
            if np.linalg.norm(t) > 1e-12:
                out.append((end, t / np.linalg.norm(t)))
    return out


def strip(tops, walls, normal, radius):
    """The fillet along one stretch: a quarter circle from the top rail
    down to the wall, a radius below, at every point, lofted into one
    face."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge,
                                    BRepBuilderAPI_MakeWire)
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Pnt
    n = np.asarray(normal, float)
    loft = BRepOffsetAPI_ThruSections(False, False, 1e-6)
    loft.CheckCompatibility(False)
    for top, wall in zip(tops, walls):
        centre = top - radius * n
        low = wall - radius * n
        a = (top - centre) / np.linalg.norm(top - centre)
        b = (low - centre) / np.linalg.norm(low - centre)
        mid = centre + radius * (a + b) / np.linalg.norm(a + b)
        arc = GC_MakeArcOfCircle(*(gp_Pnt(*map(float, q))
                                   for q in (top, mid, low))).Value()
        loft.AddWire(BRepBuilderAPI_MakeWire(
            BRepBuilderAPI_MakeEdge(arc).Edge()).Wire())
    loft.Build()
    if not loft.IsDone():
        raise GeometryError("a stretch of the fillet could not be lofted")
    return _faces(loft.Shape())


def _wire_points(wire, per_edge=24):
    """Points around a wire, in order."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_Orientation
    pts = []
    walk = BRepTools_WireExplorer(wire)
    while walk.More():
        edge = walk.Current()
        c = BRepAdaptor_Curve(edge)
        us = np.linspace(c.FirstParameter(), c.LastParameter(), per_edge)
        seg = [c.Value(float(u)) for u in us]
        seg = np.array([[q.X(), q.Y(), q.Z()] for q in seg])
        if edge.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
            seg = seg[::-1]
        pts.extend(seg[:-1])
        walk.Next()
    return np.asarray(pts)


def _inside_polygon(points, polygon):
    """Which 2D points lie inside a closed 2D polygon (ray casting)."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    px, py = polygon[:, 0], polygon[:, 1]
    qx, qy = np.roll(px, -1), np.roll(py, -1)
    for ax, ay, bx, by in zip(px, py, qx, qy):
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xs = ax + (y - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (x < xs)
    return inside


def ball_points(wire, walls, normal, h, radius, spacing):
    """Points inside a hole, at the height a ball rolled along the walls
    leaves there: what Rhino's Patch is given beside the hole's edges."""
    u, v, n = _frame(normal)
    ring = _wire_points(wire)
    if len(ring) < 3:
        return []
    flat = np.stack([ring @ u, ring @ v], axis=1)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    gu = np.arange(lo[0] + spacing / 2, hi[0], spacing)
    gv = np.arange(lo[1] + spacing / 2, hi[1], spacing)
    if not len(gu) or not len(gv):
        return []
    grid = np.array([(a, b) for a in gu for b in gv])
    grid = grid[_inside_polygon(grid, flat)]
    if not len(grid):
        return []
    # keep clear of the hole's edges, where the patch is held already
    seg_a, seg_b = flat, np.roll(flat, -1, axis=0)
    d = seg_b - seg_a
    dd = np.maximum((d * d).sum(axis=1), 1e-30)
    q = grid[:, None, :]
    s = np.clip(((q - seg_a) * d).sum(axis=2) / dd, 0, 1)
    edge_gap = np.sqrt(((q - (seg_a + s[..., None] * d)) ** 2)
                       .sum(axis=2)).min(axis=1)
    grid = grid[edge_gap > spacing / 2]
    if not len(grid):
        return []
    wall2 = [np.stack([w @ u, w @ v], axis=1) for w in walls]
    pts3 = np.array([[a, b, 0.0] for a, b in grid])
    walls3 = [np.concatenate([w, np.zeros((len(w), 1))], axis=1)
              for w in wall2]
    _near, t = _nearest(pts3, walls3)
    z = h - drop(t, radius)
    return [a * u + b * v + zz * n for (a, b), zz in zip(grid, z)]


def ball_face(wire, walls, normal, h, radius, spacing):
    """A face across a hole, cut from the surface the ball leaves (the
    height a radius-ball lowers each point by, from its distance to the
    walls), on a fine grid with flat facets so a ridge stays a ridge.
    None if the hole's edges don't lie on it."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.gp import gp_Pnt
    u, v, n = _frame(normal)
    ring = _wire_points(wire)
    if len(ring) < 3:
        return None
    flat = np.stack([ring @ u, ring @ v], axis=1)
    lo, hi = flat.min(axis=0) - spacing, flat.max(axis=0) + spacing
    gu = np.linspace(lo[0], hi[0], max(3, int((hi[0] - lo[0]) / spacing)))
    gv = np.linspace(lo[1], hi[1], max(3, int((hi[1] - lo[1]) / spacing)))
    grid = np.array([[a, b, 0.0] for a in gu for b in gv])
    walls3 = [np.concatenate([np.stack([w @ u, w @ v], axis=1),
                              np.zeros((len(w), 1))], axis=1) for w in walls]
    _near, dist = _nearest(grid, walls3)
    z = h - drop(dist, radius)
    arr = TColgp_Array2OfPnt(1, len(gu), 1, len(gv))
    k = 0
    for i in range(len(gu)):
        for j in range(len(gv)):
            q = grid[k][0] * u + grid[k][1] * v + z[k] * n
            arr.SetValue(i + 1, j + 1, gp_Pnt(*map(float, q)))
            k += 1
    fit = GeomAPI_PointsToBSplineSurface(arr, 1, 1, GeomAbs_Shape.GeomAbs_C0,
                                         1e-6)
    if not fit.IsDone():
        return None
    mk = BRepBuilderAPI_MakeFace(fit.Surface(), wire, True)
    if not mk.IsDone():
        return None
    fix = ShapeFix_Face(mk.Face())
    fix.Perform()
    face = fix.Face()
    if not BRepCheck_Analyzer(face).IsValid():
        return None
    return face


def _fill(wire, sewn, inside=()):
    """A face across a hole: flat if the hole is flat, otherwise a patch
    through its edges (Rhino's Patch), and through `inside` points."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.GeomAbs import GeomAbs_Shape
    from .geometry import edges_of
    from OCP.BRepLib import BRepLib
    BRepLib.BuildCurves3d_s(wire)
    flat = BRepBuilderAPI_MakeFace(wire, True)
    if flat.IsDone():
        return flat.Face()
    patch = BRepOffsetAPI_MakeFilling()
    for edge in edges_of(wire):
        patch.Add(edge, GeomAbs_Shape.GeomAbs_C0)
    from OCP.gp import gp_Pnt
    for q in inside:
        patch.Add(gp_Pnt(*map(float, q)))
    patch.Build()
    if not patch.IsDone():
        raise GeometryError("a gap in the fillet could not be patched")
    return _faces(patch.Shape())[0]


def trimmed_fillet(shape, edges, radius):
    """`shape` with `edges` filleted at `radius`, trimmed wherever the
    rolling ball cannot fit. GeometryError where it does not apply (see the
    module's docstring) or does not come out clean."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeSolid,
                                    BRepBuilderAPI_Sewing)
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.ShapeFix import ShapeFix_Solid
    from . import occ
    from .geometry import (boolean_intersection, edges_of, is_valid,
                           volume)
    edges = list(edges)
    if not edges:
        raise GeometryError("pick the edges to fillet")
    if radius <= 0:
        raise GeometryError("the radius must be more than 0")
    top, n = top_of(shape, edges)
    n = np.asarray(n, float) / np.linalg.norm(n)
    r = radius
    centre = np.asarray(_start(_wires(top)[0])[0], float)
    h = float(centre @ n)
    step = r / 8
    notes = []
    # 1. the rails: where the ball's centre can go, seen from above
    wide = pushed_out(top, edges, n, 3 * r)
    path = shrunk(wide, r)
    if not path:
        raise GeometryError("the face is narrower than twice the radius "
                            "everywhere")
    # 2. the easy faces: below the fillet, the shrunk top, the strips
    lower = below(shape, n, h - r)
    faces = [f for f in _faces(lower)
             if not (_flat(f) and abs(float(_start(_wires(f)[0])[0] @ n)
                                      - (h - r)) < 1e-6 * max(1, abs(h))
                     and abs(float(np.dot(_face_normal(f), n))) > 0.999)]
    for f in path:
        faces.extend(_faces(boolean_intersection(f, top)))
    others = [e for e in edges_of(top) if not any(e.IsSame(p) for p in edges)]
    reach = pushed_out(top, others, n, 0.02 * r)
    bounds = _prism(reach, n, 2 * r, 3 * r)
    strips = []
    found = runs(path, edges, r, step, notes)
    notes.append(f"{len(found)} stretch(es) of "
                 f"{[len(tp) for tp, _w in found]} points")
    for tops, walls in found:
        for f in strip(tops, walls, n, r):
            clipped = _clip(f, bounds)
            if not clipped:
                notes.append("a strip was clipped away")
            strips.extend(clipped)
    faces.extend(strips)
    notes.append(f"top {n.round(3).tolist()}, {len(path)} centre region(s), "
                 f"{len(strips)} strip face(s)")
    # the faces beside the edges left square, in the fillet's layer,
    # trimmed where the strips run into them
    slab = _prism(wide, n, r, 2 * r)
    from .geometry import sample_curve as _sample
    wall_lines = _extended([np.asarray(_sample(e, 400), float)
                            for e in edges], r, step)
    for edge in others:
        for wall in _beside(shape, edge):
            if wall.IsSame(top):
                continue
            lens = _lens(edge, wall_lines, n, r) if _flat(wall) else None
            if lens is not None:
                faces.append(lens)
                notes.append("end cut along the ball's profile")
            else:
                faces.extend(_end_face(wall, edge, slab, strips, n, r,
                                       notes))
    from .geometry import surface_area as _area
    notes.append("faces: " + ", ".join(f"{_area(f):.1f}@{_where(f)}"
                                       for f in faces))
    # 3. sew, and fill what is left the way Rhino's Patch would
    sew = BRepBuilderAPI_Sewing(SEW * r)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    sewn = sew.SewedShape()
    holes = ShapeAnalysis_FreeBounds(sewn, SEW * r * 10, False, False)
    patches, failed = [], 0
    from .geometry import edges_of as _edges
    for w in _wires(holes.GetClosedWires()):
        try:
            face = None
            from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace as _MF
            from OCP.BRepLib import BRepLib as _BL
            _BL.BuildCurves3d_s(w)
            if not _MF(w, True).IsDone():
                face = ball_face(w, wall_lines, n, h, r, r / 32)
            patches.append(face if face is not None else _fill(
                w, sewn, ball_points(w, wall_lines, n, h, r,
                                     max(r / 4, step))))
            if face is not None:
                notes.append("(cut from the ball's surface)")
            from .geometry import surface_area
            notes.append(f"gap of {len(_edges(w))} edges at {_where(w)} "
                         f"patched, area {surface_area(patches[-1]):.3f}")
        except Exception as exc:                            # noqa: BLE001
            failed += 1
            notes.append(f"gap of {len(_edges(w))} edges at {_where(w)} NOT "
                         f"patched: {type(exc).__name__}: "
                         + "; ".join(_where(e) for e in _edges(w)))
    if failed:
        raise GeometryError(f"{failed} gap(s) in the fillet could not be "
                            f"patched ({len(patches)} were) | "
                            + "; ".join(notes))
    sew = BRepBuilderAPI_Sewing(SEW * r * 10)
    sew.Add(sewn)
    for f in patches:
        sew.Add(f)
    sew.Perform()
    shells = []
    exp = occ.TopExp_Explorer(sew.SewedShape(), occ.SHELL)
    while exp.More():
        shells.append(exp.Current())
        exp.Next()
    if len(shells) != 1:
        raise GeometryError(
            f"the fillet did not close up ({len(shells)} pieces of "
            f"{[len(_faces(s)) for s in shells]} faces, {len(faces)} faces "
            f"built, {len(strips)} strips, {len(patches)} gaps patched)")
    from OCP.TopoDS import TopoDS
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shells[0])).Solid()
    fix = ShapeFix_Solid(solid)
    fix.Perform()
    out = _outward(fix.Solid())
    if not is_valid(out):
        from OCP.ShapeFix import ShapeFix_Shape
        whole = ShapeFix_Shape(out)
        whole.Perform()
        fixed = _outward(whole.Shape())
        notes.append(f"shape fixer: valid {is_valid(fixed)}")
        if is_valid(fixed):
            out = fixed
        else:
            notes.append("bad faces: " + ", ".join(_bad_faces(out)))
    if not is_valid(out) or not (0 < volume(out) < volume(shape)):
        raise GeometryError(
            f"the fillet did not come out clean [valid {is_valid(out)}, "
            f"volume {volume(shape):.3f} -> {volume(out):.3f}, "
            f"{len(patches)} gaps patched] | " + "; ".join(notes))
    return out


def _end_face(wall, edge, slab, strips, normal, r, notes=None):
    """The part of a face left square that stays: its slice in the
    fillet's layer, cut along the strips' ends where they run into it, and
    kept on the side of the middle of its top edge, low down."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopTools import TopTools_ListOfShape
    from .geometry import boolean_intersection, edges_of, sample_curve
    part = _faces(boolean_intersection(wall, slab))
    if not part:
        return []
    tools = TopTools_ListOfShape()
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    for s in strips:
        for e in edges_of(s):
            # an edge lying in the face, not one ending on it
            mid = sample_curve(e, 3)[1]
            v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, mid))).Vertex()
            d = BRepExtrema_DistShapeShape(v, wall)
            if d.IsDone() and d.Value() < SEW * r:
                tools.Append(e)
    if notes is not None:
        notes.append(f"end: {len(part)} slice(s), {tools.Extent()} strip "
                     "end(s)")
    if tools.Extent() == 0:
        return part
    args = TopTools_ListOfShape()
    for f in part:
        args.Append(f)
    split = BRepAlgoAPI_Splitter()
    split.SetArguments(args)
    split.SetTools(tools)
    split.Build()
    if not split.IsDone():
        raise GeometryError("a face left square could not be trimmed")
    mid = np.asarray(sample_curve(edge, 3)[1], float) - 0.9 * r * \
        np.asarray(normal, float)
    keep = []
    for f in _faces(split.Shape()):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.gp import gp_Pnt
        v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, mid))).Vertex()
        d = BRepExtrema_DistShapeShape(v, f)
        if d.IsDone() and d.Value() < 1e-6 * max(1.0, r):
            keep.append(f)
    if notes is not None:
        notes.append(f"end split into {len(_faces(split.Shape()))}, kept "
                     f"{len(keep)}")
    return keep or part


def _clip(face, solid):
    """The pieces of a face inside a solid: split along the solid's faces,
    then kept by where their middles fall."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_State
    from OCP.TopTools import TopTools_ListOfShape
    from OCP.gp import gp_Pnt
    from . import occ
    from .geometry import pnt_tuple
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(face)
    tools.Append(solid)
    split = BRepAlgoAPI_Splitter()
    split.SetArguments(args)
    split.SetTools(tools)
    split.Build()
    if not split.IsDone():
        raise GeometryError("a strip of the fillet could not be trimmed")
    keep = []
    for piece in _faces(split.Shape()):
        mid = occ.surface_properties(piece).CentreOfMass()
        c = BRepClass3d_SolidClassifier(solid, mid, 1e-7)
        if c.State() == TopAbs_State.TopAbs_IN:
            keep.append(piece)
    return keep


def _face_normal(face):
    from .geometry import face_normal
    return np.asarray(face_normal(face), float)


def _where(shape):
    """A shape's box, rounded, for the notes."""
    from .geometry import bbox
    lo, hi = bbox(shape)
    return ("[" + ",".join(f"{a:.2f}" for a in lo) + ".."
            + ",".join(f"{b:.2f}" for b in hi) + "]")


def _bad_faces(shape):
    """Where the faces the kernel's checker rejects are, for the notes."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    out = []
    check = BRepCheck_Analyzer(shape)
    for f in _faces(shape):
        if not check.IsValid(f):
            from .geometry import surface_area
            out.append(f"{surface_area(f):.1f}@{_where(f)}")
    return out or ["none by face; the shell or solid"]
