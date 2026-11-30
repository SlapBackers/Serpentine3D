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
EDGE_SHIFT = 1.25e-3    # of the radius: 0.01 mm at 8 mm
OVERLAP = 0.02          # of the radius: how far the swept disc reaches in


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
    n = np.asarray(normal, float)
    pieces = [top]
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
    return out


def _half_disc(at, out, up, r):
    """The half disc of radius r standing at `at`, on the `out` side, with
    a strip reaching a little back inward: its flat side would otherwise
    lie exactly on the side of the shrunk top's prism, and two faces lying
    on each other are what a union handles worst."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge,
                                    BRepBuilderAPI_MakeFace,
                                    BRepBuilderAPI_MakeWire)
    from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
    from OCP.gp import gp_Pnt
    P = (lambda v: gp_Pnt(*map(float, v)))
    top, side, bottom = at + r * up, at + r * out, at - r * up
    back = -OVERLAP * r * out
    edges = [
        GC_MakeArcOfCircle(P(bottom), P(side), P(top)).Value(),
        GC_MakeSegment(P(top), P(top + back)).Value(),
        GC_MakeSegment(P(top + back), P(bottom + back)).Value(),
        GC_MakeSegment(P(bottom + back), P(bottom)).Value(),
    ]
    wire = BRepBuilderAPI_MakeWire()
    for c in edges:
        wire.Add(BRepBuilderAPI_MakeEdge(c).Edge())
    return wire.Wire()


def _path(face, shift, samples=24):
    """Each loop of a face rebuilt edge by edge, `shift` along the way:
    edges that come out of a 2D offset can lack the 3D curve a sweep
    reads, so each is sampled through the face and laid again. A corner
    between two edges stays a corner."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge,
                                    BRepBuilderAPI_MakeWire)
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.gp import gp_Pnt
    shift = np.asarray(shift, float)
    out = []
    for wire in _wires(face):
        loop = BRepBuilderAPI_MakeWire()
        walk = BRepTools_WireExplorer(wire, face)
        while walk.More():
            edge = walk.Current()
            c = BRepAdaptor_Curve(edge, face)
            us = np.linspace(c.FirstParameter(), c.LastParameter(), samples)
            pts = [c.Value(float(u)) for u in us]
            pts = np.array([[p.X(), p.Y(), p.Z()] for p in pts]) + shift
            if edge.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
                pts = pts[::-1]
            if np.linalg.norm(pts[-1] - pts[0]) < 1e-6 and \
                    np.ptp(pts, axis=0).max() < 1e-6:
                walk.Next()
                continue
            arr = TColgp_Array1OfPnt(1, len(pts))
            for i, q in enumerate(pts):
                arr.SetValue(i + 1, gp_Pnt(*map(float, q)))
            curve = GeomAPI_PointsToBSpline(arr, 3, 5).Curve()
            loop.Add(BRepBuilderAPI_MakeEdge(curve).Edge())
            walk.Next()
        if loop.IsDone():
            out.append(loop.Wire())
    return out


def swept(wire, face, normal, r, down=0.0):
    """The half disc swept along a loop of the shrunk top, outward."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_TransitionMode
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
    from OCP.gp import gp_Dir
    n = np.asarray(normal, float)
    p, t = _start(wire)
    out = np.cross(t, n)
    out /= np.linalg.norm(out)
    if _inside(face, p + down * n + 1e-4 * r * out):
        out = -out
    pipe = BRepOffsetAPI_MakePipeShell(wire)
    pipe.SetMode(gp_Dir(*map(float, n)))
    pipe.SetTransitionMode(
        BRepBuilderAPI_TransitionMode.BRepBuilderAPI_RoundCorner)
    pipe.Add(_half_disc(p, out, n, r), False, False)
    pipe.Build()
    if not pipe.IsDone():
        raise GeometryError("the ball's path could not be swept")
    pipe.MakeSolid()
    return _outward(pipe.Shape())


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


def trimmed_fillet(shape, edges, radius):
    """`shape` with `edges` filleted at `radius`, trimmed wherever the
    rolling ball cannot fit. GeometryError where it does not apply (see the
    module's docstring) or does not come out clean."""
    from .geometry import (boolean_difference, is_valid, surface_area,
                           translate, volume)
    edges = list(edges)
    if not edges:
        raise GeometryError("pick the edges to fillet")
    if radius <= 0:
        raise GeometryError("the radius must be more than 0")
    top, n = top_of(shape, edges)
    n = np.asarray(n, float) / np.linalg.norm(n)
    r = radius
    ball = r * (1 + EDGE_SHIFT)
    wide = pushed_out(top, edges, n, 3 * r)
    path = shrunk(wide, r)
    if not path:
        raise GeometryError("the face is narrower than twice the radius "
                            "everywhere")
    # what the ball keeps: the shrunk top, from below its centre to above
    # the top, and the half disc along its outline, a radius down
    kept = [_prism(path, n, 2 * r, 2 * r + ball + r)]
    for face in path:
        for wire in _path(face, -r * n):
            kept.append(swept(wire, face, n, ball, down=r))
    sweeps = [volume(k) for k in kept[1:]]
    first = volume(kept[0])
    kept = _fuse(kept)
    layer = _prism(wide, n, r, r + ball)
    cut = boolean_difference(layer, kept)
    out = boolean_difference(shape, cut)
    if not is_valid(out) or volume(out) >= volume(shape) - 1e-9:
        raise GeometryError(
            "the trimmed fillet did not come out clean "
            f"[valid {is_valid(out)}, volume {volume(shape):.3f} -> "
            f"{volume(out):.3f}; kept valid {is_valid(kept)} volume "
            f"{volume(kept):.3f} (shrunk prism {first:.3f}, sweeps "
            f"{[round(s, 3) for s in sweeps]}); layer {volume(layer):.3f}; "
            f"top area {surface_area(top):.3f}, widened "
            f"{[round(surface_area(f), 3) for f in wide]}, shrunk "
            f"{[round(surface_area(f), 3) for f in path]}; cut valid "
            f"{is_valid(cut)} volume {volume(cut):.3f}]")
    return _unified(out)
