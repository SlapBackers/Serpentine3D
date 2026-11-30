"""A fillet trimmed where it cannot fit, as Fusion 360 makes it.

The piece: 60 long, 10 tall, two wavy walls 24 apart that bend as tight as
2.8 mm and come within about 14 mm of each other. The kernel's fillet stops
near 2.8 mm on its top edges; this one goes to 8 mm, keeping the full
radius wherever the ball fits, a ridge where the two fillets meet, and the
ends square.
"""

import math
import time
import warnings

import numpy as np
import pytest

from serpentine3d.core import geometry as g
from serpentine3d.core import trimmed_fillet as tf

LENGTH, HEIGHT, WAVE, AMPLITUDE = 60.0, 10.0, 30.0, 8.0


def _wall(y0, x):
    return y0 + AMPLITUDE * np.sin(2 * np.pi * x / WAVE)


def _piece():
    xs = np.linspace(-LENGTH / 2, LENGTH / 2, 121)
    near = [(float(x), float(_wall(12, x)), 0.0) for x in xs]
    far = [(float(x), float(_wall(-12, x)), 0.0) for x in xs[::-1]]
    a = g.make_interp_curve(near)
    b = g.make_interp_curve(far)
    end1 = g.make_line(near[-1], far[0])
    end2 = g.make_line(far[-1], near[0])
    profile = g.join_curves([a, end1, b, end2])
    return g.extrude(profile, (0, 0, 1), HEIGHT, cap=True)


def _wavy_top_edges(shape):
    out = []
    for e in g.edges_of(shape):
        lo, hi = g.bbox(e)
        if lo[2] > HEIGHT - 1e-6 and hi[0] - lo[0] > LENGTH / 2:
            out.append(e)
    return out


def _height_at(shape, x, y):
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    hit = IntCurvesFace_ShapeIntersector()
    hit.Load(shape, 1e-7)
    hit.Perform(gp_Lin(gp_Pnt(x, y, HEIGHT + 5), gp_Dir(0, 0, -1)),
                -1e9, 1e9)
    zs = [hit.Pnt(i).Z() for i in range(1, hit.NbPnt() + 1)]
    return max(zs) if zs else None


def _expected(x, y, radius):
    xs = np.linspace(-LENGTH / 2 - 3 * radius, LENGTH / 2 + 3 * radius, 6000)
    t = min(np.hypot(xs - x, _wall(12, xs) - y).min(),
            np.hypot(xs - x, _wall(-12, xs) - y).min())
    return HEIGHT - float(tf.drop(t, radius)), t


@pytest.fixture(scope="module")
def piece():
    return _piece()


def test_the_kernel_stops_short_of_8mm(piece):
    with pytest.raises(g.GeometryError):
        g.fillet_edges(piece, 8.0, edges=_wavy_top_edges(piece))


def test_8mm_comes_out_close_to_a_rolling_ball(piece):
    edges = _wavy_top_edges(piece)
    assert len(edges) == 2
    start = time.perf_counter()
    out = tf.trimmed_fillet(piece, edges, 8.0)
    took = time.perf_counter() - start
    assert g.is_valid(out)
    rng = np.random.default_rng(1)
    errs_far, errs_near, n_inside = [], [], 0
    for _ in range(400):
        x = rng.uniform(-LENGTH / 2 + 1, LENGTH / 2 - 1)
        y = rng.uniform(-20, 20)
        if not (_wall(-12, x) + 0.05 < y < _wall(12, x) - 0.05):
            continue
        n_inside += 1
        z = _height_at(out, x, y)
        want, t = _expected(x, y, 8.0)
        if z is None:
            continue
        (errs_near if t < 1.0 else errs_far).append(abs(z - want))
    report = (f"trimmed fillet 8mm: {took:.1f}s, valid, "
              f"volume {g.volume(piece):.0f} -> {g.volume(out):.0f}, "
              f"{len(g.faces_of(out))} faces; height error over "
              f"{len(errs_far)} points a mm or more from a wall: max "
              f"{max(errs_far):.3f}, mean {np.mean(errs_far):.4f}; within "
              f"a mm of a wall ({len(errs_near)}): max "
              f"{max(errs_near) if errs_near else 0:.3f}")
    warnings.warn(report)
    assert max(errs_far) < 0.1, report


def test_the_ends_stay_square(piece):
    out = tf.trimmed_fillet(piece, _wavy_top_edges(piece), 8.0)
    # the middle of each end still reaches the top
    for x in (-LENGTH / 2 + 0.01, LENGTH / 2 - 0.01):
        assert _height_at(out, x, 0.0) == pytest.approx(HEIGHT, abs=1e-3)


def test_edges_not_around_one_flat_face_are_refused():
    box = g.make_box((0, 0, 0), 10, 10, 10)
    top = [e for e in g.edges_of(box) if g.bbox(e)[0][2] > 9.99][:1]
    side = [e for e in g.edges_of(box)
            if g.bbox(e)[1][2] - g.bbox(e)[0][2] > 9.99][:1]
    with pytest.raises(g.GeometryError):
        tf.trimmed_fillet(box, top + side, 2.0)


def test_a_box_edge_matches_the_kernels_fillet():
    box = g.make_box((0, 0, 0), 20, 20, 10)
    edge = [e for e in g.edges_of(box)
            if g.bbox(e)[0][2] > 9.99 and g.bbox(e)[0][1] < 0.01
            and g.bbox(e)[1][1] < 0.01]
    ours = tf.trimmed_fillet(box, edge, 3.0)
    kernel = g.fillet_edges(box, 3.0, edges=edge)
    assert g.volume(ours) == pytest.approx(g.volume(kernel), rel=2e-3), \
        tf.plan(box, edge, 3.0)[2].min()
    warnings.warn(f"box edge 3mm: volume ours {g.volume(ours):.3f}, "
                  f"kernel {g.volume(kernel):.3f}, exact "
                  f"{20*20*10 - (9 - math.pi * 9 / 4) * 20:.3f}")


def test_experiment_kernel_opening(piece):
    """Experiment: shrink by r and grow back by r with the kernel's own
    rolling-ball offset, and see whether it copes with the wavy walls."""
    from OCP.BRepOffset import BRepOffset_Mode
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.GeomAbs import GeomAbs_JoinType
    report = []
    for r in (2.0, 4.0, 8.0):
        try:
            start = time.perf_counter()
            mk = BRepOffsetAPI_MakeOffsetShape()
            mk.PerformByJoin(piece, -r, 1e-4, BRepOffset_Mode.BRepOffset_Skin,
                             False, True, GeomAbs_JoinType.GeomAbs_Arc)
            inner = mk.Shape()
            mk2 = BRepOffsetAPI_MakeOffsetShape()
            mk2.PerformByJoin(inner, r, 1e-4, BRepOffset_Mode.BRepOffset_Skin,
                              False, True, GeomAbs_JoinType.GeomAbs_Arc)
            opened = mk2.Shape()
            report.append(f"r={r}: {time.perf_counter() - start:.1f}s, "
                          f"inner valid {g.is_valid(inner)} vol "
                          f"{g.volume(inner):.0f}, opened valid "
                          f"{g.is_valid(opened)} vol {g.volume(opened):.0f}")
        except Exception as exc:                            # noqa: BLE001
            report.append(f"r={r}: {type(exc).__name__} {exc}")
    warnings.warn("kernel opening: " + " | ".join(report))
