"""Which OCP names Serpentine3D uses are gone in OCP 8, and what to use instead."""
import ast, importlib, pathlib, pkgutil, re
import OCP
used = set()
for path in pathlib.Path("serpentine3d").rglob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("OCP"):
            for a in node.names:
                used.add((node.module, a.name))
missing = []
for mod, name in sorted(used):
    try:
        ok = hasattr(importlib.import_module(mod), name)
    except Exception:
        ok = False
    if not ok:
        missing.append((mod, name))
print(f"used {len(used)}, missing {len(missing)}")
coll = importlib.import_module("OCP.collections")
cnames = [n for n in dir(coll) if not n.startswith("_")]
print("OCP.collections has", len(cnames), "names")
for mod, name in missing:
    tail = name.split("_", 1)[1]
    words = re.findall(r"[A-Z][a-z0-9]*", tail)
    cands = [n for n in cnames if all(w.lower() in n.lower() for w in words if w not in ("Of",))][:8]
    print(f"{mod}.{name}: {cands}")
# where did FClass2d go?
hits = []
for m in pkgutil.iter_modules(OCP.__path__):
    try:
        mm = importlib.import_module(f"OCP.{m.name}")
    except Exception:
        continue
    hits += [f"OCP.{m.name}.{n}" for n in dir(mm) if "FClass2d" in n]
print("FClass2d:", hits)
for want in ["Array1_double","Array1_int","Array1_gp_Pnt","Array1_gp_Pnt2d","Array2_gp_Pnt","Array2_double",
             "HArray1_gp_Pnt","HArray1_gp_Pnt2d","HArray1_double","List_TopoDS_Shape","HSequence_TopoDS_Shape",
             "IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher",
             "IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher",
             "Sequence_TCollection_AsciiString"]:
    print(want, hasattr(coll, want))
