"""List every OCP name Serpentine3D uses and which ones OCP 8 no longer has."""
import ast, importlib, pathlib, re, sys
from collections import Counter

missing, uses, total = {}, Counter(), set()
for path in pathlib.Path("serpentine3d").rglob("*.py"):
    src = path.read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("OCP"):
            for a in node.names:
                total.add((node.module, a.name))
                uses[(node.module, a.name)] += 1
    # attribute uses like TopTools.TopTools_IndexedMapOfShape or Class.Method_s
for mod, name in sorted(total):
    try:
        m = importlib.import_module(mod)
        ok = hasattr(m, name)
    except Exception as e:
        ok = False
    if not ok:
        missing.setdefault(mod, []).append(name)
n = sum(len(v) for v in missing.values())
print(f"OCP names imported: {len(total)}; missing in OCP 8: {n}")
for mod, names in sorted(missing.items()):
    print(f"  {mod}: {', '.join(names)}")
# rough count of files touched
files = Counter()
for path in pathlib.Path("serpentine3d").rglob("*.py"):
    src = path.read_text()
    for names in missing.values():
        for nm in names:
            if re.search(rf"\b{re.escape(nm)}\b", src):
                files[str(path)] += 1
print(f"files using a missing name: {len(files)}")
for f, c in files.most_common(40):
    print(f"  {c:3d} {f}")
