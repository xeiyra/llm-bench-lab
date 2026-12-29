"""Own analysis script: regenerate the lbl.* import graph from source and run
Tarjan SCC. Read-only over the repo; stdout only."""
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
files = sorted(SRC.glob("lbl/**/*.py"))

def module_of(path: Path) -> str:
    rel = path.relative_to(SRC)
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        parts.pop()
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)

mods = {module_of(p) for p in files}

edges = set()
for path in files:
    mod = module_of(path)
    pkg_parts = mod.split(".")
    base = pkg_parts if path.name == "__init__.py" else pkg_parts[:-1]
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(r"^\s*from\s+(\.+)([\w.]*)\s+import\s+(.+)$", text, re.M):
        dots, rest, names = m.group(1), m.group(2), m.group(3)
        up = len(dots) - 1
        target_parts = base[: len(base) - up] if up else list(base)
        if rest:
            target_parts += rest.split(".")
        target = ".".join(target_parts)
        if not target.startswith("lbl"):
            continue
        for name in names.split(","):
            name = name.strip().split(" as ")[0].strip()
            if not name or name == "*" or name == "(":
                continue
            sub = f"{target}.{name}"
            if sub in mods:
                edges.add((mod, sub))
        if target in mods and target != mod:
            edges.add((mod, target))
    for m in re.finditer(r"^\s*import\s+(lbl[\w.]*)", text, re.M):
        target = m.group(1)
        if target in mods and target != mod:
            edges.add((mod, target))

# Tarjan SCC (iterative-safe recursion limit)
sys.setrecursionlimit(10000)
graph = {}
for a, b in edges:
    graph.setdefault(a, []).append(b)
index, low, onstack, stack, counter, sccs = {}, {}, set(), [], [0], []

def stronghold(v):
    index[v] = low[v] = counter[0]
    counter[0] += 1
    stack.append(v)
    onstack.add(v)
    for w in graph.get(v, ()):
        if w not in index:
            stronghold(w)
            low[v] = min(low[v], low[w])
        elif w in onstack:
            low[v] = min(low[v], index[w])
    if low[v] == index[v]:
        comp = []
        while True:
            w = stack.pop()
            onstack.discard(w)
            comp.append(w)
            if w == v:
                break
        sccs.append(comp)

for v in sorted(mods):
    if v not in index:
        stronghold(v)

big = [c for c in sccs if len(c) > 1]
print(f"modules: {len(mods)}  edges: {len(edges)}")
print("SCCs >1 node: " + (", ".join(",".join(sorted(c)) for c in big) if big
                           else "NONE (graph is a DAG)"))

def pkg(m):
    parts = m.split(".")
    return ".".join(parts[:2]) if len(parts) > 2 else m

pkg_edges = sorted({(pkg(a), pkg(b)) for a, b in edges if pkg(a) != pkg(b)})
print("\npackage-level edges (cross-package):")
for a, b in pkg_edges:
    print(f"  {a} -> {b}")

print("\nedges touching validity:")
for a, b in sorted(edges):
    if "validity" in a or "validity" in b:
        print(f"  {a} -> {b}")

print("\nedges runner<->services / runner<->optimizer / optimizer<->runner:")
for a, b in sorted(edges):
    pa, pb = pkg(a), pkg(b)
    if {pa, pb} in ({"lbl.runner", "lbl.services"}, {"lbl.runner", "lbl.optimizer"},
                    {"lbl.optimizer", "lbl.runner"}, {"lbl.runner", "lbl.validity"},
                    {"lbl.services", "lbl.validity"}, {"lbl.optimizer", "lbl.validity"}):
        print(f"  {a} -> {b}")
