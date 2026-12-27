"""Summarize a samply profile (Firefox profiler format) recorded with --unstable-presymbolicate:
where the CPU time went, by pipeline step and by library, and the hottest functions.

  python tools/profile_summary.py prof.json.gz [--syms prof.json.syms.json] [--json out.json]

Stacks are attributed to the first step found walking from the leaf to the root (so time in
a rayon worker inside the decontamination counts as decontamination). Python's own frames
(`python -X perf`) come from the /tmp/perf-<pid>.map file samply read.
"""

import argparse
import bisect
import gzip
import json
from collections import Counter
from pathlib import Path

# (step, substrings of a frame's function name); the first match from the leaf wins
STEPS = [
    ("Suy luận ONNX Runtime", ("onnxruntime", "Mlas", "ort::", "OrtApis", "Eigen::")),
    ("Giải mã RAW (rawloader)", ("rawloader",)),
    ("Hiện ảnh RAW (demosaic, màu)", ("matteforge_core::raw",)),
    ("Khử viền màu", ("fusion_strip", "fusion_pass", "row_means", "estimate_foreground")),
    ("Thu phóng (fast_image_resize)", ("fast_image_resize",)),
    ("Ghép alpha, chỉnh mặt nạ", ("compose_rgba", "compose_over", "refine_alpha")),
    ("Tensor đầu vào", ("to_tensor",)),
    ("Đọc tệp, NumPy, Python", ("py::", "_PyEval", "PyObject", "numpy", "_Py")),
]


def load_symbols(path):
    syms = json.loads(Path(path).read_text())
    strings = syms["string_table"]
    tables = {}
    for lib in syms["data"]:
        rows = sorted(lib["symbol_table"], key=lambda r: r["rva"])
        tables[lib["debug_name"]] = ([r["rva"] for r in rows], rows, strings)
    return tables


def lookup(tables, lib, addr):
    t = tables.get(lib)
    if not t:
        return None
    starts, rows, strings = t
    i = bisect.bisect_right(starts, addr) - 1
    if i >= 0 and addr < rows[i]["rva"] + max(rows[i]["size"], 1):
        return strings[rows[i]["symbol"]]
    return None


def perf_map(path):
    if not path or not Path(path).exists():
        return [], []
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3:
            rows.append((int(parts[0], 16), int(parts[1], 16), parts[2]))
    rows.sort()
    return [r[0] for r in rows], rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--syms")
    ap.add_argument("--map", help="perf map of the Python process (default: from the profile's libs)")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    prof = json.load(gzip.open(args.profile))
    tables = load_symbols(args.syms or str(args.profile).replace(".json.gz", ".json.syms.json"))
    libs = prof["libs"]
    pmap = args.map or next((l["path"] for l in libs if l["name"].startswith("perf-")), None)
    pstarts, prows = perf_map(pmap)

    steps, by_lib, self_fn = Counter(), Counter(), Counter()
    total = 0
    for th in prof["threads"]:
        strings = th["stringArray"]
        ft, fn, rt, st = th["frameTable"], th["funcTable"], th["resourceTable"], th["stackTable"]
        names = {}

        def frame_name(f):
            if f in names:
                return names[f]
            func = ft["func"][f]
            res = fn["resource"][func]
            lib = libs[rt["lib"][res]]["name"] if res is not None and res >= 0 and rt["lib"][res] is not None else "?"
            addr = ft["address"][f]
            name = None
            if lib.startswith("perf-") and addr is not None and addr >= 0:
                i = bisect.bisect_right(pstarts, addr) - 1
                if i >= 0 and addr < prows[i][0] + prows[i][1]:
                    name = prows[i][2]
            elif addr is not None and addr >= 0:
                name = lookup(tables, lib, addr)
            name = name or strings[fn["name"][func]]
            names[f] = (lib, name)
            return names[f]

        s = th["samples"]
        weights = s.get("weight") or [1] * s["length"]
        for stack, w in zip(s["stack"], weights):
            if stack is None:
                continue
            w = w or 1
            total += w
            leaf_lib, leaf_name = frame_name(st["frame"][stack])
            by_lib[leaf_lib] += w
            self_fn[(leaf_lib, leaf_name)] += w
            step = None
            node = stack
            while node is not None and step is None:
                _, name = frame_name(st["frame"][node])
                for label, keys in STEPS:
                    if any(k in name for k in keys):
                        step = label
                        break
                node = st["prefix"][node]
            steps[step or "Khác (hệ thống, chờ luồng)"] += w

    def pct(n):
        return 100.0 * n / total if total else 0.0

    print(f"{total} mẫu (1 mẫu = 1 ms CPU của một luồng)\n\nTheo bước:")
    for k, v in steps.most_common():
        print(f"  {k:<36} {pct(v):5.1f} %")
    print("\nTheo thư viện (hàm lá):")
    for k, v in by_lib.most_common(8):
        print(f"  {k:<44} {pct(v):5.1f} %")
    print("\nHàm nóng nhất (thời gian tự thân):")
    for (lib, name), v in self_fn.most_common(args.top):
        print(f"  {pct(v):5.1f} %  {name[:90]}  [{lib}]")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(
                {
                    "samples": total,
                    "steps": {k: round(pct(v), 2) for k, v in steps.most_common()},
                    "libraries": {k: round(pct(v), 2) for k, v in by_lib.most_common(10)},
                    "top_functions": [{"lib": l, "name": n, "percent": round(pct(v), 2)} for (l, n), v in self_fn.most_common(args.top)],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
