"""A small batch job for profiling Python + Rust together (scripts/experiments.sh profile):

  samply record -- python -X perf tools/profile_job.py RAW_DIR --model M

Decodes the camera RAW files, cuts each one out on white with Engine.remove (CPU), then runs
the post-processing of the same images on 8 Python threads. `-X perf` makes CPython write
/tmp/perf-<pid>.map so its own functions show up in the profile next to the Rust ones.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import matteforge as mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=2)
    args = ap.parse_args()
    files = sorted(p for p in Path(args.raw_dir).iterdir() if p.suffix.lower() in (".nef", ".cr2", ".arw", ".dng"))
    files = files[: args.limit]
    eng = mf.Engine(args.model)
    images = []
    for f in files:
        img = mf.decode(f.read_bytes())
        out = eng.remove(img, "white")
        images.append((img, eng.alpha(img)))
        print(f.name, img.shape, out.shape, flush=True)
    mf.set_parallel(False)
    small = [np.ascontiguousarray(a[::4, ::4]) for _, a in images]
    jobs = [(img, m) for (img, _), m in zip(images, small)] * 4
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda j: mf.postprocess(j[0], j[1], "white"), jobs))
    print("xong", len(jobs), "lần hậu xử lý trên 8 luồng")


if __name__ == "__main__":
    main()
