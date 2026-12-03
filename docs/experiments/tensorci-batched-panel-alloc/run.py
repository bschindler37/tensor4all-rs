#!/usr/bin/env python3
"""tensorci: allocations of crossinterpolate2 with and without a batched callback.

Builds probe.rs as a disposable example of crates/tensor4all-tensorci (copied there for the build and
removed again), runs it once, and writes results.csv, host.txt and rustc.txt here.

Usage (repository root):
  RAYON_NUM_THREADS=1 python3 docs/experiments/tensorci-batched-panel-alloc/run.py [--reps 5] [--out results.csv]

Ablation (the with_capacity change, measurement only):
  git apply docs/experiments/tensorci-batched-panel-alloc/ablation-with-capacity.patch
  RAYON_NUM_THREADS=1 python3 docs/experiments/tensorci-batched-panel-alloc/run.py --out results-with-capacity.csv
  git checkout crates/tensor4all-tensorci/src/tensorci2.rs
"""
import argparse, os, platform, shutil, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXAMPLE = ROOT / "crates/tensor4all-tensorci/examples/t0a_probe.rs"


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def host_text():
    try:
        brand = out("sysctl", "-n", "machdep.cpu.brand_string").strip()
    except (OSError, subprocess.CalledProcessError):
        brand = ""
    return "\n".join(x for x in (brand, platform.platform(), platform.machine()) if x) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()
    env = dict(os.environ, RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS", "1"))
    shutil.copy2(HERE / "probe.rs", EXAMPLE)
    try:
        subprocess.run(["cargo", "build", "--release", "--jobs", "1", "-p", "tensor4all-tensorci",
                        "--example", "t0a_probe"], cwd=ROOT, check=True, env=env)
        target = Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
        csv = subprocess.run([str(target / "release/examples/t0a_probe"), str(args.reps)], cwd=ROOT,
                             env=env, capture_output=True, text=True, check=True).stdout
    finally:
        EXAMPLE.unlink(missing_ok=True)
    (HERE / args.out).write_text(csv)
    (HERE / "host.txt").write_text(host_text())
    (HERE / "rustc.txt").write_text(out("rustc", "-V"))
    print(csv, end="")


if __name__ == "__main__":
    main()
