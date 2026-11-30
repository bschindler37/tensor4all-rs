#!/usr/bin/env python3
"""Issue #1538: simplett SVD compression vs the treetn chain route at small chi.

Builds compress.rs as a disposable example of crates/tensor4all-treetn (it is copied there for the
build and removed again; the binary is copied to target/issue-1538/), runs one chi at a time,
and writes results.csv, host.txt, rustc.txt, summary.md here. The shared CARGO_TARGET_DIR is used:
only target/issue-1538/ is removed afterwards (plus the example's own build outputs, by hand).

Usage (repository root; commit first):
  RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    nice -n 15 python3 docs/experiments/issue-1538/run.py [--L 16] [--no-build]
"""
import argparse, math, os, platform, shutil, subprocess
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRATCH = ROOT / "target" / "issue-1538"
EXAMPLE = ROOT / "crates/tensor4all-treetn/examples/issue1538_compress.rs"
CHIS = [2, 4, 8, 16, 32, 64, 128]
HEADER = "L,chi,tol,arm,max_bond,links,rel_frobenius_err,max_abs_err,t_convert_in_ms,t_compress_ms,t_convert_out_ms,t_total_ms"
SIMPLETT, CHAIN, TRUNC, TAIL = "simplett_session", "treetn_pervalue_chain", "treetn_pervalue_truncate", "treetn_tailsum_truncate"


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def host_text():
    def best(*cmd):
        try:
            return out(*cmd).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    brand = best("sysctl", "-n", "machdep.cpu.brand_string")
    if not brand:
        try:
            brand = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        except (OSError, StopIteration):
            brand = ""
    return "\n".join(x for x in (brand, platform.platform(), platform.machine()) if x) + "\n"


def build():
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    shutil.copy2(HERE / "compress.rs", EXAMPLE)
    try:
        subprocess.run(["nice", "-n", "15", "cargo", "build", "--release", "--jobs", "2", "-p", "tensor4all-treetn",
                        "--features", "simplett-bridge", "--example", "issue1538_compress"], cwd=ROOT, check=True)
        target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
        shutil.copy2(target / "release/examples/issue1538_compress", SCRATCH / "issue1538_compress")
    finally:
        EXAMPLE.unlink(missing_ok=True)


def summarize(rows):
    by = {(int(r["chi"]), float(r["tol"]), r["arm"]): r for r in rows}
    chis = sorted({k[0] for k in by})
    tols = sorted({k[1] for k in by}, reverse=True)
    f = lambda r, c: float(r[c])
    nsum = lambda r: sum(map(int, r["links"].split(";")))
    md = []
    n = len(chis) * len(tols)
    mism_chain = sum(by[(c, t, SIMPLETT)]["links"] != by[(c, t, CHAIN)]["links"] for c in chis for t in tols)
    mism_trunc = sum(by[(c, t, SIMPLETT)]["links"] != by[(c, t, TRUNC)]["links"] for c in chis for t in tols)
    mism_tail = sum(by[(c, t, SIMPLETT)]["links"] != by[(c, t, TAIL)]["links"] for c in chis for t in tols)
    same_tail = sum(by[(c, t, TAIL)]["links"] == by[(c, t, TRUNC)]["links"] for c in chis for t in tols)
    md.append(f"per-value link-dim mismatches vs simplett: chain {mism_chain}/{n}, truncate_in {mism_trunc}/{n}; "
              f"tail-sum equals per-value truncate in {same_tail}/{len(chis)*len(tols)} cases, differs from simplett in {mism_tail}")
    md.append("")
    for tol in (1e-4, 1e-8):
        key = min(tols, key=lambda t: abs(math.log10(t) - math.log10(tol)))
        md.append(f"Wall time (ms, median), tolerance {key:g}; ratio = arm / simplett")
        md.append("")
        md.append("| chi | max bond | simplett | chain in | chain compress | chain out | chain total | total/simplett | compress/simplett | truncate pv total | tail-sum total | tail/simplett |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in chis:
            s, ch, tr, ta = (by[(c, key, a)] for a in (SIMPLETT, CHAIN, TRUNC, TAIL))
            st = f(s, "t_total_ms")
            md.append(f"| {c} | {s['max_bond']} | {st:.3f} | {f(ch,'t_convert_in_ms'):.3f} | {f(ch,'t_compress_ms'):.3f} | {f(ch,'t_convert_out_ms'):.3f} | "
                      f"{f(ch,'t_total_ms'):.3f} | {f(ch,'t_total_ms')/st:.2f} | {f(ch,'t_compress_ms')/st:.2f} | {f(tr,'t_total_ms'):.3f} | "
                      f"{f(ta,'t_total_ms'):.3f} | {f(ta,'t_total_ms')/st:.2f} |")
        md.append("")
    md.append(f"Median over the {len(tols)} tolerances of (arm time) / (simplett time)")
    md.append("")
    md.append("| chi | chain total | chain compress-only | truncate pv total | tail-sum total | conversion share of chain total |")
    md.append("|---|---|---|---|---|---|")
    for c in chis:
        def ratio(a, col="t_total_ms"):
            return median(f(by[(c, t, a)], col) / f(by[(c, t, SIMPLETT)], "t_total_ms") for t in tols)
        conv = median((f(by[(c, t, CHAIN)], "t_convert_in_ms") + f(by[(c, t, CHAIN)], "t_convert_out_ms")) / f(by[(c, t, CHAIN)], "t_total_ms") for t in tols)
        md.append(f"| {c} | {ratio(CHAIN):.2f} | {ratio(CHAIN,'t_compress_ms'):.2f} | {ratio(TRUNC):.2f} | {ratio(TAIL):.2f} | {conv:.0%} |")
    md.append("")
    targets = (1e-3, 1e-5, 1e-7, 1e-9)
    md.append("Rank at equal error: smallest max bond (sum of link dims) among all tolerances with achieved relative Frobenius error <= target")
    md.append("")
    md.append("| chi | target | simplett | treetn per-value (chain) | treetn tail-sum |")
    md.append("|---|---|---|---|---|")
    for c in chis:
        for e in targets:
            cells = []
            for a in (SIMPLETT, CHAIN, TAIL):
                ok = [by[(c, t, a)] for t in tols if f(by[(c, t, a)], "rel_frobenius_err") <= e]
                if not ok:
                    cells.append("n/a")
                    continue
                best = min(ok, key=lambda r: (nsum(r), int(r["max_bond"])))
                cells.append(f"{best['max_bond']} ({nsum(best)})")
            md.append(f"| {c} | {e:g} | " + " | ".join(cells) + " |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--suffix", default="", help="output file suffix, e.g. -after-1557 (results<suffix>.csv, summary<suffix>.md)")
    ap.add_argument("--summarize-only", action="store_true", help="rebuild summary.md from results.csv")
    ap.add_argument("--chis", type=int, nargs="*", default=CHIS)
    args = ap.parse_args()
    if args.summarize_only:
        cols = HEADER.split(",")
        lines = (HERE / f"results{args.suffix}.csv").read_text().splitlines()[1:]
        (HERE / f"summary{args.suffix}.md").write_text(summarize([dict(zip(cols, l.split(","))) for l in lines]))
        return
    if not args.no_build:
        build()
    (HERE / "rustc.txt").write_text(out("rustc", "-Vv"))
    (HERE / "host.txt").write_text(host_text())
    env = dict(os.environ, RAYON_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    lines = []
    for chi in args.chis:
        reps = 21 if chi <= 32 else 11
        r = subprocess.run(["nice", "-n", "15", str(SCRATCH / "issue1538_compress"), str(args.L), str(chi), str(reps)],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        lines += r.stdout.splitlines()
        print(f"chi={chi} done", flush=True)
    (HERE / f"results{args.suffix}.csv").write_text(HEADER + "\n" + "\n".join(lines) + "\n")
    cols = HEADER.split(",")
    (HERE / f"summary{args.suffix}.md").write_text(summarize([dict(zip(cols, l.split(","))) for l in lines]))
    shutil.rmtree(SCRATCH, ignore_errors=True)


if __name__ == "__main__":
    main()
