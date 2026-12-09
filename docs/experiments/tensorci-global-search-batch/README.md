# tensorci: batch surface of `crossinterpolate2_matrix`, and the global pivot search

Measurement only, no library change. The base is upstream `main` at `0d701f61`.
Apple M3 only ([host.txt](host.txt), [rustc.txt](rustc.txt)), release build, one thread (`RAYON_NUM_THREADS=1`), f64. One run per case. x86_64 not measured.

## What is measured

[`surface.rs`](surface.rs) runs `crossinterpolate2_matrix` on four cheap synthetic functions:
- `lorentz5d_d10`: 5 sites of dimension 10;
- `grouped3x4_d2`: 12 binary sites, three variables;
- `quantics20_d2`: 20 binary sites;
- `grouped3x8_d2`: 24 binary sites, three variables.

Each runs as a 1 × 1 and as a 2 × 2 matrix, with tol 1e-8, `max_iter` 30, seed 1, and otherwise default options (Full pivoting). For every call of the source callback it records the number of points in that call.

- [results.csv](results.csv): default options.
- [results-noglobal.csv](results-noglobal.csv): the same runs with the global pivot search off (`SURFACE_NOGLOBAL=1`, which sets `nsearch = 0, max_nglobal_pivot = 0`).

Columns: `call_size`, `calls` (number of calls of that size), the final rank, the sweeps, and `distinct_points` (`MatrixSamplingStats::source_points`).

Points attributed to the global search are the difference between the two files. Switching the search off also changes the sweep trajectory, so that attribution is approximate.

## Summary

```sh
python3 summarize.py results.csv results-noglobal.csv
```

The summary shows the share of points in calls of at least 2, 16, 32 and 64 points, and the number of one-point calls.

| case | distinct points | ≈ from the global search | one-point calls | points in calls ≥ 32 | the same with the search off |
|---|---|---|---|---|---|
| grouped3x8_d2 1×1 | 19 284 | 10 961 | 8 029 | 56 % | 89 % (378 one-point calls) |
| grouped3x8_d2 2×2 | 36 095 | 18 492 | 9 417 | 72 % | 94 % (518) |
| lorentz5d_d10 1×1 | 16 289 | 6 069 | 2 751 | 83 % | 100 % (1) |
| grouped3x4_d2 1×1 | 2 569 | 877 | 762 | 60 % | 88 % (2) |
| quantics20_d2 1×1 | 4 439 | 3 823 | 3 049 | 18 % | 30 % (2) |

The one-point calls that remain with the search off come from the pointwise phases (`fill_site_tensors`, `sweep1site`); not attributed further.

## Reproduce

Copy `surface.rs` to `crates/tensor4all-tensorci/examples/batch_surface.rs`, then:

```sh
cargo build --release -p tensor4all-tensorci --example batch_surface
RAYON_NUM_THREADS=1 target/release/examples/batch_surface > results.csv
SURFACE_NOGLOBAL=1 RAYON_NUM_THREADS=1 target/release/examples/batch_surface > results-noglobal.csv
```
