# #1538 pilot: simplett SVD compression vs the treetn chain route

Measurement only (no library change). Question from the maintainer: does
`SimpleTensorTrain::compress_svd_with_session` keep an advantage over treetn's
compression at small χ, so that it should be kept instead of retired?
Apple M3 only ([host.txt](host.txt), [rustc.txt](rustc.txt)); x86 was not available
and is not measured. Everything is f64, release, one thread
(`RAYON/OPENBLAS/VECLIB_NUM_THREADS=1`, `CpuBackend::with_threads(1)`), one case at a time.

## Arms (same input train per case, same `CpuExecutionContext`)

| arm | route | rule |
|---|---|---|
| `simplett_session` | `compress_svd_with_session(session, tol, None)` | per value, relative to the bond's largest σ (`σ ≥ tol·σ_max`) |
| `simplett_compress_svd` | `compress` with `CompressionMethod::SVD`, no session | same; ranks asserted identical, time within ±3% of the session variant, so not reported further |
| `treetn_pervalue_chain` | `tensor_train_to_treetn` → `compress_chain_on_session(tol, None, session)` → `treetn_to_tensor_train` | per value, relative (hard-coded there) |
| `treetn_pervalue_truncate` | same conversions → `truncate_in([0], SvdTruncationPolicy::new(tol), ctx)` | `PerValue` + `Value`, relative |
| `treetn_tailsum_truncate` | same conversions → `truncate_in([0], policy, ctx)` | `DiscardedTailSum` + `SquaredValue`, relative, threshold `tol²` |

Route choice: `compress_chain_on_session` is the explicit-session chain path but takes only a
scalar tolerance (per-value, relative); `DiscardedTailSum` is reachable only through
`truncate_in` (and `truncate_in` adopts the tree into the context on every call, which is part of
its compress-only time). So per-value is measured on both, tail-sum on `truncate_in` only. The
chain route sweeps like simplett (QR towards the last site, SVD back); `truncate_in` sweeps in
another order. `tol²` for the tail-sum arm only moves its points along its own error curve; ranks
are compared at equal *achieved* error below.

## Inputs

`L = 16` sites, d = 2, one random train per χ (fixed seed 1538, ChaCha8). Bond dimension of the
input is `min(2χ, 2^i, 2^(L−i))`, i.e. padded to 2χ so truncation to ≈χ is possible; χ ∈
{2, 4, 8, 16, 32, 64, 128} (the middle bond is capped at 2^8 = 256, which is why L = 16).
Entries are Gaussian; column `b` of every core is scaled by `10^(−2b/(D−1))`, so every bond has a
smooth decaying spectrum (no gap, which would make both rules cut identically). Tolerances: 17
values, 1e-2 … 1e-10 in half decades. Input identity: all arms clone/convert the same train; the
tt → treetn → tt round trip alone is asserted to reproduce it to 1e-12 (relative).
Caveat: from χ = 64 on the *output* ranks plateau (≈ 40–60 at mid tolerances, up to ≈ 100 at 1e-9),
because the decay compounds along the chain; for χ ≥ 64 the sweep mostly measures larger SVD
inputs, not larger kept ranks.

## Metrics

(a) Wall time: median of 21 timed rounds (11 for χ ≥ 64) after 2 warm-up rounds; arms are
interleaved round-robin inside each round. Clone of the input is excluded; for treetn,
`in`/`compress`/`out` are timed separately and `total` is their per-round sum.
(b) Ranks: max bond and all link dims per tolerance. For *ranks at equal error* the table gives,
per arm and target error, the smallest max bond (sum of links in parentheses) among all tolerances
whose achieved error is ≤ target (no interpolation; ranks are steps).
(c) Error, identical for all arms: `‖F−F̃‖_F/‖F‖_F` from dense `full_tensor()` of input and output
(max-abs error also in the csv). No inner-product estimates.

## Results ([results.csv](results.csv), all tables in [summary.md](summary.md))

Time in ms at tol = 1e-4; ratio > 1 means simplett is faster.

| χ | simplett | chain in | chain compress | chain out | chain total | chain/simplett | truncate pv total | tail-sum total | tail-sum/simplett |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.150 | 0.087 | 0.394 | 0.046 | 0.528 | 3.53 | 1.910 | 1.895 | 12.7 |
| 4 | 0.242 | 0.095 | 0.595 | 0.056 | 0.745 | 3.08 | 2.092 | 2.089 | 8.65 |
| 8 | 0.540 | 0.116 | 1.167 | 0.096 | 1.382 | 2.56 | 2.481 | 2.471 | 4.57 |
| 16 | 1.400 | 0.179 | 2.686 | 0.156 | 3.022 | 2.16 | 3.395 | 3.386 | 2.42 |
| 32 | 4.079 | 0.349 | 6.793 | 0.253 | 7.398 | 1.81 | 5.657 | 5.648 | 1.38 |
| 64 | 10.749 | 0.767 | 15.082 | 0.307 | 16.158 | 1.50 | 9.422 | 9.394 | 0.87 |
| 128 | 20.071 | 1.175 | 23.942 | 0.312 | 25.451 | 1.27 | 13.532 | 13.195 | 0.66 |

Median over all 17 tolerances (summary.md) gives the same picture: chain/simplett 3.47 (χ=2) →
1.33 (χ=128); chain compress-only 2.57 → 1.25; `truncate_in`/simplett 12.1 → 0.77, crossing 1 at
χ ≈ 64. Conversion (in + out) is 26% of the chain total at χ=2, 17% at χ=8, 6% at χ=128.

Ranks at equal error (max bond; links sum in parentheses), χ = 8, 32, 128:

| χ | target | simplett | treetn per-value | treetn tail-sum |
|---|---|---|---|---|
| 8 | 1e-3 | 14 (114) | 14 (114) | 13 (113) |
| 8 | 1e-7 | 16 (163) | 16 (163) | 16 (164) |
| 32 | 1e-3 | 35 (194) | 35 (194) | 34 (187) |
| 32 | 1e-7 | 63 (360) | 63 (360) | 63 (356) |
| 128 | 1e-3 | 40 (198) | 40 (198) | 40 (195) |
| 128 | 1e-9 | 104 (448) | 104 (448) | 103 (444) |

Per-value rules agree: the chain route reproduces simplett's link dims and error in 119/119
cases (errors equal up to rounding). `truncate_in` per-value differs by one in a single bond
in 7/119 cases (sweep order, not rule). Tail-sum differs from per-value in 79/119 cases but only
by ±1–2 on a bond and ≲3% in the link sum, in either direction, so there is no systematic rank
gain at equal error on these spectra.

## Conclusion

- simplett is faster than the like-for-like treetn per-value route (`compress_chain_on_session`)
  at every measured χ ≤ 128, by 3.5× (χ=2) to 1.3× (χ=128), and already by 2.6× to 1.25× on
  compress-only time. Conversion overhead is real (up to ~25% at χ ≤ 4) but does not decide it:
  the treetn compression itself is slower.
- Against `truncate_in`, the only route that supports `DiscardedTailSum`, simplett wins by ≈12×
  (χ=2) to ≈2.4× (χ=16) and ≈1.4× (χ=32), ties around χ=64, and loses (0.77×) at χ=128. Part of
  the gap at small χ is fixed per-call cost of `truncate_in` (context adoption, generic
  tree sweep): ≈1.8 ms at χ=2.
- So by the maintainer's criterion simplett shows a win at small χ (≲ 32 on this machine and
  these trains), and treetn is not faster anywhere below χ ≈ 64. It is a speed argument only;
  ranks at equal error are the same.

## Limits

Synthetic random trains with smooth decay, d = 2, L = 16, one machine (Apple M3), x86 not
measured, single thread, f64 only (no Complex64). Sub-millisecond timings at χ ≤ 4 are within a
few percent run to run. Ranks plateau for χ ≥ 64 (see Inputs).

## What a follow-up would need

treetn truncation (`truncate*`, `compress_chain_on_session`) must return the discarded weight
(the retitled #1538); `compress_chain_on_session` would need to take an `SvdTruncationPolicy`
to serve the tail-sum rule on the fast chain path. Then either simplett's compression is wired
through that route (keeping its small-χ speed) or it is retired and small χ pays the numbers above.
Nothing is implemented here.

## Reproduce

```sh
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  nice -n 15 python3 docs/experiments/issue-1538/run.py   # commit first; builds, runs (a few minutes), rebuilds summary.md
```

Unlike issue-1513 (which builds `git archive` snapshots of three revisions with their own target
dirs), only HEAD is measured, so `run.py` copies `compress.rs` into
`crates/tensor4all-treetn/examples/` for the build with the shared `CARGO_TARGET_DIR` and
removes it again; the binary goes to `target/issue-1538/`, which is deleted afterwards.

See [profile.md](profile.md) for where the chain arm spends its time (dominated by an element-wise host permutation in the QR/SVD wrappers).
