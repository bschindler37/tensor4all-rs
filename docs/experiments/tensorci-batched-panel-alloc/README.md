# tensorci: per-entry reallocation in the batched branch of `update_pivots`

Measurement only. No library change is proposed on this branch; the ablation patch is applied locally for the measurement and reverted.

**Base:** upstream `main` at `1f84070d`.
**Machine:** Apple M3 only ([host.txt](host.txt), [rustc.txt](rustc.txt)), release build, one thread (`RAYON_NUM_THREADS=1`), f64. x86_64 not measured.

Each arm was run once: one warm-up, then the median of 5 fits. Min and median agree within 1–3 % in every row. These are pilot numbers on a desktop machine, not a controlled campaign.

## What is measured

In the batched branch of `update_pivots` (`crates/tensor4all-tensorci/src/tensorci2.rs`, Full pivoting), every panel entry is built as `i_multi.clone()` and then `extend`ed by the suffix. The clone has capacity for the prefix only, so the `extend` reallocates.

The owned `Vec<usize>` per entry is part of the batch callback contract (#1460: "the batch path must keep independently owned index vectors"). This experiment keeps that contract. The only change it measures is the reallocation.

[`probe.rs`](probe.rs) runs these arms per case (a fifth, `batched_cached`, is described in the matrix section below), with the same function, options and seed (tol 1e-8, `max_iter` 30, seed 1):

| arm | entry point |
|---|---|
| `unbatched` | `crossinterpolate2(f, None, ..)`, the #1468 buffer-reuse branch |
| `batched` | `crossinterpolate2(f, Some(batched), ..)`, where `batched` evaluates `f` per entry |
| `matrix1x1` | `crossinterpolate2_matrix` with shape 1 × 1, the same function |
| `matrix2x2` | `crossinterpolate2_matrix` with shape 2 × 2, entry (i, j) = f(x)·(1 + i + 2j) |

A counting global allocator reports `alloc` and `realloc` calls and the bytes requested during each fit.

The four cases:
- `lorentz5d_d10`: 5 sites of dimension 10;
- `grouped3x4_d2`: 12 binary sites, 3 variables in grouped layout;
- `quantics20_d2`: 20 binary sites;
- `grouped3x8_d2`: 24 binary sites, 3 variables.

The functions are cheap on purpose, so that the solver's own overhead is visible.

[`ablation-with-capacity.patch`](ablation-with-capacity.patch) builds `full_idx` with `Vec::with_capacity(i.len() + j.len())` and `extend_from_slice`. It still allocates one owned vector per entry.

## Results

Full rows: [results.csv](results.csv) (baseline) and [results-with-capacity.csv](results-with-capacity.csv) (ablation). Ranks, sweep counts, final errors and evaluation counts are identical between the two files in every row.

**Reallocations.** Baseline `batched` minus `unbatched` is one extra `alloc` and one extra `realloc` per batched entry. For example, `lorentz5d_d10`: +34 206 allocs and +34 174 reallocs for 34 190 entries. With the patch, the reallocations of every arm drop to the `unbatched` level; the allocations are unchanged.

| case | arm | reallocs base → patch | median ms base → patch |
|---|---|---|---|
| lorentz5d_d10 | unbatched | 7 707 → 7 707 | 4.52 → 4.57 |
| lorentz5d_d10 | batched | 41 881 → 7 691 | 6.97 → 5.85 |
| lorentz5d_d10 | matrix2x2 | 163 114 → 14 070 | 28.6 → 22.9 |
| grouped3x4_d2 | batched | 20 772 → 7 802 | 6.56 → 6.02 |
| grouped3x4_d2 | matrix2x2 | 59 457 → 12 177 | 17.4 → 15.6 |
| quantics20_d2 | batched | 27 064 → 22 378 | 14.8 → 14.5 |
| quantics20_d2 | matrix2x2 | 52 941 → 31 271 | 27.7 → 26.7 |
| grouped3x8_d2 | batched | 134 530 → 49 929 | 49.2 → 46.6 |
| grouped3x8_d2 | matrix2x2 | 416 565 → 69 599 | 165.3 → 149.1 |

The `unbatched` rows changed by about 1 % and serve as the noise reference. The wall-time differences above are one run each. Read them as the size of the effect, 2–20 %, not as precise percentages.

**What the patch does not change.**
- **Allocations remain.** The owned vector per entry stays. After the patch, `batched` is still 1–28 % slower than `unbatched` (`lorentz5d_d10`: 5.85 vs 4.57 ms).
- **The matrix entry's own cost.** `matrix1x1` fits the same function at the same rank as the scalar arms, yet takes 1.3–1.8× the time of `batched`, with or without the patch. That cost is in the matrix entry's request and cache path. It is a separate question, not part of this experiment.

## Matrix entry: request path (second run, `results-t0b.csv`)

The question is what `crossinterpolate2_matrix` costs per request on top of an equivalent cached scalar fit. #1463 asked for this comparison against a cached scalar adapter.

For this run the probe has a fifth arm, `batched_cached`. It is the `batched` arm with a caller-side `MultiIndexCache<f64>` keyed on the site index; only misses evaluate `f`. Same base commit, same machine and settings as above, one run, no ablation patch.

| case | batched | batched_cached | matrix1x1 | matrix1x1 / batched_cached | sweeps (cached / 1x1) |
|---|---|---|---|---|---|
| lorentz5d_d10 | 6.87 | 7.87 | 11.88 | 1.51 | 4 / 4 |
| grouped3x4_d2 | 6.50 | 6.74 | 10.25 | 1.52 | 5 / 6 |
| quantics20_d2 | 14.90 | 14.52 | 19.54 | 1.35 | 4 / 5 |
| grouped3x8_d2 | 48.55 | 51.59 | 66.99 | 1.30 | 7 / 8 |

Times are median ms. The 1 × 1 matrix fit is not the same problem as the scalar fit: it adds two boundary sites of dimension 1, and in three of the four cases it needs one more sweep with a slightly different final error. Per sweep the ratio is 1.1–1.5.

**Profile.** These are macOS `sample` runs of 10 s while one arm loops for 14 s. Raw call graphs are in [`profile/`](profile/), gzipped; summarise them with [`profile_agg.py`](profile_agg.py) and [`profile_breakdown.py`](profile_breakdown.py). Shares are of the main thread's samples.

| | lorentz5d_d10 matrix1x1 | lorentz5d_d10 batched_cached | grouped3x8_d2 matrix2x2 |
|---|---|---|---|
| fits in 14 s | 1 065 | 1 739 | 81 |
| global pivot search (`find_global_pivots`) | 45.6 % | 48.6 % | 47.5 % |
| of which `TTCache::evaluate_many` | 35.4 % | 38.3 % | 41.7 % |
| `update_pivots` | 43.2 % | 45.1 % | 38.4 % |
| matrix request path (`SourceState`) | 28.4 % | — | 20.9 % |
| caller-side cache lookups | — | 7.5 % | — |
| rank-revealing LU (`luci`) | 2.2 % | 2.9 % | 3.3 % |

Inside `SourceState`, by self time:
- the function itself: 38–46 %;
- `MultiIndexCache` get/insert: 14–21 %;
- hashing, mostly the per-call `FxHashMap<&[usize], usize>` deduplication: 9–15 %;
- malloc/free: 11–28 %;
- `Arc` handling: 1–5 %.

In the 1 × 1 lorentz case this is about 3.7 ms per fit for 50 915 entry requests, roughly 70 ns per request.

Inside `TTCache::evaluate_many`, malloc, free and `Vec` collection are 52–67 % of the self time below it, in every arm. That cost belongs to the global search, not to the matrix entry. Its batched miss path is the subject of #627.

These are synthetic, small fits, which overweight the global search: in the downstream profile it was 0–6 % of ordinary fits and 16–46 % of fused fits.

## Matrix entry: where the gap is, and three internal variants (`results-t0b-*.csv`)

**Same chain, cached adapter.** The run in `results-t0b-chain.csv` adds a sixth arm, `batched_cached_chain`. It is a scalar `crossinterpolate2` on the `L + 2` chain `[1, d.., 1]`, with a caller-side `MultiIndexCache` keyed on the physical point: #1463's adapter B, but with the core cache instead of a `HashMap<Vec<usize>>`. It reproduces the 1 × 1 matrix fit exactly, with the same sweeps, final errors and evaluations. The gap to the scalar fit therefore splits into two parts:

| case | cached scalar | cached, `L + 2` chain | matrix 1 × 1 | chain | matrix over chain adapter |
|---|---|---|---|---|---|
| lorentz5d_d10 | 7.80 | 9.65 | 11.97 | +24 % | +24 % |
| grouped3x4_d2 | 6.75 | 8.88 | 10.26 | +32 % | +16 % |
| quantics20_d2 | 14.73 | 18.62 | 19.78 | +26 % | +6 % |
| grouped3x8_d2 | 52.66 | 54.90 | 63.96 | +4 % | +17 % |

Times are median ms, one run.

**Three internal variants of `SourceState::entries`.** Each was applied locally, measured, and reverted. In all three, ranks, sweeps, final errors, evaluations and entry requests are identical to the baseline in every row.

| variant | patch | results | matrix arms | unchanged arms (noise) |
|---|---|---|---|---|
| multi-request calls through `MultiIndexCache::evaluate_batched` (integer-key dedup) | [ablation-t0b-evaluate-batched.patch](ablation-t0b-evaluate-batched.patch) | [csv](results-t0b-evaluate-batched.csv) | 0.93–1.03 | 0.98–1.12 |
| one lookup per request, a hit read at once, only misses deduplicated | [ablation-t0b-direct-lookup.patch](ablation-t0b-direct-lookup.patch) | [csv](results-t0b-direct-lookup.csv) | 0.93–1.01 | 0.98–1.03 |
| **blocks in one contiguous arena, the cache maps a point to its offset (no `Arc` per point)** | [ablation-t0b-arena.patch](ablation-t0b-arena.patch) | [csv](results-t0b-arena.csv) | **0.89–0.98** | 0.98–1.00 |

Ratios are new / baseline median. The first two are compared with `results-t0b.csv`, the arena variant with `results-t0b-chain.csv`. The direct-lookup patch was built on top of the first variant and still carries its unused `flat` buffer, which causes a compiler warning but has no effect.

With one run per arm, the first two variants show no gain beyond the noise. Effects below about 10 % cannot be excluded for them.

The arena variant was measured in a quiet run, with a noise floor of about 2 %. It improves every matrix arm:
- 1 × 1 lorentz: 11.97 → 10.61 ms;
- 2 × 2, 24 binary sites: 165.8 → 146.8 ms.

That is about half of the matrix entry's gap to the chain adapter. Per hit, the baseline clones and drops an `Arc<[T]>` and follows its pointer; the arena reads at an offset.

**Open point of the arena variant.** The patch ignores the cache's retained-byte limit. `MultiIndexCache` evicts entries at the limit, and an evicted offset would leave its block in the arena. A real change needs the arena's own byte bound, for example append-only admission within the same budget, with blocks over the limit kept only for the current call. It also needs retained-byte accounting that covers the arena.

## Downstream context (not reproducible without the downstream crates)

[`downstream/`](downstream/) holds a phase profile of `crossinterpolate2_matrix` fits from a downstream integrator. The fits are complex-valued, with blocks of 2 × 2 to 4 × 4, D = 3 and tol 1e-8. The profile was taken with an instrumented copy of tensorci at `e66705d` ([instrumentation-e66705d.patch](downstream/instrumentation-e66705d.patch)), single-threaded.

There, panel assembly took 13–53 % of the wall time of self-energy fits (1–29 % in expectation fits). This covers building the index vectors, dropping them, and the panel matrix; the instrumentation adds roughly 10 %. Shares by class are in [range-table.md](downstream/range-table.md), in the "serial shares" column; per-unit rows are in [phase-shares-serial.txt](downstream/phase-shares-serial.txt), where category C is panel assembly.

These numbers motivated this experiment. The reproducible evidence is the probe above.

## Reproduce

```sh
RAYON_NUM_THREADS=1 python3 docs/experiments/tensorci-batched-panel-alloc/run.py
```

`run.py` builds `probe.rs` as a temporary example of `tensor4all-tensorci` with one build job, runs it, and writes `results.csv`, `host.txt` and `rustc.txt`. The ablation commands are in its docstring.

Profile one arm (macOS; the profile build used `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`):

```sh
RAYON_NUM_THREADS=1 target/release/examples/t0a_probe loop lorentz5d_d10 matrix1x1 14 &
sleep 2; sample $! 10 -mayDie -file lorentz5d_d10-matrix1x1.sample.txt
python3 docs/experiments/tensorci-batched-panel-alloc/profile_agg.py lorentz5d_d10-matrix1x1.sample.txt find_global_pivots evaluate_many SourceState
```
