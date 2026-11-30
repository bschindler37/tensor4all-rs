# #1538 after #1557: where the treetn chain arm spends its time now

Same method, buckets, trains and tolerance (1e-4, χ ∈ {2, 8, 32, 128}, L = 16, one thread, Apple M3)
as [profile.md](profile.md), on `bench/1538-compression-small-chi` merged with
`origin/perf/1538-core-permute-strided` (74b0e064, the strided host permutation of #1557). The same
bucket caveats apply (name-based, several points of slack; absolute ms of this profiling run come
from a debug-info build looping one arm and differ somewhat from the timing harness; use the
percentages). Before/after for the first run: [profile.md](profile.md) vs the tables below.

## Tables (% of the arm's own time)

#### chi = 2

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 45 | 16 | 0 |
| GEMM arithmetic | 3 | 2 | 0 |
| contraction setup / permute / copies | 49 | 42 | 24 |
| truncation copies (index_select) | 0 | 2 | 0 |
| DynIndex creation | 0 | 2 | 3 |
| graph + validation bookkeeping | 3 | 37 | 68 |
| other | 0 | 0 | 5 |
| *memo: malloc/free/zeroing, all owners (included above)* | 14 | 46 | 40 |
| *incl.* `host_dense_permuted` (host permute; strided after #1557) | 0 | 6 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 17 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 23 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 5 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 34 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 41 | 0 |
| **ms per call** | 0.205 | 0.607 | 0.108 |
| samples | 3310 | 2590 | 3367 |

#### chi = 8

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 59 | 27 | 0 |
| GEMM arithmetic | 16 | 14 | 0 |
| contraction setup / permute / copies | 24 | 34 | 22 |
| truncation copies (index_select) | 0 | 1 | 0 |
| DynIndex creation | 0 | 2 | 2 |
| graph + validation bookkeeping | 1 | 22 | 55 |
| other | 0 | 0 | 21 |
| *memo: malloc/free/zeroing, all owners (included above)* | 5 | 30 | 34 |
| *incl.* `host_dense_permuted` (host permute; strided after #1557) | 0 | 5 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 19 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 34 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 13 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 33 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 56 | 0 |
| **ms per call** | 0.573 | 0.933 | 0.128 |
| samples | 3371 | 2897 | 3300 |

#### chi = 32

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 48 | 30 | 0 |
| GEMM arithmetic | 37 | 38 | 0 |
| contraction setup / permute / copies | 15 | 25 | 14 |
| truncation copies (index_select) | 0 | 0 | 0 |
| DynIndex creation | 0 | 0 | 1 |
| graph + validation bookkeeping | 0 | 6 | 23 |
| other | 0 | 0 | 62 |
| *memo: malloc/free/zeroing, all owners (included above)* | 3 | 20 | 15 |
| *incl.* `host_dense_permuted` (host permute; strided after #1557) | 0 | 4 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 26 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 42 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 17 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 29 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 62 | 0 |
| **ms per call** | 4.429 | 3.394 | 0.315 |
| samples | 3364 | 3102 | 3190 |

#### chi = 128

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 28 | 17 | 0 |
| GEMM arithmetic | 59 | 63 | 0 |
| contraction setup / permute / copies | 13 | 15 | 14 |
| truncation copies (index_select) | 0 | 0 | 0 |
| DynIndex creation | 0 | 0 | 0 |
| graph + validation bookkeeping | 0 | 4 | 7 |
| other | 0 | 0 | 78 |
| *memo: malloc/free/zeroing, all owners (included above)* | 1 | 9 | 5 |
| *incl.* `host_dense_permuted` (host permute; strided after #1557) | 0 | 5 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 46 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 25 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 8 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 26 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 35 | 0 |
| **ms per call** | 21.649 | 11.043 | 1.049 |
| samples | 3379 | 3118 | 3098 |

## What changed and what is left

- `host_dense_permuted` fell from 17/42/54/59% to 6/5/4/5% of the chain (χ = 2/8/32/128) and the
  allocator share from 53/57/55/56% to 46/30/20/9%. At χ ≥ 32 the chain is now arithmetic-dominated
  (SVD/QR + GEMM 68% at χ=32, 80% at χ=128), as simplett is.
- At χ=128 the chain is 11.0 ms against simplett's 21.6 ms; at χ=32 3.4 vs 4.4 ms.
- Remaining small-χ overhead (χ=2, 8): graph/validation bookkeeping 37% / 22% (`sweep_edge_with`
  frames 41% / 56% inclusive), generic pairwise contraction `contract_session` 34% / 33%
  inclusive, `index_select_on_session` truncation copies 5% / 13% (17% at χ=32), `DynIndex`
  creation ≈ 2%. Allocator time is still 46% at χ=2 and 30% at χ=8, now spread over these fixed
  per-bond steps (layout rebuild, tensor/index construction, labelled contraction) rather than one
  hot loop. In the timing harness the chain compress-only costs ≈ 25 µs per bond at χ=2 against
  ≈ 10 µs for simplett (0.37 ms vs 0.16 ms over 15 bonds).
- Conversions (0.11 / 0.13 / 0.31 / 1.05 ms) are unchanged by #1557 and still graph/index
  construction plus copies; they are not the main contributor.
- `truncate_in` (tail-sum arm) did not get faster in the benchmark: its cost sits elsewhere.
