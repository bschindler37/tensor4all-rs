# #1538 follow-up: where the treetn chain arm spends its time

Profile of `compress_chain_on_session` (per-value) vs simplett's `compress_svd_with_session`, to
attribute the 3.5× (χ=2) … 1.3× (χ=128) gap in [README.md](README.md). Measurement only; Apple M3,
single thread, tol = 1e-4, L = 16, same trains as the main run.

## Method

`profile.rs` (disposable example, built with `--profile release-debug` and run under `nice`) loops
one arm at a fixed χ for 7 s: `simplett`, `chain` (conversion tt→treetn is done in the loop but
outside the timed/profiled region of interest), or `conv` (both conversions). `sample <pid> 4`
(macOS) takes ~4000 1 ms stacks of the main thread; `profile_agg.py` parses the call graph, keeps
the subtree under `compress_chain_on_session` / `compress_chain_cores_mut` / the two bridge
functions, and charges each frame's self time to a bucket by function-name rules (SVD/QR and GEMM
kernels from tenferro/nano-gemm; permute/gather/copy and contraction helpers; `index_select`;
`DynIndex` creation; `chain_layout`, `replace_*`, hashing, `TreeTN`/`sweep_edge_with` glue).
Allocator samples (libsystem_malloc, memset, `__rust_alloc`) are charged to the bucket of the
nearest non-allocator caller; their total is shown as a memo line. "incl." rows are inclusive
shares of named functions (they overlap each other and the buckets). Per-call ms are the plain
loop averages (consistent with the main harness). Buckets are name-based, so "graph + validation"
also catches generic glue frames mentioning `TreeTN`; treat the small shares as ±several points.
Statistical sampling: no error bars; wall-time claims are not re-measured with a fix applied.

## Tables (% of the arm's own time)

#### chi = 2

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 46 | 13 | 0 |
| GEMM arithmetic | 3 | 1 | 0 |
| contraction setup / permute / copies | 48 | 50 | 24 |
| truncation copies (index_select) | 0 | 1 | 0 |
| DynIndex creation | 0 | 1 | 2 |
| graph + validation bookkeeping | 3 | 34 | 68 |
| other | 0 | 0 | 6 |
| *memo: malloc/free/zeroing, all owners (included above)* | 15 | 53 | 41 |
| *incl.* `host_dense_permuted` (element-wise permute, `Vec` per element) | 0 | 17 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 21 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 26 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 4 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 29 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 41 | 0 |
| **ms per call** | 0.156 | 0.410 | 0.101 |
| samples | 3342 | 2757 | 3373 |

#### chi = 8

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 59 | 15 | 0 |
| GEMM arithmetic | 17 | 7 | 0 |
| contraction setup / permute / copies | 23 | 63 | 22 |
| truncation copies (index_select) | 0 | 1 | 0 |
| DynIndex creation | 0 | 1 | 2 |
| graph + validation bookkeeping | 1 | 13 | 57 |
| other | 0 | 0 | 19 |
| *memo: malloc/free/zeroing, all owners (included above)* | 6 | 57 | 35 |
| *incl.* `host_dense_permuted` (element-wise permute, `Vec` per element) | 0 | 42 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 33 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 38 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 10 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 21 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 52 | 0 |
| **ms per call** | 0.574 | 1.282 | 0.226 |
| samples | 3345 | 3107 | 3294 |

#### chi = 32

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 48 | 13 | 0 |
| GEMM arithmetic | 37 | 18 | 0 |
| contraction setup / permute / copies | 15 | 64 | 14 |
| truncation copies (index_select) | 0 | 0 | 0 |
| DynIndex creation | 0 | 0 | 1 |
| graph + validation bookkeeping | 0 | 5 | 23 |
| other | 0 | 0 | 62 |
| *memo: malloc/free/zeroing, all owners (included above)* | 3 | 55 | 16 |
| *incl.* `host_dense_permuted` (element-wise permute, `Vec` per element) | 0 | 54 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 47 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 37 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 7 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 14 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 46 | 0 |
| **ms per call** | 4.542 | 9.421 | 0.323 |
| samples | 3370 | 3272 | 3165 |

#### chi = 128

| % of time | simplett | treetn chain (compress only) | treetn conversions (in+out) |
|---|---|---|---|
| SVD/QR kernels | 27 | 7 | 0 |
| GEMM arithmetic | 60 | 25 | 0 |
| contraction setup / permute / copies | 13 | 64 | 12 |
| truncation copies (index_select) | 0 | 0 | 0 |
| DynIndex creation | 0 | 0 | 0 |
| graph + validation bookkeeping | 0 | 3 | 9 |
| other | 0 | 0 | 79 |
| *memo: malloc/free/zeroing, all owners (included above)* | 1 | 56 | 5 |
| *incl.* `host_dense_permuted` (element-wise permute, `Vec` per element) | 0 | 59 | 0 |
| *incl.* forward QR: `qr_with_on_session` | 0 | 66 | 0 |
| *incl.* backward SVD: `svd_for_factorize_on_session` | 0 | 22 | 0 |
| *incl.* `index_select_on_session` (truncation) | 0 | 4 | 0 |
| *incl.* `contract_pair_on_session` / `contract_session` | 0 | 11 | 0 |
| *incl.* `sweep_edge_with` frames (incl. everything inside) | 0 | 27 | 0 |
| **ms per call** | 21.028 | 23.700 | 0.985 |
| samples | 3366 | 3298 | 3096 |

## Conclusions

**Unexpected, dominant hot spot (not in the hypothesis list):** `IdxTensor::host_dense_permuted`
→ `permute_host_col_major` (crates/tensor4all-core/src/defaults/idx_tensor.rs) permutes element by
element and allocates a `Vec` per element (`source_coordinates`, plus the coordinate vector), so
allocator calls are 53–57% of the chain's time at every χ. It is called once per factorization
(`qr_with_on_session` in the forward QR sweep, `svd_for_factorize_on_session` in the backward
sweep) to bring each local tensor into `[left…, right…]` order. Inclusive share of chain time:
17% (χ=2), 42% (χ=8), 54% (χ=32), 59% (χ=128), most of it under the forward QR (21/33/47/66%).
Back-of-envelope, removing that share would take the chain from 0.41/1.28/9.4/23.7 ms to about
0.34/0.74/4.3/9.7 ms against simplett's 0.16/0.57/4.5/21.0 ms: parity at χ≈32 and about 2× faster
than simplett at χ=128, while a gap of ≈2× would remain at χ=2 (not measured with a fix).

**Hypothesis items**

- Arithmetic: confirmed in the sense of the note. SVD/QR + GEMM is 14% / 22% / 31% / 32% of the
  chain (0.06 / 0.28 / 2.9 / 7.6 ms) versus 49% / 76% / 85% / 87% of simplett (0.08 / 0.44 / 3.9 /
  18 ms): treetn does less arithmetic (QR instead of a full SVD forward), so its overhead, not its
  math, decides the comparison.
- Generic pairwise contraction (`contract_session`): moderate, 29% / 21% / 14% / 11% inclusive
  (this includes its GEMM), shrinking with χ. Matters mostly at χ ≤ 8.
- Truncation copies via `index_select_on_session` (+ new bond index): 4% / 10% / 7% / 4%
  inclusive; small but visible at χ=8. `DynIndex` creation alone is ≤ 1%: negligible.
- Graph/validation bookkeeping (`chain_layout`, `replace_*`, hashing, …): 34% at χ=2 (coarse, with
  its share of allocator time), 13% at χ=8, ≤ 5% from χ=32: a fixed per-call cost that only
  matters for χ ≲ 8, where the whole call is ≲ 1 ms.
- Forward QR through the general canonicalization: confirmed as costly (21–66% inclusive), but the
  cost is the permute inside `qr_with_on_session`, not the QR kernel (7–15% kernel share).
- Conversions (separate `conv` profile; 0.10 / 0.23 / 0.32 / 0.99 ms) are dominated by
  graph/index construction and copies at small χ; they are not what makes the chain route slow.

So the gap has one dominant, χ-growing cause (element-wise permutation with per-element
allocation, in the QR and SVD wrappers) plus a smaller fixed bookkeeping and contraction cost at
χ ≲ 8. A follow-up that wants treetn to replace simplett should first fix the permute (a
strided/blocked copy), then re-run `run.py`.

## Reproduce

```sh
cp docs/experiments/issue-1538/profile.rs crates/tensor4all-treetn/examples/issue1538_profile.rs
RAYON_NUM_THREADS=1 nice -n 15 cargo build --profile release-debug --jobs 2 -p tensor4all-treetn \
  --features simplett-bridge --example issue1538_profile
rm crates/tensor4all-treetn/examples/issue1538_profile.rs
# per arm in {chain, simplett, conv} and chi in {2, 8, 32, 128}:
#   issue1538_profile ARM 16 CHI 7 & sleep 1.5; sample $! 4 -file DIR/s_ARM_CHI.txt
#   (append each run's stdout line to DIR/times.csv)
python3 -I docs/experiments/issue-1538/profile_agg.py DIR
```
