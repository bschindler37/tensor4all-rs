//! Issue #1538 harness: simplett SVD compression vs the treetn chain route.
//!
//! Disposable example (run.py copies it to crates/tensor4all-treetn/examples/ for the build).
//! Usage: issue1538_compress L chi reps  -> CSV rows on stdout (no header).
use std::sync::Arc;
use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tensor4all_core::SvdTruncationPolicy;
use tensor4all_simplett::{
    tensor3_from_data, AbstractTensorTrain, CompressionMethod, CompressionOptions,
    SimpleTensorTrain,
};
use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext, ExecutionContext};
use tensor4all_treetn::{
    tensor_train_to_treetn, treetn_to_tensor_train, TruncationOptions,
};

type Tt = SimpleTensorTrain<f64>;

fn randn(rng: &mut ChaCha8Rng) -> f64 {
    let (u1, u2): (f64, f64) = (1.0 - rng.random::<f64>(), rng.random());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Random train, d = 2, bonds min(2*chi, 2^i, 2^(L-i)); column b of every core is scaled by
/// 10^(-decades b/(D-1)); the scalings of the two sides of a bond compound, so each bond carries a
/// smooth spectrum decaying over roughly 2*decades decades (no gap).
fn make_input(l: usize, chi: usize, seed: u64, decades: f64) -> Tt {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let bond = |i: usize| (2 * chi).min(1usize << i.min(l - i).min(20));
    let cores = (0..l)
        .map(|i| {
            let (a, b) = (bond(i), bond(i + 1));
            let mut data = vec![0.0; a * 2 * b];
            for r in 0..b {
                let scale = 10f64.powf(-decades * r as f64 / (b.max(2) - 1) as f64);
                for s in 0..2 {
                    for p in 0..a {
                        data[p + a * (s + 2 * r)] = randn(&mut rng) * scale;
                    }
                }
            }
            tensor3_from_data(data, a, 2, b).unwrap()
        })
        .collect();
    SimpleTensorTrain::new(cores).unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Simplett,
    SimplettLegacy,
    TreetnPerValueChain,
    TreetnPerValueTruncate,
    TreetnDiscardedTail,
}
const ARMS: [(Arm, &str); 5] = [
    (Arm::Simplett, "simplett_session"),
    (Arm::SimplettLegacy, "simplett_compress_svd"),
    (Arm::TreetnPerValueChain, "treetn_pervalue_chain"),
    (Arm::TreetnPerValueTruncate, "treetn_pervalue_truncate"),
    (Arm::TreetnDiscardedTail, "treetn_tailsum_truncate"),
];

/// One run; returns (output train, t_in, t_compress, t_out) in ms.
fn run_arm(
    arm: Arm,
    input: &Tt,
    tol: f64,
    ctx: &Arc<CpuExecutionContext>,
    ec: &ExecutionContext,
) -> (Tt, f64, f64, f64) {
    match arm {
        Arm::Simplett => {
            let mut tt = input.clone();
            let t = Instant::now();
            ctx.with_concrete_session(|s| tt.compress_svd_with_session(s, tol, None))
                .unwrap()
                .unwrap();
            (tt, 0.0, ms(t), 0.0)
        }
        Arm::SimplettLegacy => {
            let mut tt = input.clone();
            let opts = CompressionOptions {
                method: CompressionMethod::SVD,
                tolerance: tol,
                max_bond_dim: None,
                normalize_error: true,
            };
            let t = Instant::now();
            tt.compress(&opts).unwrap();
            (tt, 0.0, ms(t), 0.0)
        }
        _ => {
            let t = Instant::now();
            let (tn, _sites) = tensor_train_to_treetn(input).unwrap();
            let t_in = ms(t);
            let t = Instant::now();
            let tn = match arm {
                Arm::TreetnPerValueChain => ctx
                    .with_concrete_session(|s| tn.compress_chain_on_session(tol, None, s))
                    .unwrap()
                    .unwrap(),
                Arm::TreetnPerValueTruncate => tn
                    .truncate_in(
                        [0usize],
                        TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(tol)),
                        ec,
                    )
                    .unwrap(),
                _ => tn
                    .truncate_in(
                        [0usize],
                        TruncationOptions::default().with_svd_policy(
                            SvdTruncationPolicy::new(tol * tol)
                                .with_squared_values()
                                .with_discarded_tail_sum(),
                        ),
                        ec,
                    )
                    .unwrap(),
            };
            let t_comp = ms(t);
            let t = Instant::now();
            let out = treetn_to_tensor_train::<f64>(tn).unwrap();
            (out, t_in, t_comp, ms(t))
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (l, chi, reps): (usize, usize, usize) =
        (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    let input = make_input(l, chi, 1538, a.get(4).map_or(2.0, |x| x.parse().unwrap()));
    let ctx = Arc::new(CpuExecutionContext::from_backend(
        CpuBackend::with_threads(1).unwrap(),
    ));
    let ec = ExecutionContext::Cpu(ctx.clone());
    let (full, _) = input.full_tensor().unwrap();
    let norm = full.iter().map(|x| x * x).sum::<f64>().sqrt();

    // Sanity: the conversion round trip alone reproduces the input exactly.
    let (tn, _) = tensor_train_to_treetn(&input).unwrap();
    let back = treetn_to_tensor_train::<f64>(tn).unwrap();
    assert_eq!(back.link_dims(), input.link_dims());
    let (bf, _) = back.full_tensor().unwrap();
    let d = bf.iter().zip(&full).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(d <= 1e-12 * norm, "round trip changed the input: {d}");

    // tolerance grid 1e-2 .. 1e-10 in half decades
    let tols: Vec<f64> = (0..=16).map(|k| 10f64.powf(-2.0 - 0.5 * k as f64)).collect();
    for &tol in &tols {
        let mut ref_links: Option<Vec<usize>> = None;
        let n = ARMS.len();
        let mut samples: Vec<[Vec<f64>; 4]> = (0..n).map(|_| Default::default()).collect();
        let mut last: Vec<Option<Tt>> = (0..n).map(|_| None).collect();
        // Two warm-up rounds, then `reps` timed rounds; arms interleaved round-robin.
        for round in 0..reps + 2 {
            for (k, &(arm, _)) in ARMS.iter().enumerate() {
                let (out, a1, a2, a3) = run_arm(arm, &input, tol, &ctx, &ec);
                if round >= 2 {
                    for (v, x) in samples[k].iter_mut().zip([a1, a2, a3, a1 + a2 + a3]) {
                        v.push(x);
                    }
                }
                last[k] = Some(out);
            }
        }
        for (k, &(arm, name)) in ARMS.iter().enumerate() {
            let out = last[k].take().unwrap();
            let links = out.link_dims();
            if arm == Arm::Simplett {
                ref_links = Some(links.clone());
            }
            if arm == Arm::SimplettLegacy {
                assert_eq!(Some(&links), ref_links.as_ref(), "legacy path ranks differ");
            }
            let (of, _) = out.full_tensor().unwrap();
            let (mut e2, mut emax) = (0.0f64, 0.0f64);
            for (x, y) in of.iter().zip(&full) {
                e2 += (x - y) * (x - y);
                emax = emax.max((x - y).abs());
            }
            let [tin, tc, tout, tot] = std::mem::take(&mut samples[k]);
            println!(
                "{l},{chi},{tol:e},{name},{},{},{:e},{:e},{:.4},{:.4},{:.4},{:.4}",
                links.iter().max().unwrap(),
                links.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(";"),
                e2.sqrt() / norm,
                emax,
                median(tin),
                median(tc),
                median(tout),
                median(tot),
            );
        }
    }
}
