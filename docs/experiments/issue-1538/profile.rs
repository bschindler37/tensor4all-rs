#![allow(unused_imports, dead_code)]
//! Issue #1538 profiling driver: loops one arm at a fixed (chi, tol) so `sample` can attribute it.
//!
//! Disposable example (run.py copies it to crates/tensor4all-treetn/examples/ for the build).
//! Usage: issue1538_profile ARM L chi seconds   (ARM = chain | conv | simplett)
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


fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arm = a[1].clone();
    let (l, chi, secs): (usize, usize, f64) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let tol = 1e-4;
    let input = make_input(l, chi, 1538, 2.0);
    let ctx = Arc::new(CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap()));
    let (mut n, mut acc) = (0usize, 0.0f64);
    let start = Instant::now();
    eprintln!("pid {} start", std::process::id());
    while start.elapsed().as_secs_f64() < secs {
        match arm.as_str() {
            "simplett" => {
                let mut tt = input.clone();
                let t = Instant::now();
                ctx.with_concrete_session(|s| tt.compress_svd_with_session(s, tol, None)).unwrap().unwrap();
                acc += ms(t);
            }
            "chain" => {
                let (tn, _s) = tensor_train_to_treetn(&input).unwrap();
                let t = Instant::now();
                let tn = ctx.with_concrete_session(|s| tn.compress_chain_on_session(tol, None, s)).unwrap().unwrap();
                acc += ms(t);
                drop(tn);
            }
            _ => {
                let t = Instant::now();
                let (tn, _s) = tensor_train_to_treetn(&input).unwrap();
                let back = treetn_to_tensor_train::<f64>(tn).unwrap();
                acc += ms(t);
                drop(back);
            }
        }
        n += 1;
    }
    println!("{arm},{chi},{n},{:.4}", acc / n as f64);
}
