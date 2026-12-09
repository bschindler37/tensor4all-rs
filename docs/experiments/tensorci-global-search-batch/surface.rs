//! Batch surface of `crossinterpolate2_matrix`: size of every source callback call.
//!
//! Built as a temporary example of tensor4all-tensorci. Prints one CSV line per
//! (case, shape, call size) with the number of calls of that size.
//! Cheap synthetic functions; the matrix entry (i, j) is f(x) (1 + i + n j).

use std::cell::RefCell;
use std::collections::BTreeMap;

use tensor4all_core::MultiIndex;
use tensor4all_tensorci::{crossinterpolate2_matrix, MatrixShape, TCI2Options};

struct Case {
    name: &'static str,
    local_dims: Vec<usize>,
    f: fn(&[usize]) -> f64,
}

fn lorentz5d(x: &[usize]) -> f64 {
    let s: f64 = x.iter().map(|&k| (k as f64 / 10.0).powi(2)).sum();
    1.0 / (1.0 + s)
}

fn grouped(b: &[usize], bits: usize) -> f64 {
    let var = |v: usize| -> f64 {
        (0..bits).fold(0.0, |acc, k| acc + b[bits * v + k] as f64 / 2f64.powi(k as i32 + 1))
    };
    let (x, y, z) = (var(0), var(1), var(2));
    (-(x + 2.0 * y + 3.0 * z)).exp() * (1.0 + (5.0 * x * y).cos()) + 1.0 / (1.0 + x + y * z)
}

fn grouped3x4(b: &[usize]) -> f64 {
    grouped(b, 4)
}

fn grouped3x8(b: &[usize]) -> f64 {
    grouped(b, 8)
}

fn quantics20(b: &[usize]) -> f64 {
    let x = b.iter().enumerate().fold(0.0, |acc, (k, &bit)| acc + bit as f64 / 2f64.powi(k as i32 + 1));
    (-3.0 * x).exp() * (40.0 * x).cos() + 1.0 / (1.0 + 10.0 * x * x)
}

fn main() {
    let cases = [
        Case { name: "lorentz5d_d10", local_dims: vec![10; 5], f: lorentz5d },
        Case { name: "grouped3x4_d2", local_dims: vec![2; 12], f: grouped3x4 },
        Case { name: "quantics20_d2", local_dims: vec![2; 20], f: quantics20 },
        Case { name: "grouped3x8_d2", local_dims: vec![2; 24], f: grouped3x8 },
    ];
    println!("impl,case,shape,call_size,calls,rank,sweeps,distinct_points");
    for case in &cases {
        for n in [1usize, 2] {
            let hist: RefCell<BTreeMap<usize, usize>> = RefCell::new(BTreeMap::new());
            // n x n matrix, entry (i, j) = f(x) (1 + i + n j), column-major per point.
            let source = |xs: &[MultiIndex], out: &mut [f64]| {
                *hist.borrow_mut().entry(xs.len()).or_insert(0) += 1;
                for (p, x) in xs.iter().enumerate() {
                    let v = (case.f)(x);
                    for j in 0..n {
                        for i in 0..n {
                            out[p * n * n + i + n * j] = v * (1 + i + n * j) as f64;
                        }
                    }
                }
            };
            // SURFACE_NOGLOBAL=1 switches the global pivot search off (no starts, no global pivots).
            let noglobal = std::env::var("SURFACE_NOGLOBAL").is_ok();
            let mut opts = TCI2Options { tolerance: 1e-8, max_iter: 30, seed: Some(1), ..TCI2Options::default() };
            if noglobal {
                opts.nsearch = 0;
                opts.max_nglobal_pivot = 0;
            }
            let fit = crossinterpolate2_matrix::<f64, _>(
                source,
                MatrixShape { rows: n, cols: n },
                case.local_dims.clone(),
                vec![],
                opts,
            )
            .expect("fit");
            let points = fit.sampling_stats().source_points;
            for (size, calls) in hist.borrow().iter() {
                println!(
                    "rust,{},{}x{},{},{},{},{},{}",
                    case.name, n, n, size, calls, fit.result.tci.rank(), fit.result.errors.len(), points
                );
            }
        }
    }
}
