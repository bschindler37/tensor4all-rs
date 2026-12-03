//! Allocation probe: `crossinterpolate2` with and without a batched callback.
//!
//! Measurement only. Built by `run.py` as a disposable example of `tensor4all-tensorci`.
//! Arms per case (same function, same options, same seed):
//! - `unbatched`: `crossinterpolate2(f, None, ..)`;
//! - `batched`:   `crossinterpolate2(f, Some(batched), ..)`, where `batched` evaluates `f` per entry;
//! - `batched_cached`: as `batched`, but the callback answers from a caller-side
//!   `MultiIndexCache<f64>` keyed on the site index and evaluates only misses (the "cached scalar
//!   adapter" baseline of #1463; `evaluations` then counts distinct points);
//! - `batched_cached_chain`: as `batched_cached`, but on the `L + 2` chain `[1, d.., 1]` that
//!   `crossinterpolate2_matrix` uses for a 1 x 1 matrix, with the cache keyed on the physical point
//!   (the boundary sites are stripped); the adapter "B" of #1463 with a `MultiIndexCache`;
//! - `matrix1x1`: `crossinterpolate2_matrix` with shape 1 x 1 and the same function: the same
//!   interpolant as the scalar arms (two extra boundary sites of dimension 1), so the difference
//!   to `batched` is the cost of the matrix entry's request/cache path;
//! - `matrix2x2`: shape 2 x 2, entry (i, j) = f(x) (1 + i + 2 j).
//! Output: one CSV line per (case, arm) on stdout.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use std::cell::RefCell;

use tensor4all_core::{MultiIndex, MultiIndexCache};
use tensor4all_tensorci::{crossinterpolate2, crossinterpolate2_matrix, MatrixShape, TCI2Options};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        REALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(n as u64, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counters() -> (u64, u64, u64) {
    (ALLOCS.load(Relaxed), REALLOCS.load(Relaxed), BYTES.load(Relaxed))
}

struct Case {
    name: &'static str,
    local_dims: Vec<usize>,
    f: fn(&[usize]) -> f64,
}

/// 5 sites of dimension 10: 1 / (1 + sum x_i^2) on x_i in [0, 1).
fn lorentz5d(x: &[usize]) -> f64 {
    let s: f64 = x.iter().map(|&k| (k as f64 / 10.0).powi(2)).sum();
    1.0 / (1.0 + s)
}

/// 3 variables x 4 bits, grouped layout (12 sites of dimension 2); x, y, z in [0, 1).
fn grouped3x4(b: &[usize]) -> f64 {
    let var = |v: usize| -> f64 {
        (0..4).fold(0.0, |acc, k| acc + b[4 * v + k] as f64 / f64::from(2u32.pow(k as u32 + 1)))
    };
    let (x, y, z) = (var(0), var(1), var(2));
    (-(x + 2.0 * y + 3.0 * z)).exp() * (1.0 + (5.0 * x * y).cos()) + 1.0 / (1.0 + x + y * z)
}

/// 3 variables x 8 bits, grouped layout (24 sites of dimension 2); same function as `grouped3x4`.
fn grouped3x8(b: &[usize]) -> f64 {
    let var = |v: usize| -> f64 {
        (0..8).fold(0.0, |acc, k| acc + b[8 * v + k] as f64 / f64::from(2u32.pow(k as u32 + 1)))
    };
    let (x, y, z) = (var(0), var(1), var(2));
    (-(x + 2.0 * y + 3.0 * z)).exp() * (1.0 + (5.0 * x * y).cos()) + 1.0 / (1.0 + x + y * z)
}

/// 20 sites of dimension 2, one variable in [0, 1).
fn quantics20(b: &[usize]) -> f64 {
    let x = b.iter().enumerate().fold(0.0, |acc, (k, &bit)| acc + bit as f64 / 2f64.powi(k as i32 + 1));
    (-3.0 * x).exp() * (40.0 * x).cos() + 1.0 / (1.0 + 10.0 * x * x)
}

struct Row {
    allocs: u64,
    reallocs: u64,
    bytes: u64,
    ms: f64,
    rank: usize,
    sweeps: usize,
    last_error: f64,
    evaluations: usize,
    batched_entries: usize,
    batched_calls: usize,
    entry_requests: usize,
}

fn options() -> TCI2Options {
    TCI2Options { tolerance: 1e-8, max_iter: 30, seed: Some(1), ..TCI2Options::default() }
}

fn run_scalar_cached(case: &Case, chain: bool) -> Row {
    let evals = Cell::new(0usize);
    let bcalls = Cell::new(0usize);
    let bentries = Cell::new(0usize);
    let (a0, r0, b0) = counters();
    let t = Instant::now();
    let cache = RefCell::new(MultiIndexCache::<f64>::new(&case.local_dims).expect("cache key"));
    let n = case.local_dims.len();
    let lookup = |full: &MultiIndex| -> f64 {
        // On the chain, strip the two boundary sites of dimension 1 (the matrix entry's layout).
        let x: &[usize] = if chain { &full[1..=n] } else { full };
        let mut c = cache.borrow_mut();
        match c.get(x).expect("in range") {
            Some(v) => v,
            None => {
                evals.set(evals.get() + 1);
                let v = (case.f)(x);
                c.insert(x, v).expect("in range");
                v
            }
        }
    };
    let f = |x: &MultiIndex| lookup(x);
    let fb = |xs: &[MultiIndex]| -> Vec<f64> {
        bcalls.set(bcalls.get() + 1);
        bentries.set(bentries.get() + xs.len());
        xs.iter().map(&lookup).collect()
    };
    let dims: Vec<usize> = if chain {
        std::iter::once(1).chain(case.local_dims.iter().copied()).chain(std::iter::once(1)).collect()
    } else {
        case.local_dims.clone()
    };
    let pivot = vec![vec![0; dims.len()]];
    let res = crossinterpolate2(f, Some(fb), dims, pivot, options()).expect("fit");
    drop(cache);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (a1, r1, b1) = counters();
    Row {
        allocs: a1 - a0,
        reallocs: r1 - r0,
        bytes: b1 - b0,
        ms,
        rank: res.tci.rank(),
        sweeps: res.errors.len(),
        last_error: res.errors.last().copied().unwrap_or(f64::NAN),
        evaluations: evals.get(),
        batched_entries: bentries.get(),
        batched_calls: bcalls.get(),
        entry_requests: 0,
    }
}

fn run_scalar(case: &Case, batched: bool) -> Row {
    let evals = Cell::new(0usize);
    let bcalls = Cell::new(0usize);
    let bentries = Cell::new(0usize);
    let f = |x: &MultiIndex| {
        evals.set(evals.get() + 1);
        (case.f)(x)
    };
    let fb = |xs: &[MultiIndex]| -> Vec<f64> {
        bcalls.set(bcalls.get() + 1);
        bentries.set(bentries.get() + xs.len());
        evals.set(evals.get() + xs.len());
        xs.iter().map(|x| (case.f)(x)).collect()
    };
    let pivot = vec![vec![0; case.local_dims.len()]];
    let (a0, r0, b0) = counters();
    let t = Instant::now();
    let res = if batched {
        crossinterpolate2(f, Some(fb), case.local_dims.clone(), pivot, options())
    } else {
        crossinterpolate2(f, None::<fn(&[MultiIndex]) -> Vec<f64>>, case.local_dims.clone(), pivot, options())
    }
    .expect("fit");
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (a1, r1, b1) = counters();
    Row {
        allocs: a1 - a0,
        reallocs: r1 - r0,
        bytes: b1 - b0,
        ms,
        rank: res.tci.rank(),
        sweeps: res.errors.len(),
        last_error: res.errors.last().copied().unwrap_or(f64::NAN),
        evaluations: evals.get(),
        batched_entries: bentries.get(),
        batched_calls: bcalls.get(),
        entry_requests: 0,
    }
}

fn run_matrix(case: &Case, n: usize) -> Row {
    let evals = Cell::new(0usize);
    let bcalls = Cell::new(0usize);
    let bentries = Cell::new(0usize);
    // n x n matrix, entry (i, j) = f(x) * (1 + i + n j), column-major per point.
    let source = |xs: &[MultiIndex], out: &mut [f64]| {
        bcalls.set(bcalls.get() + 1);
        bentries.set(bentries.get() + xs.len());
        evals.set(evals.get() + xs.len());
        for (p, x) in xs.iter().enumerate() {
            let v = (case.f)(x);
            for j in 0..n {
                for i in 0..n {
                    out[p * n * n + i + n * j] = v * (1 + i + n * j) as f64;
                }
            }
        }
    };
    let (a0, r0, b0) = counters();
    let t = Instant::now();
    let res = crossinterpolate2_matrix::<f64, _>(
        source,
        MatrixShape { rows: n, cols: n },
        case.local_dims.clone(),
        vec![],
        options(),
    )
    .expect("matrix fit");
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (a1, r1, b1) = counters();
    Row {
        allocs: a1 - a0,
        reallocs: r1 - r0,
        bytes: b1 - b0,
        ms,
        rank: res.result.tci.rank(),
        sweeps: res.result.errors.len(),
        last_error: res.result.errors.last().copied().unwrap_or(f64::NAN),
        evaluations: evals.get(),
        batched_entries: bentries.get(),
        batched_calls: bcalls.get(),
        entry_requests: res.sampling_stats().entry_requests,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cases = [
        Case { name: "lorentz5d_d10", local_dims: vec![10; 5], f: lorentz5d },
        Case { name: "grouped3x4_d2", local_dims: vec![2; 12], f: grouped3x4 },
        Case { name: "quantics20_d2", local_dims: vec![2; 20], f: quantics20 },
        Case { name: "grouped3x8_d2", local_dims: vec![2; 24], f: grouped3x8 },
    ];
    // Profiling mode: `probe loop <case> <arm> <seconds>` repeats one fit for the given time.
    if args.get(1).map(String::as_str) == Some("loop") {
        let case = cases.iter().find(|c| c.name == args[2]).expect("case");
        let secs: f64 = args[4].parse().expect("seconds");
        let t = Instant::now();
        let mut fits = 0usize;
        while t.elapsed().as_secs_f64() < secs {
            let _ = match args[3].as_str() {
                "unbatched" => run_scalar(case, false),
                "batched" => run_scalar(case, true),
                "batched_cached" => run_scalar_cached(case, false),
                "batched_cached_chain" => run_scalar_cached(case, true),
                "matrix1x1" => run_matrix(case, 1),
                _ => run_matrix(case, 2),
            };
            fits += 1;
        }
        eprintln!("{fits} fits");
        return;
    }
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
    println!("case,arm,allocs,reallocs,alloc_bytes,median_ms,min_ms,rank,sweeps,last_error,evaluations,batched_calls,batched_entries,entry_requests");
    for case in &cases {
        for arm in ["unbatched", "batched", "batched_cached", "batched_cached_chain", "matrix1x1", "matrix2x2"] {
            let run = || match arm {
                "unbatched" => run_scalar(case, false),
                "batched" => run_scalar(case, true),
                "batched_cached" => run_scalar_cached(case, false),
                "batched_cached_chain" => run_scalar_cached(case, true),
                "matrix1x1" => run_matrix(case, 1),
                _ => run_matrix(case, 2),
            };
            let _warm = run();
            let mut rows: Vec<Row> = (0..reps).map(|_| run()).collect();
            // Counts must be identical across repetitions (deterministic seed).
            assert!(rows.iter().all(|r| r.allocs == rows[0].allocs && r.rank == rows[0].rank));
            let mut t: Vec<f64> = rows.iter().map(|r| r.ms).collect();
            t.sort_by(f64::total_cmp);
            let r = rows.swap_remove(0);
            println!(
                "{},{},{},{},{},{:.3},{:.3},{},{},{:.3e},{},{},{},{}",
                case.name, arm, r.allocs, r.reallocs, r.bytes, t[t.len() / 2], t[0], r.rank, r.sweeps,
                r.last_error, r.evaluations, r.batched_calls, r.batched_entries, r.entry_requests
            );
        }
    }
}
