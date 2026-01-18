//! Multi-Backend Benchmark for ULA (Ultra Linear Algebra)
//!
//! Run with:
//!   cargo run --example benchmark --release               # Faer only
//!   cargo run --example benchmark --release --features mkl    # Faer + MKL
//!   cargo run --example benchmark --release --features cuda   # Faer + CUDA
//!   cargo run --example benchmark --release --features mkl,cuda  # All backends

use ula::{available_backends, Backend, BackendDispatcher, matmul, random_matrix};
use std::time::Instant;

const WARMUP: usize = 2;
const RUNS: usize = 5;

fn main() {
    println!("{}", "=".repeat(70));
    println!("ULA Multi-Backend Benchmark");
    println!("{}", "=".repeat(70));
    println!();

    // Show available backends
    print_available_backends();

    // Matrix multiplication benchmark
    println!("\n{}", "=".repeat(70));
    println!("Matrix Multiplication Benchmark");
    println!("{}", "=".repeat(70));

    let sizes = [500, 1000, 2000, 4000];
    for &n in &sizes {
        run_matmul_benchmark(n);
    }

    // QR decomposition benchmark
    println!("\n{}", "=".repeat(70));
    println!("QR Decomposition Benchmark");
    println!("{}", "=".repeat(70));

    let qr_sizes = [500, 1000, 2000];
    for &n in &qr_sizes {
        run_qr_benchmark(n);
    }

    // SVD benchmark
    println!("\n{}", "=".repeat(70));
    println!("SVD Benchmark");
    println!("{}", "=".repeat(70));

    let svd_sizes = [200, 500, 1000];
    for &n in &svd_sizes {
        run_svd_benchmark(n);
    }

    // Pseudo-inverse benchmark
    println!("\n{}", "=".repeat(70));
    println!("Pseudo-Inverse (Moore-Penrose) Benchmark");
    println!("{}", "=".repeat(70));

    let pinv_sizes = [200, 500, 1000, 2000];
    for &n in &pinv_sizes {
        run_pinv_benchmark(n);
    }

    // Linear regression benchmark
    println!("\n{}", "=".repeat(70));
    println!("Linear Regression Benchmark");
    println!("{}", "=".repeat(70));

    let lr_configs = [
        (1000, 10),
        (10000, 50),
        (100000, 100),
    ];
    for &(n, p) in &lr_configs {
        run_linear_regression_benchmark(n, p);
    }

    println!("\n{}", "=".repeat(70));
}

fn print_available_backends() {
    let mask = available_backends();

    println!("Available Backends:");

    if mask & (1 << Backend::Faer as u32) != 0 {
        println!("  - Faer (Pure Rust) ✓");
    }

    if mask & (1 << Backend::Mkl as u32) != 0 {
        println!("  - Intel MKL ✓");
    } else {
        #[cfg(feature = "mkl")]
        println!("  - Intel MKL (feature enabled but not available)");
        #[cfg(not(feature = "mkl"))]
        println!("  - Intel MKL (not compiled, use --features mkl)");
    }

    if mask & (1 << Backend::Cuda as u32) != 0 {
        println!("  - NVIDIA CUDA ✓");
    } else {
        #[cfg(feature = "cuda")]
        println!("  - NVIDIA CUDA (feature enabled but not available)");
        #[cfg(not(feature = "cuda"))]
        println!("  - NVIDIA CUDA (not compiled, use --features cuda)");
    }
}

fn get_available_backends_list() -> Vec<Backend> {
    let mask = available_backends();
    let mut backends = Vec::new();

    if mask & (1 << Backend::Faer as u32) != 0 {
        backends.push(Backend::Faer);
    }
    if mask & (1 << Backend::Mkl as u32) != 0 {
        backends.push(Backend::Mkl);
    }
    if mask & (1 << Backend::Cuda as u32) != 0 {
        backends.push(Backend::Cuda);
    }

    backends
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Auto => "Auto",
        Backend::Faer => "Faer",
        Backend::Mkl => "MKL",
        Backend::Cuda => "CUDA",
    }
}

fn run_matmul_benchmark(n: usize) {
    println!("\nMatrix size: {}x{}", n, n);
    println!("{}", "-".repeat(60));

    // Create random matrices
    let a = random_matrix(n, n, 42);
    let b = random_matrix(n, n, 123);

    let backends = get_available_backends_list();

    println!("{:<15} {:>12} {:>12} {:>10}", "Backend", "Avg Time", "GFLOPS", "Speedup");
    println!("{}", "-".repeat(52));

    let mut baseline_time = 0.0;

    for &backend in &backends {
        let result = run_matmul_with_backend(n, &a, &b, backend);

        match result {
            Ok((avg_ms, gflops)) => {
                if backend == Backend::Faer {
                    baseline_time = avg_ms;
                }

                let speedup = if baseline_time > 0.0 && backend != Backend::Faer {
                    format!("{:.2}x", baseline_time / avg_ms)
                } else {
                    "1.00x".to_string()
                };

                println!(
                    "{:<15} {:>10.2} ms {:>10.2} {:>10}",
                    backend_name(backend),
                    avg_ms,
                    gflops,
                    speedup
                );
            }
            Err(e) => {
                println!("{:<15} Error: {}", backend_name(backend), e);
            }
        }
    }

    // Also show pure faer result for comparison
    let pure_faer_result = run_pure_faer_matmul(n, &a, &b);
    if let Ok((avg_ms, gflops)) = pure_faer_result {
        let speedup = if baseline_time > 0.0 {
            format!("{:.2}x", baseline_time / avg_ms)
        } else {
            "1.00x".to_string()
        };
        println!(
            "{:<15} {:>10.2} ms {:>10.2} {:>10}",
            "Pure Faer",
            avg_ms,
            gflops,
            speedup
        );
    }
}

fn run_matmul_with_backend(
    n: usize,
    a: &faer::Mat<f64>,
    b: &faer::Mat<f64>,
    backend: Backend,
) -> Result<(f64, f64), String> {
    let dispatcher = BackendDispatcher::new(backend)
        .map_err(|e| format!("{}", e))?;

    // Convert to column-major arrays
    let mut a_data = vec![0.0; n * n];
    let mut b_data = vec![0.0; n * n];
    let mut c_data = vec![0.0; n * n];

    for j in 0..n {
        for i in 0..n {
            a_data[i + j * n] = a[(i, j)];
            b_data[i + j * n] = b[(i, j)];
        }
    }

    // Warmup
    for _ in 0..WARMUP {
        dispatcher.matmul(n, n, n, &a_data, &b_data, &mut c_data)
            .map_err(|e| format!("{}", e))?;
    }

    // Benchmark
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        dispatcher.matmul(n, n, n, &a_data, &b_data, &mut c_data)
            .map_err(|e| format!("{}", e))?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }

    let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
    let flops = 2.0 * (n as f64).powi(3);
    let gflops = flops / (avg_ms / 1000.0) / 1e9;

    Ok((avg_ms, gflops))
}

fn run_pure_faer_matmul(
    n: usize,
    a: &faer::Mat<f64>,
    b: &faer::Mat<f64>,
) -> Result<(f64, f64), String> {
    // Warmup
    for _ in 0..WARMUP {
        let _ = matmul(a, b);
    }

    // Benchmark
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        let _ = matmul(a, b);
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }

    let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
    let flops = 2.0 * (n as f64).powi(3);
    let gflops = flops / (avg_ms / 1000.0) / 1e9;

    Ok((avg_ms, gflops))
}

fn run_qr_benchmark(n: usize) {
    println!("\nMatrix size: {}x{}", n, n);
    println!("{}", "-".repeat(50));

    // Create random matrix
    let a = random_matrix(n, n, 42);

    // Convert to column-major
    let mut a_data = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            a_data[i + j * n] = a[(i, j)];
        }
    }

    let backends = get_available_backends_list();

    println!("{:<15} {:>12} {:>10}", "Backend", "Avg Time", "Speedup");
    println!("{}", "-".repeat(40));

    let mut baseline_time = 0.0;

    for &backend in &backends {
        match BackendDispatcher::new(backend) {
            Ok(dispatcher) => {
                // Warmup
                for _ in 0..WARMUP {
                    let _ = dispatcher.qr(n, n, &a_data);
                }

                // Benchmark
                let mut times = Vec::with_capacity(RUNS);
                for _ in 0..RUNS {
                    let start = Instant::now();
                    let _ = dispatcher.qr(n, n, &a_data);
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }

                let avg_ms = times.iter().sum::<f64>() / times.len() as f64;

                if backend == Backend::Faer {
                    baseline_time = avg_ms;
                }

                let speedup = if baseline_time > 0.0 && backend != Backend::Faer {
                    format!("{:.2}x", baseline_time / avg_ms)
                } else {
                    "1.00x".to_string()
                };

                println!(
                    "{:<15} {:>10.2} ms {:>10}",
                    backend_name(backend),
                    avg_ms,
                    speedup
                );
            }
            Err(e) => {
                println!("{:<15} Error: {}", backend_name(backend), e);
            }
        }
    }
}

fn run_svd_benchmark(n: usize) {
    println!("\nMatrix size: {}x{}", n, n);
    println!("{}", "-".repeat(50));

    // Create random matrix
    let a = random_matrix(n, n, 42);

    // Convert to column-major
    let mut a_data = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            a_data[i + j * n] = a[(i, j)];
        }
    }

    let backends = get_available_backends_list();

    println!("{:<15} {:>12} {:>10}", "Backend", "Avg Time", "Speedup");
    println!("{}", "-".repeat(40));

    let mut baseline_time = 0.0;

    for &backend in &backends {
        match BackendDispatcher::new(backend) {
            Ok(dispatcher) => {
                // Warmup
                for _ in 0..WARMUP {
                    let _ = dispatcher.svd(n, n, &a_data);
                }

                // Benchmark
                let mut times = Vec::with_capacity(RUNS);
                for _ in 0..RUNS {
                    let start = Instant::now();
                    let _ = dispatcher.svd(n, n, &a_data);
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }

                let avg_ms = times.iter().sum::<f64>() / times.len() as f64;

                if backend == Backend::Faer {
                    baseline_time = avg_ms;
                }

                let speedup = if baseline_time > 0.0 && backend != Backend::Faer {
                    format!("{:.2}x", baseline_time / avg_ms)
                } else {
                    "1.00x".to_string()
                };

                println!(
                    "{:<15} {:>10.2} ms {:>10}",
                    backend_name(backend),
                    avg_ms,
                    speedup
                );
            }
            Err(e) => {
                println!("{:<15} Error: {}", backend_name(backend), e);
            }
        }
    }
}

fn run_pinv_benchmark(n: usize) {
    use ula::pinv;

    println!("\nMatrix size: {}x{}", n, n);
    println!("{}", "-".repeat(60));

    // Create random matrix
    let a = random_matrix(n, n, 42);

    // Convert to column-major
    let mut a_data = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            a_data[i + j * n] = a[(i, j)];
        }
    }

    let backends = get_available_backends_list();

    println!("{:<15} {:>12} {:>10}", "Backend", "Avg Time", "Speedup");
    println!("{}", "-".repeat(40));

    let mut baseline_time = 0.0;

    for &backend in &backends {
        match BackendDispatcher::new(backend) {
            Ok(dispatcher) => {
                // Pseudo-inverse uses SVD internally
                // We'll use the dispatcher's SVD then compute pinv from it

                // Warmup
                for _ in 0..WARMUP {
                    let _ = compute_pinv_with_dispatcher(&dispatcher, n, n, &a_data);
                }

                // Benchmark
                let mut times = Vec::with_capacity(RUNS);
                for _ in 0..RUNS {
                    let start = Instant::now();
                    let _ = compute_pinv_with_dispatcher(&dispatcher, n, n, &a_data);
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }

                let avg_ms = times.iter().sum::<f64>() / times.len() as f64;

                if backend == Backend::Faer {
                    baseline_time = avg_ms;
                }

                let speedup = if baseline_time > 0.0 && backend != Backend::Faer {
                    format!("{:.2}x", baseline_time / avg_ms)
                } else {
                    "1.00x".to_string()
                };

                println!(
                    "{:<15} {:>10.2} ms {:>10}",
                    backend_name(backend),
                    avg_ms,
                    speedup
                );
            }
            Err(e) => {
                println!("{:<15} Error: {}", backend_name(backend), e);
            }
        }
    }

    // Also show direct faer pinv for comparison
    {
        // Warmup
        for _ in 0..WARMUP {
            let _ = pinv(&a, None);
        }

        // Benchmark
        let mut times = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let start = Instant::now();
            let _ = pinv(&a, None);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
        let speedup = if baseline_time > 0.0 {
            format!("{:.2}x", baseline_time / avg_ms)
        } else {
            "1.00x".to_string()
        };

        println!(
            "{:<15} {:>10.2} ms {:>10}",
            "Direct Faer",
            avg_ms,
            speedup
        );
    }
}

fn compute_pinv_with_dispatcher(
    dispatcher: &BackendDispatcher,
    m: usize,
    n: usize,
    a: &[f64],
) -> Result<Vec<f64>, String> {
    let k = m.min(n);

    // Get SVD: A = U * S * Vt
    let (u, s, vt) = dispatcher.svd(m, n, a).map_err(|e| format!("{}", e))?;

    // Compute tolerance
    let max_sv = s.iter().fold(0.0_f64, |max, &x| max.max(x.abs()));
    let eps = f64::EPSILON;
    let tol = eps * (m.max(n) as f64) * max_sv;

    // Compute A+ = V * S+ * U^T
    // First: V * S+ (S+ is reciprocal of S for non-zero values)
    // Note: vt is k x n (row-major), so V is n x k
    let mut v_s_pinv = vec![0.0; n * k];
    for i in 0..n {
        for j in 0..k {
            let s_pinv = if s[j].abs() > tol { 1.0 / s[j] } else { 0.0 };
            // vt[j, i] = vt[j + i * k] gives V[i, j]
            v_s_pinv[i + j * n] = vt[j + i * k] * s_pinv;
        }
    }

    // Then: (V * S+) * U^T gives n x m result
    // U is m x k (column-major), U^T is k x m
    let mut result = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            let mut sum = 0.0;
            for l in 0..k {
                // v_s_pinv[i, l] * U[j, l]
                sum += v_s_pinv[i + l * n] * u[j + l * m];
            }
            result[i + j * n] = sum;
        }
    }

    Ok(result)
}

fn run_linear_regression_benchmark(n: usize, p: usize) {
    use ula::{LinearRegression, SolveMethod};
    use faer::Mat;

    println!("\nObservations: {}, Features: {}", n, p);
    println!("{}", "-".repeat(50));

    // Generate synthetic data: y = 1 + 2*x1 + 3*x2 + ... + noise
    let mut state: u64 = 42;
    let mut x = Mat::zeros(n, p);
    let mut y = Mat::zeros(n, 1);

    for i in 0..n {
        let mut yi = 1.0; // intercept
        for j in 0..p {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let xij = (state >> 33) as f64 / (u32::MAX as f64) * 10.0;
            x[(i, j)] = xij;
            yi += (j + 2) as f64 * xij;
        }
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let noise = ((state >> 33) as f64 / (u32::MAX as f64) - 0.5) * 0.1;
        y[(i, 0)] = yi + noise;
    }

    println!("{:<20} {:>12} {:>10}", "Method", "Avg Time", "R²");
    println!("{}", "-".repeat(45));

    // QR method
    {
        // Warmup
        for _ in 0..WARMUP {
            let _ = LinearRegression::fit_with_method(&x, &y, SolveMethod::QR);
        }

        let mut times = Vec::with_capacity(RUNS);
        let mut r_squared = 0.0;
        for _ in 0..RUNS {
            let start = Instant::now();
            let result = LinearRegression::fit_with_method(&x, &y, SolveMethod::QR);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            if let Ok(model) = result {
                r_squared = model.r_squared;
            }
        }

        let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
        println!("{:<20} {:>10.2} ms {:>10.6}", "QR (Faer)", avg_ms, r_squared);
    }

    // Cholesky method
    {
        // Warmup
        for _ in 0..WARMUP {
            let _ = LinearRegression::fit_with_method(&x, &y, SolveMethod::Cholesky);
        }

        let mut times = Vec::with_capacity(RUNS);
        let mut r_squared = 0.0;
        for _ in 0..RUNS {
            let start = Instant::now();
            let result = LinearRegression::fit_with_method(&x, &y, SolveMethod::Cholesky);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            if let Ok(model) = result {
                r_squared = model.r_squared;
            }
        }

        let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
        println!("{:<20} {:>10.2} ms {:>10.6}", "Cholesky (Faer)", avg_ms, r_squared);
    }
}
