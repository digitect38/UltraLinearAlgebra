//! ULA - Ultra Linear Algebra Library
//!
//! A high-performance linear algebra library with multiple backend support:
//! - Faer: Pure Rust implementation (always available)
//! - MKL: Intel Math Kernel Library (optional, requires `mkl` feature)
//! - CUDA: NVIDIA GPU acceleration (optional, requires `cuda` feature)
//!
//! # Usage Pattern
//! ```ignore
//! // Initialize once at startup
//! ula_initialize(Backend::Cuda as i32);  // or Backend::Faer, Backend::Mkl
//!
//! // All subsequent calls use the selected backend automatically
//! ula_matmul(&a, &b, &mut c);
//! ula_qr(a_data, m, n, q, r);
//! ```

pub mod backend;
pub mod error;

use faer::{mat, Mat};
use std::sync::atomic::{AtomicI32, Ordering};

// Re-export important types
pub use backend::{BackendDispatcher, LinearAlgebraBackend};
pub use error::{available_backends, Backend, UlaError};

// ============================================================================
// Global Backend State
// ============================================================================

/// Global backend selection (atomic for thread-safe access)
/// Values: 0=Auto, 1=Faer, 2=MKL, 3=CUDA
static GLOBAL_BACKEND: AtomicI32 = AtomicI32::new(1); // Default to Faer

/// Global pseudo-inverse method (atomic for thread-safe access)
/// Values: 0=SVD, 1=Tikhonov
static GLOBAL_PINV_METHOD: AtomicI32 = AtomicI32::new(1); // Default to Tikhonov

/// Global Tikhonov regularization parameter (λ)
/// Uses AtomicU64 to store f64 bits
static GLOBAL_TIKHONOV_LAMBDA: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x3F847AE147AE147B); // 0.01 as f64 bits

/// Get the current pinv method
fn get_pinv_method() -> PinvMethod {
    match GLOBAL_PINV_METHOD.load(Ordering::Relaxed) {
        0 => PinvMethod::SVD,
        _ => PinvMethod::Tikhonov,
    }
}

/// Get the current Tikhonov lambda
fn get_tikhonov_lambda() -> f64 {
    f64::from_bits(GLOBAL_TIKHONOV_LAMBDA.load(Ordering::Relaxed))
}

/// Get a dispatcher for the currently selected backend
fn get_dispatcher() -> Result<BackendDispatcher, UlaError> {
    let backend_id = GLOBAL_BACKEND.load(Ordering::Relaxed);
    let backend = Backend::try_from(backend_id).unwrap_or(Backend::Faer);
    BackendDispatcher::new(backend)
}

// ============================================================================
// Core Types
// ============================================================================

/// Solver method for linear regression
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SolveMethod {
    /// QR decomposition (default) - more numerically stable
    /// Condition number = κ(X), better for ill-conditioned problems
    #[default]
    QR = 0,
    /// Cholesky decomposition - faster but less stable
    /// Condition number = κ(X)², use only for well-conditioned problems
    Cholesky = 1,
}

/// Pseudo-inverse computation method
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinvMethod {
    /// Standard SVD-based pseudo-inverse (Moore-Penrose)
    /// A⁺ = V Σ⁺ Uᵀ
    SVD = 0,
    /// Tikhonov regularization (Ridge regression, default)
    /// A_λ⁺ = (AᵀA + λI)⁻¹ Aᵀ
    /// Better for noisy data (EPD, sensors, etc.)
    Tikhonov = 1,
}

impl Default for PinvMethod {
    fn default() -> Self {
        PinvMethod::Tikhonov // Tikhonov is default for noisy data
    }
}

#[repr(C)]
pub struct Matrix {
    data: *mut f64,
    rows: usize,
    cols: usize,
}

/// Linear Regression result structure for FFI
#[repr(C)]
pub struct LinearRegressionResult {
    /// Coefficients (including intercept as first element)
    pub coefficients: *mut f64,
    /// Number of coefficients
    pub num_coefficients: usize,
    /// R-squared (coefficient of determination)
    pub r_squared: f64,
    /// Adjusted R-squared
    pub adj_r_squared: f64,
    /// Standard error of the estimate
    pub std_error: f64,
    /// F-statistic
    pub f_statistic: f64,
    /// Standard errors of coefficients
    pub coef_std_errors: *mut f64,
    /// T-statistics for coefficients
    pub t_statistics: *mut f64,
    /// Number of observations
    pub n_observations: usize,
    /// Success flag (0 = success, non-zero = error)
    pub error_code: i32,
}

// ============================================================================
// High-Level Rust API
// ============================================================================

/// High-performance Linear Regression using FAER
pub struct LinearRegression {
    /// Coefficients (β₀, β₁, β₂, ...)
    pub coefficients: Vec<f64>,
    /// R² (coefficient of determination)
    pub r_squared: f64,
    /// Adjusted R²
    pub adj_r_squared: f64,
    /// Standard error of estimate
    pub std_error: f64,
    /// F-statistic
    pub f_statistic: f64,
    /// Standard errors of coefficients
    pub coef_std_errors: Vec<f64>,
    /// T-statistics
    pub t_statistics: Vec<f64>,
    /// Number of observations
    pub n_observations: usize,
}

impl LinearRegression {
    /// Fit linear regression model using QR decomposition (default)
    pub fn fit(x: &Mat<f64>, y: &Mat<f64>) -> Result<Self, &'static str> {
        Self::fit_with_method(x, y, SolveMethod::QR)
    }

    /// Fit linear regression model with specified solver method
    /// X: design matrix (n_samples × n_features), without intercept column
    /// y: target vector (n_samples)
    /// method: QR (stable) or Cholesky (faster)
    /// Returns fitted model with statistics
    pub fn fit_with_method(x: &Mat<f64>, y: &Mat<f64>, method: SolveMethod) -> Result<Self, &'static str> {
        let n = x.nrows(); // number of observations
        let p = x.ncols(); // number of predictors (without intercept)

        if n <= p + 1 {
            return Err("Not enough observations for the number of predictors");
        }

        if y.nrows() != n || y.ncols() != 1 {
            return Err("y must be a column vector with same rows as X");
        }

        // Add intercept column: X_aug = [1, X]
        let mut x_aug = Mat::zeros(n, p + 1);
        for i in 0..n {
            x_aug[(i, 0)] = 1.0; // intercept
            for j in 0..p {
                x_aug[(i, j + 1)] = x[(i, j)];
            }
        }

        let k = p + 1; // number of coefficients including intercept

        // Solve for coefficients and get (X'X)^-1 diagonal for standard errors
        let (coefficients, xtx_inv_diag) = match method {
            SolveMethod::QR => Self::solve_qr(&x_aug, y, k)?,
            SolveMethod::Cholesky => Self::solve_cholesky(&x_aug, y, k)?,
        };

        // Calculate predictions: ŷ = X_aug * β
        let mut y_pred = Mat::zeros(n, 1);
        for i in 0..n {
            let mut pred = 0.0;
            for j in 0..k {
                pred += x_aug[(i, j)] * coefficients[j];
            }
            y_pred[(i, 0)] = pred;
        }

        // Calculate residuals and statistics
        let y_mean = (0..n).map(|i| y[(i, 0)]).sum::<f64>() / n as f64;

        let mut ss_tot = 0.0; // Total sum of squares
        let mut ss_res = 0.0; // Residual sum of squares

        for i in 0..n {
            let residual = y[(i, 0)] - y_pred[(i, 0)];
            ss_res += residual * residual;
            let deviation = y[(i, 0)] - y_mean;
            ss_tot += deviation * deviation;
        }

        let r_squared = 1.0 - ss_res / ss_tot;
        let adj_r_squared = 1.0 - (1.0 - r_squared) * (n - 1) as f64 / (n - k) as f64;

        let mse = ss_res / (n - k) as f64; // Mean squared error
        let std_error = mse.sqrt();

        // F-statistic: (SS_reg / p) / (SS_res / (n - p - 1))
        let ss_reg = ss_tot - ss_res;
        let f_statistic = if p > 0 {
            (ss_reg / p as f64) / (ss_res / (n - k) as f64)
        } else {
            0.0
        };

        // Calculate standard errors of coefficients: SE(β) = sqrt(MSE * diag((X'X)⁻¹))
        let mut coef_std_errors = vec![0.0; k];
        let mut t_statistics = vec![0.0; k];

        for i in 0..k {
            coef_std_errors[i] = (mse * xtx_inv_diag[i]).sqrt();
            t_statistics[i] = if coef_std_errors[i] > 1e-14 {
                coefficients[i] / coef_std_errors[i]
            } else {
                0.0
            };
        }

        Ok(Self {
            coefficients,
            r_squared,
            adj_r_squared,
            std_error,
            f_statistic,
            coef_std_errors,
            t_statistics,
            n_observations: n,
        })
    }

    /// Solve using QR decomposition (more stable)
    fn solve_qr(x_aug: &Mat<f64>, y: &Mat<f64>, k: usize) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        let qr = x_aug.qr();
        let q = qr.compute_thin_q();
        let r = qr.compute_thin_r();

        // β = R⁻¹ Q' y
        let qty = q.transpose() * y;

        // Back substitution to solve R * β = Q' * y
        let mut coefficients = vec![0.0; k];

        for i in (0..k).rev() {
            let mut sum = qty[(i, 0)];
            for j in (i + 1)..k {
                sum -= r[(i, j)] * coefficients[j];
            }
            if r[(i, i)].abs() < 1e-14 {
                return Err("Matrix is singular or nearly singular");
            }
            coefficients[i] = sum / r[(i, i)];
        }

        // Calculate (X'X)⁻¹ diagonal using R⁻¹
        // (X'X)⁻¹ = (R'R)⁻¹ = R⁻¹ * R⁻ᵀ
        let mut r_inv = Mat::zeros(k, k);
        for i in 0..k {
            r_inv[(i, i)] = 1.0 / r[(i, i)];
            for j in (i + 1)..k {
                let mut sum = 0.0;
                for l in i..j {
                    sum -= r[(l, j)] * r_inv[(i, l)];
                }
                r_inv[(i, j)] = sum / r[(j, j)];
            }
        }

        // diag((X'X)⁻¹) = row sums of squares of R⁻¹
        let mut xtx_inv_diag = vec![0.0; k];
        for i in 0..k {
            for j in i..k {
                xtx_inv_diag[i] += r_inv[(i, j)] * r_inv[(i, j)];
            }
        }

        Ok((coefficients, xtx_inv_diag))
    }

    /// Solve using Cholesky decomposition (faster but less stable)
    /// Solves normal equations: (X'X)β = X'y
    fn solve_cholesky(x_aug: &Mat<f64>, y: &Mat<f64>, k: usize) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        let n = x_aug.nrows();

        // Compute X'X (k×k symmetric positive definite matrix)
        let mut xtx = Mat::zeros(k, k);
        for i in 0..k {
            for j in i..k {
                let mut sum = 0.0;
                for row in 0..n {
                    sum += x_aug[(row, i)] * x_aug[(row, j)];
                }
                xtx[(i, j)] = sum;
                xtx[(j, i)] = sum; // symmetric
            }
        }

        // Compute X'y (k×1 vector)
        let mut xty = vec![0.0; k];
        for i in 0..k {
            let mut sum = 0.0;
            for row in 0..n {
                sum += x_aug[(row, i)] * y[(row, 0)];
            }
            xty[i] = sum;
        }

        // Cholesky decomposition: X'X = LL'
        let mut l = Mat::zeros(k, k);
        for i in 0..k {
            for j in 0..=i {
                let mut sum = xtx[(i, j)];
                for m in 0..j {
                    sum -= l[(i, m)] * l[(j, m)];
                }
                if i == j {
                    if sum <= 0.0 {
                        return Err("Matrix is not positive definite (Cholesky failed)");
                    }
                    l[(i, j)] = sum.sqrt();
                } else {
                    if l[(j, j)].abs() < 1e-14 {
                        return Err("Matrix is singular or nearly singular");
                    }
                    l[(i, j)] = sum / l[(j, j)];
                }
            }
        }

        // Solve Lz = X'y (forward substitution)
        let mut z = vec![0.0; k];
        for i in 0..k {
            let mut sum = xty[i];
            for j in 0..i {
                sum -= l[(i, j)] * z[j];
            }
            z[i] = sum / l[(i, i)];
        }

        // Solve L'β = z (back substitution)
        let mut coefficients = vec![0.0; k];
        for i in (0..k).rev() {
            let mut sum = z[i];
            for j in (i + 1)..k {
                sum -= l[(j, i)] * coefficients[j];
            }
            coefficients[i] = sum / l[(i, i)];
        }

        // Compute (X'X)⁻¹ = (L')⁻¹ L⁻¹ diagonal
        // First compute L⁻¹
        let mut l_inv = Mat::zeros(k, k);
        for i in 0..k {
            l_inv[(i, i)] = 1.0 / l[(i, i)];
            for j in (i + 1)..k {
                let mut sum = 0.0;
                for m in i..j {
                    sum -= l[(j, m)] * l_inv[(m, i)];
                }
                l_inv[(j, i)] = sum / l[(j, j)];
            }
        }

        // diag((X'X)⁻¹) = diag(L⁻ᵀ L⁻¹) = column sums of squares of L⁻¹
        let mut xtx_inv_diag = vec![0.0; k];
        for i in 0..k {
            for j in i..k {
                xtx_inv_diag[i] += l_inv[(j, i)] * l_inv[(j, i)];
            }
        }

        Ok((coefficients, xtx_inv_diag))
    }

    /// Predict using fitted model
    pub fn predict(&self, x: &Mat<f64>) -> Mat<f64> {
        let n = x.nrows();
        let mut predictions = Mat::zeros(n, 1);

        for i in 0..n {
            let mut pred = self.coefficients[0]; // intercept
            for j in 0..x.ncols() {
                pred += self.coefficients[j + 1] * x[(i, j)];
            }
            predictions[(i, 0)] = pred;
        }

        predictions
    }
}

/// Simple Linear Regression (single predictor, optimized)
pub fn simple_linear_regression(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = x.len() as f64;

    let sum_x: f64 = x.iter().sum();
    let sum_y: f64 = y.iter().sum();
    let sum_xy: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
    let sum_x2: f64 = x.iter().map(|a| a * a).sum();

    let mean_x = sum_x / n;
    let mean_y = sum_y / n;

    let slope = (sum_xy - n * mean_x * mean_y) / (sum_x2 - n * mean_x * mean_x);
    let intercept = mean_y - slope * mean_x;

    // R²
    let ss_tot: f64 = y.iter().map(|yi| (yi - mean_y).powi(2)).sum();
    let ss_res: f64 = x.iter().zip(y.iter())
        .map(|(xi, yi)| (yi - (intercept + slope * xi)).powi(2))
        .sum();
    let r_squared = 1.0 - ss_res / ss_tot;

    (intercept, slope, r_squared)
}

/// Pure Rust matrix multiplication using faer
/// This function can be called directly from Rust without FFI overhead
pub fn matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let mut c = Mat::zeros(a.nrows(), b.ncols());
    faer::linalg::matmul::matmul(
        c.as_mut(),
        a.as_ref(),
        b.as_ref(),
        None,
        1.0,
        faer::Parallelism::Rayon(0),
    );
    c
}

/// Create a random matrix for testing
pub fn random_matrix(rows: usize, cols: usize, seed: u64) -> Mat<f64> {
    // Simple LCG random number generator for reproducibility
    let mut state = seed;
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let val = (state >> 33) as f64 / (u32::MAX as f64);
        data.push(val);
    }
    Mat::from_fn(rows, cols, |i, j| data[i * cols + j])
}

// ============================================================================
// Pseudo Inverse (Moore-Penrose Inverse)
// ============================================================================

/// Compute the Moore-Penrose pseudo-inverse of a matrix using SVD (OPTIMIZED)
/// A⁺ = V Σ⁺ Uᵀ
///
/// Uses faer's optimized BLAS routines for maximum performance.
pub fn pinv(a: &Mat<f64>, tolerance: Option<f64>) -> Mat<f64> {
    use faer::Parallelism;

    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);

    // Compute SVD: A = U Σ Vᵀ (using faer's optimized SVD)
    let svd = a.svd();
    let u = svd.u();
    let s = svd.s_diagonal();
    let v = svd.v();

    // Determine tolerance for singular values
    let max_sv = (0..k).map(|i| s[i].abs()).fold(0.0_f64, f64::max);
    let tol = tolerance.unwrap_or_else(|| {
        let eps = f64::EPSILON;
        eps * (m.max(n) as f64) * max_sv
    });

    // Compute V × Σ⁺ (scale columns of V by pseudoinverse of singular values)
    // This is element-wise: (V × Σ⁺)[i,j] = V[i,j] * s_pinv[j]
    let mut v_s_pinv = Mat::zeros(n, k);
    for j in 0..k {
        let scale = if s[j].abs() > tol { 1.0 / s[j] } else { 0.0 };
        for i in 0..n {
            v_s_pinv[(i, j)] = v[(i, j)] * scale;
        }
    }

    // Compute A⁺ = (V × Σ⁺) × Uᵀ using optimized BLAS matmul
    // Result is n×m: (n×k) × (k×m) where Uᵀ is (k×m)
    let mut result = Mat::zeros(n, m);
    faer::linalg::matmul::matmul(
        result.as_mut(),
        v_s_pinv.as_ref(),
        u.transpose(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    result
}

/// Compute pseudo-inverse with default tolerance
pub fn pinv_default(a: &Mat<f64>) -> Mat<f64> {
    pinv(a, None)
}

// ============================================================================
// Tikhonov Regularization (Ridge Regression Pseudo-Inverse)
// ============================================================================

/// Compute Tikhonov-regularized pseudo-inverse (OPTIMIZED version)
/// A_λ^+ = (A^T A + λI)^(-1) A^T
///
/// This is useful for noisy data (e.g., EPD) where standard pseudo-inverse
/// may amplify noise. The regularization parameter λ controls the trade-off
/// between fitting the data and keeping the solution norm small.
///
/// Uses faer's optimized BLAS routines for maximum performance.
///
/// # Arguments
/// * `a` - Input matrix (m x n)
/// * `lambda` - Regularization parameter (λ > 0). Larger values = more regularization
///
/// # Returns
/// Regularized pseudo-inverse matrix (n x m)
pub fn pinv_tikhonov(a: &Mat<f64>, lambda: f64) -> Result<Mat<f64>, &'static str> {
    use faer::linalg::cholesky::llt::compute::cholesky_in_place_req;
    use faer::linalg::cholesky::llt::compute::cholesky_in_place;
    use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
    use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
    use faer::Parallelism;
    use faer::Side;

    if lambda <= 0.0 {
        return Err("Lambda must be positive for Tikhonov regularization");
    }

    let m = a.nrows();
    let n = a.ncols();

    // Compute A^T A using optimized matrix multiplication
    // ata = A^T * A (n x n symmetric matrix)
    let mut ata = Mat::zeros(n, n);
    faer::linalg::matmul::matmul(
        ata.as_mut(),
        a.transpose(),
        a.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // Add λI to make (A^T A + λI)
    for i in 0..n {
        ata[(i, i)] += lambda;
    }

    // Cholesky decomposition using faer's optimized routine
    // ata = L * L^T (in-place, lower triangular stored in lower part)
    let parallelism = Parallelism::Rayon(0);
    let mut mem = faer::dyn_stack::GlobalPodBuffer::new(
        cholesky_in_place_req::<f64>(n, parallelism, Default::default()).unwrap()
    );
    let stack = faer::dyn_stack::PodStack::new(&mut mem);

    let result = cholesky_in_place(
        ata.as_mut(),
        Default::default(),
        parallelism,
        stack,
        Default::default(),
    );

    if result.is_err() {
        return Err("Cholesky decomposition failed");
    }

    // Compute A^T (n x m) using optimized transpose
    let at = a.transpose().to_owned();

    // Solve (A^T A + λI) * X = A^T using Cholesky factorization
    // L is stored in lower triangular part of ata
    // First solve L * Y = A^T, then solve L^T * X = Y

    let mut result_mat = at.clone();

    // Solve L * Y = A^T (forward substitution)
    solve_lower_triangular_in_place(
        ata.as_ref(),
        result_mat.as_mut(),
        parallelism,
    );

    // Solve L^T * X = Y (backward substitution)
    solve_upper_triangular_in_place(
        ata.transpose(),
        result_mat.as_mut(),
        parallelism,
    );

    Ok(result_mat)
}

/// Solve Tikhonov-regularized least squares (OPTIMIZED): min ||Ax - b||^2 + λ||x||^2
/// Directly solves (A^T A + λI) x = A^T b without computing full pseudo-inverse
pub fn lstsq_tikhonov(a: &Mat<f64>, b: &Mat<f64>, lambda: f64) -> Result<Mat<f64>, &'static str> {
    use faer::linalg::cholesky::llt::compute::cholesky_in_place_req;
    use faer::linalg::cholesky::llt::compute::cholesky_in_place;
    use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
    use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
    use faer::Parallelism;

    if lambda <= 0.0 {
        return Err("Lambda must be positive for Tikhonov regularization");
    }

    let m = a.nrows();
    let n = a.ncols();

    // Compute A^T A using optimized matrix multiplication
    let mut ata = Mat::zeros(n, n);
    let parallelism = Parallelism::Rayon(0);
    faer::linalg::matmul::matmul(
        ata.as_mut(),
        a.transpose(),
        a.as_ref(),
        None,
        1.0,
        parallelism,
    );

    // Add λI
    for i in 0..n {
        ata[(i, i)] += lambda;
    }

    // Compute A^T b using optimized matrix multiplication
    let mut atb = Mat::zeros(n, 1);
    faer::linalg::matmul::matmul(
        atb.as_mut(),
        a.transpose(),
        b.as_ref(),
        None,
        1.0,
        parallelism,
    );

    // Cholesky decomposition
    let mut mem = faer::dyn_stack::GlobalPodBuffer::new(
        cholesky_in_place_req::<f64>(n, parallelism, Default::default()).unwrap()
    );
    let stack = faer::dyn_stack::PodStack::new(&mut mem);

    let result = cholesky_in_place(
        ata.as_mut(),
        Default::default(),
        parallelism,
        stack,
        Default::default(),
    );

    if result.is_err() {
        return Err("Cholesky decomposition failed");
    }

    // Solve L * y = A^T b
    let mut x = atb;
    solve_lower_triangular_in_place(
        ata.as_ref(),
        x.as_mut(),
        parallelism,
    );

    // Solve L^T * x = y
    solve_upper_triangular_in_place(
        ata.transpose(),
        x.as_mut(),
        parallelism,
    );

    Ok(x)
}

/// Solve least squares problem using pseudo-inverse
pub fn lstsq(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let a_pinv = pinv_default(a);
    let n = a_pinv.nrows();
    let mut x = Mat::zeros(n, 1);

    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..a_pinv.ncols() {
            sum += a_pinv[(i, j)] * b[(j, 0)];
        }
        x[(i, 0)] = sum;
    }

    x
}

// ============================================================================
// Dynamic Mode Decomposition (DMD)
// ============================================================================

/// DMD Result structure containing eigenvalues and modes
pub struct DmdResult {
    /// Complex eigenvalues (real parts)
    pub eigenvalues_real: Vec<f64>,
    /// Complex eigenvalues (imaginary parts)
    pub eigenvalues_imag: Vec<f64>,
    /// DMD modes (n x r matrix, column-major)
    pub modes: Mat<f64>,
    /// Dynamic matrix A (n x n)
    pub a_matrix: Mat<f64>,
}

/// Compute Dynamic Mode Decomposition (OPTIMIZED)
///
/// DMD extracts spatiotemporal coherent structures from time-series data.
/// Given snapshots X = [x₁, x₂, ..., xₘ], finds the best-fit linear operator A
/// such that xₖ₊₁ ≈ A xₖ, then computes eigendecomposition of A.
///
/// Uses Tikhonov regularization for numerical stability with noisy data.
///
/// # Arguments
/// * `snapshots` - Input matrix (n x m) where n = state dimension, m = number of snapshots
/// * `lambda` - Tikhonov regularization parameter (λ > 0)
/// * `rank` - Optional truncation rank for reduced-rank DMD (0 = full rank)
///
/// # Returns
/// DmdResult containing eigenvalues, modes, and the dynamic matrix A
///
/// # Algorithm
/// 1. Split: X₁ = [x₁,...,xₘ₋₁], X₂ = [x₂,...,xₘ]
/// 2. Compute A = X₂ · X₁⁺ using Tikhonov: X₁⁺ = (X₁ᵀX₁ + λI)⁻¹ X₁ᵀ
/// 3. Eigendecomposition: A = Φ Λ Φ⁻¹
/// 4. Return eigenvalues Λ and modes Φ
pub fn dmd(snapshots: &Mat<f64>, lambda: f64, rank: usize) -> Result<DmdResult, &'static str> {
    use faer::Parallelism;
    use faer::complex_native::c64;

    let n = snapshots.nrows();  // State dimension
    let m = snapshots.ncols();  // Number of snapshots

    if m < 2 {
        return Err("DMD requires at least 2 snapshots");
    }

    // Split into X1 = [x₁,...,xₘ₋₁] and X2 = [x₂,...,xₘ]
    let mut x1 = Mat::zeros(n, m - 1);
    let mut x2 = Mat::zeros(n, m - 1);

    for i in 0..n {
        for j in 0..(m - 1) {
            x1[(i, j)] = snapshots[(i, j)];
            x2[(i, j)] = snapshots[(i, j + 1)];
        }
    }

    // Compute A = X2 * X1⁺ using Tikhonov regularization
    // X1⁺ = (X1ᵀX1 + λI)⁻¹ X1ᵀ
    let x1_pinv = pinv_tikhonov(&x1, lambda)?;

    // A = X2 * X1⁺ using optimized matmul
    let mut a_matrix = Mat::zeros(n, n);
    faer::linalg::matmul::matmul(
        a_matrix.as_mut(),
        x2.as_ref(),
        x1_pinv.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // Determine effective rank
    let effective_rank = if rank == 0 || rank > n { n } else { rank };

    // Eigendecomposition of A
    // For general (non-symmetric) matrix, we need complex eigenvalues
    let eigendecomp = a_matrix.eigendecomposition::<c64>();

    let eigenvalues = eigendecomp.s().column_vector();
    let eigenvectors = eigendecomp.u();

    // Extract eigenvalues (sorted by magnitude, descending)
    let mut eigen_indices: Vec<usize> = (0..n).collect();
    eigen_indices.sort_by(|&i, &j| {
        let mag_i = eigenvalues[i].re * eigenvalues[i].re + eigenvalues[i].im * eigenvalues[i].im;
        let mag_j = eigenvalues[j].re * eigenvalues[j].re + eigenvalues[j].im * eigenvalues[j].im;
        mag_j.partial_cmp(&mag_i).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Extract top 'effective_rank' eigenvalues and modes
    let mut eigenvalues_real = Vec::with_capacity(effective_rank);
    let mut eigenvalues_imag = Vec::with_capacity(effective_rank);
    let mut modes = Mat::zeros(n, effective_rank);

    for (out_col, &idx) in eigen_indices.iter().take(effective_rank).enumerate() {
        eigenvalues_real.push(eigenvalues[idx].re);
        eigenvalues_imag.push(eigenvalues[idx].im);

        // Extract real part of eigenvector as mode
        // (For real eigenvalues, imaginary part is zero)
        for row in 0..n {
            modes[(row, out_col)] = eigenvectors[(row, idx)].re;
        }
    }

    Ok(DmdResult {
        eigenvalues_real,
        eigenvalues_imag,
        modes,
        a_matrix,
    })
}

/// Compute DMD with SVD-based dimensionality reduction (Exact DMD)
///
/// For high-dimensional data (n >> m), uses SVD to project onto lower-dimensional space.
/// This is more efficient and numerically stable for large state dimensions.
///
/// # Algorithm (Exact DMD / Tu et al. 2014)
/// 1. SVD of X₁ = U Σ Vᵀ (truncated to rank r)
/// 2. Project: Ã = Uᵣᵀ X₂ Vᵣ Σᵣ⁻¹
/// 3. Eigendecomposition of Ã: Ã W = W Λ
/// 4. DMD modes: Φ = X₂ Vᵣ Σᵣ⁻¹ W
pub fn dmd_svd(snapshots: &Mat<f64>, rank: usize, lambda: f64) -> Result<DmdResult, &'static str> {
    use faer::Parallelism;
    use faer::complex_native::c64;

    let n = snapshots.nrows();  // State dimension
    let m = snapshots.ncols();  // Number of snapshots

    if m < 2 {
        return Err("DMD requires at least 2 snapshots");
    }

    // Split into X1 and X2
    let mut x1 = Mat::zeros(n, m - 1);
    let mut x2 = Mat::zeros(n, m - 1);

    for i in 0..n {
        for j in 0..(m - 1) {
            x1[(i, j)] = snapshots[(i, j)];
            x2[(i, j)] = snapshots[(i, j + 1)];
        }
    }

    // SVD of X1
    let svd = x1.svd();
    let u = svd.u();
    let s = svd.s_diagonal();
    let v = svd.v();

    // Determine truncation rank
    let k = m - 1;
    let r = if rank == 0 || rank > k.min(n) { k.min(n) } else { rank };

    // Truncate to rank r
    let mut u_r = Mat::zeros(n, r);
    let mut v_r = Mat::zeros(k, r);
    let mut s_r_inv = Vec::with_capacity(r);

    for j in 0..r {
        // Apply Tikhonov regularization to singular value inversion
        let s_val = s[j];
        let s_inv = s_val / (s_val * s_val + lambda);
        s_r_inv.push(s_inv);

        for i in 0..n {
            u_r[(i, j)] = u[(i, j)];
        }
        for i in 0..k {
            v_r[(i, j)] = v[(i, j)];
        }
    }

    // Compute Ã = Uᵣᵀ X₂ Vᵣ Σᵣ⁻¹
    // Step 1: tmp1 = Uᵣᵀ X₂ (r x k)
    let mut tmp1 = Mat::zeros(r, k);
    faer::linalg::matmul::matmul(
        tmp1.as_mut(),
        u_r.transpose(),
        x2.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // Step 2: tmp2 = tmp1 * Vᵣ (r x r)
    let mut tmp2 = Mat::zeros(r, r);
    faer::linalg::matmul::matmul(
        tmp2.as_mut(),
        tmp1.as_ref(),
        v_r.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // Step 3: Ã = tmp2 * Σᵣ⁻¹ (scale columns)
    let mut a_tilde = Mat::zeros(r, r);
    for i in 0..r {
        for j in 0..r {
            a_tilde[(i, j)] = tmp2[(i, j)] * s_r_inv[j];
        }
    }

    // Eigendecomposition of Ã
    let eigendecomp = a_tilde.eigendecomposition::<c64>();
    let eigenvalues = eigendecomp.s().column_vector();
    let w = eigendecomp.u();  // Eigenvectors of Ã

    // Compute DMD modes: Φ = X₂ Vᵣ Σᵣ⁻¹ W
    // Step 1: tmp3 = Vᵣ * diag(Σᵣ⁻¹) (k x r)
    let mut v_s_inv = Mat::zeros(k, r);
    for i in 0..k {
        for j in 0..r {
            v_s_inv[(i, j)] = v_r[(i, j)] * s_r_inv[j];
        }
    }

    // Step 2: tmp4 = X₂ * v_s_inv (n x r)
    let mut tmp4 = Mat::zeros(n, r);
    faer::linalg::matmul::matmul(
        tmp4.as_mut(),
        x2.as_ref(),
        v_s_inv.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // Step 3: modes = tmp4 * W (real part) (n x r)
    // Convert complex W to real for multiplication
    let mut w_real = Mat::zeros(r, r);
    for i in 0..r {
        for j in 0..r {
            w_real[(i, j)] = w[(i, j)].re;
        }
    }

    let mut modes = Mat::zeros(n, r);
    faer::linalg::matmul::matmul(
        modes.as_mut(),
        tmp4.as_ref(),
        w_real.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // Sort eigenvalues by magnitude (descending)
    let mut eigen_indices: Vec<usize> = (0..r).collect();
    eigen_indices.sort_by(|&i, &j| {
        let mag_i = eigenvalues[i].re * eigenvalues[i].re + eigenvalues[i].im * eigenvalues[i].im;
        let mag_j = eigenvalues[j].re * eigenvalues[j].re + eigenvalues[j].im * eigenvalues[j].im;
        mag_j.partial_cmp(&mag_i).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Reorder by magnitude
    let mut eigenvalues_real = Vec::with_capacity(r);
    let mut eigenvalues_imag = Vec::with_capacity(r);
    let mut modes_sorted = Mat::zeros(n, r);

    for (out_col, &idx) in eigen_indices.iter().enumerate() {
        eigenvalues_real.push(eigenvalues[idx].re);
        eigenvalues_imag.push(eigenvalues[idx].im);

        for row in 0..n {
            modes_sorted[(row, out_col)] = modes[(row, idx)];
        }
    }

    // Reconstruct full A matrix: A = U_r * Ã * U_rᵀ
    // tmp5 = U_r * Ã
    let mut tmp5 = Mat::zeros(n, r);
    let a_tilde_real: Mat<f64> = {
        let mut m = Mat::zeros(r, r);
        for i in 0..r {
            for j in 0..r {
                m[(i, j)] = a_tilde[(i, j)];
            }
        }
        m
    };
    faer::linalg::matmul::matmul(
        tmp5.as_mut(),
        u_r.as_ref(),
        a_tilde_real.as_ref(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    // A = tmp5 * U_rᵀ
    let mut a_matrix = Mat::zeros(n, n);
    faer::linalg::matmul::matmul(
        a_matrix.as_mut(),
        tmp5.as_ref(),
        u_r.transpose(),
        None,
        1.0,
        Parallelism::Rayon(0),
    );

    Ok(DmdResult {
        eigenvalues_real,
        eigenvalues_imag,
        modes: modes_sorted,
        a_matrix,
    })
}

/// FFI structure for DMD result
#[repr(C)]
pub struct DmdResultFFI {
    pub eigenvalues_real: *mut f64,
    pub eigenvalues_imag: *mut f64,
    pub modes: *mut f64,
    pub a_matrix: *mut f64,
    pub n_modes: usize,
    pub n_state: usize,
    pub error_code: i32,
}

// ============================================================================
// BACKWARD COMPATIBLE FFI FUNCTIONS (Using Faer Backend)
// ============================================================================

#[no_mangle]
pub extern "C" fn ula_matmul(
    a: *const Matrix,
    b: *const Matrix,
    c: *mut Matrix,
) {
    let (a, b, c) = unsafe { (&*a, &*b, &mut *c) };

    let a_mat = unsafe {
        mat::from_raw_parts::<f64>(a.data as *const f64, a.rows, a.cols, 1, a.rows as isize)
    };
    let b_mat = unsafe {
        mat::from_raw_parts::<f64>(b.data as *const f64, b.rows, b.cols, 1, b.rows as isize)
    };
    let mut c_mat = unsafe {
        mat::from_raw_parts_mut::<f64>(c.data, c.rows, c.cols, 1, c.rows as isize)
    };

    faer::linalg::matmul::matmul(
        c_mat.as_mut(),
        a_mat.as_ref(),
        b_mat.as_ref(),
        None,
        1.0,
        faer::Parallelism::Rayon(0),
    );
}

#[no_mangle]
pub extern "C" fn ula_linear_regression_fit(
    x_data: *const f64,
    y_data: *const f64,
    n_rows: usize,
    n_cols: usize,
    method: i32,
    result: *mut LinearRegressionResult,
) -> i32 {
    if x_data.is_null() || y_data.is_null() || result.is_null() {
        return -1;
    }

    let solve_method = match method {
        0 => SolveMethod::QR,
        1 => SolveMethod::Cholesky,
        _ => SolveMethod::QR,
    };

    let result = unsafe { &mut *result };

    let x_slice = unsafe { std::slice::from_raw_parts(x_data, n_rows * n_cols) };
    let x = Mat::from_fn(n_rows, n_cols, |i, j| x_slice[i + j * n_rows]);
    let y_slice = unsafe { std::slice::from_raw_parts(y_data, n_rows) };
    let y = Mat::from_fn(n_rows, 1, |i, _| y_slice[i]);

    match LinearRegression::fit_with_method(&x, &y, solve_method) {
        Ok(model) => {
            let k = model.coefficients.len();

            let coef_ptr = unsafe {
                let ptr = std::alloc::alloc(
                    std::alloc::Layout::array::<f64>(k).unwrap()
                ) as *mut f64;
                std::ptr::copy_nonoverlapping(model.coefficients.as_ptr(), ptr, k);
                ptr
            };

            let coef_se_ptr = unsafe {
                let ptr = std::alloc::alloc(
                    std::alloc::Layout::array::<f64>(k).unwrap()
                ) as *mut f64;
                std::ptr::copy_nonoverlapping(model.coef_std_errors.as_ptr(), ptr, k);
                ptr
            };

            let t_stat_ptr = unsafe {
                let ptr = std::alloc::alloc(
                    std::alloc::Layout::array::<f64>(k).unwrap()
                ) as *mut f64;
                std::ptr::copy_nonoverlapping(model.t_statistics.as_ptr(), ptr, k);
                ptr
            };

            result.coefficients = coef_ptr;
            result.num_coefficients = k;
            result.r_squared = model.r_squared;
            result.adj_r_squared = model.adj_r_squared;
            result.std_error = model.std_error;
            result.f_statistic = model.f_statistic;
            result.coef_std_errors = coef_se_ptr;
            result.t_statistics = t_stat_ptr;
            result.n_observations = model.n_observations;
            result.error_code = 0;

            0
        }
        Err(_) => {
            result.error_code = -2;
            -2
        }
    }
}

#[no_mangle]
pub extern "C" fn ula_linear_regression_free(result: *mut LinearRegressionResult) {
    if result.is_null() {
        return;
    }

    let result = unsafe { &mut *result };

    if !result.coefficients.is_null() {
        unsafe {
            std::alloc::dealloc(
                result.coefficients as *mut u8,
                std::alloc::Layout::array::<f64>(result.num_coefficients).unwrap(),
            );
        }
        result.coefficients = std::ptr::null_mut();
    }

    if !result.coef_std_errors.is_null() {
        unsafe {
            std::alloc::dealloc(
                result.coef_std_errors as *mut u8,
                std::alloc::Layout::array::<f64>(result.num_coefficients).unwrap(),
            );
        }
        result.coef_std_errors = std::ptr::null_mut();
    }

    if !result.t_statistics.is_null() {
        unsafe {
            std::alloc::dealloc(
                result.t_statistics as *mut u8,
                std::alloc::Layout::array::<f64>(result.num_coefficients).unwrap(),
            );
        }
        result.t_statistics = std::ptr::null_mut();
    }
}

#[no_mangle]
pub extern "C" fn ula_simple_linear_regression(
    x_data: *const f64,
    y_data: *const f64,
    n: usize,
    intercept: *mut f64,
    slope: *mut f64,
    r_squared: *mut f64,
) -> i32 {
    if x_data.is_null() || y_data.is_null() || intercept.is_null() || slope.is_null() || r_squared.is_null() {
        return -1;
    }

    let x = unsafe { std::slice::from_raw_parts(x_data, n) };
    let y = unsafe { std::slice::from_raw_parts(y_data, n) };

    let (int, slp, r2) = simple_linear_regression(x, y);

    unsafe {
        *intercept = int;
        *slope = slp;
        *r_squared = r2;
    }

    0
}

#[no_mangle]
pub extern "C" fn ula_linear_regression_predict(
    coefficients: *const f64,
    num_coefficients: usize,
    x_data: *const f64,
    n_rows: usize,
    n_cols: usize,
    predictions: *mut f64,
) -> i32 {
    if coefficients.is_null() || x_data.is_null() || predictions.is_null() {
        return -1;
    }

    if num_coefficients != n_cols + 1 {
        return -2;
    }

    let coef = unsafe { std::slice::from_raw_parts(coefficients, num_coefficients) };
    let preds = unsafe { std::slice::from_raw_parts_mut(predictions, n_rows) };

    for i in 0..n_rows {
        let mut pred = coef[0];
        for j in 0..n_cols {
            let x_ij = unsafe { *x_data.add(i + j * n_rows) };
            pred += coef[j + 1] * x_ij;
        }
        preds[i] = pred;
    }

    0
}

#[no_mangle]
pub extern "C" fn ula_pinv(
    a_data: *const f64,
    m: usize,
    n: usize,
    tolerance: f64,
    result: *mut f64,
) -> i32 {
    if a_data.is_null() || result.is_null() {
        return -1;
    }

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };
    let a = Mat::from_fn(m, n, |i, j| a_slice[i + j * m]);

    let tol = if tolerance > 0.0 { Some(tolerance) } else { None };
    let pinv_mat = pinv(&a, tol);

    let out = unsafe { std::slice::from_raw_parts_mut(result, n * m) };
    for i in 0..n {
        for j in 0..m {
            out[i + j * n] = pinv_mat[(i, j)];
        }
    }

    0
}

#[no_mangle]
pub extern "C" fn ula_lstsq(
    a_data: *const f64,
    b_data: *const f64,
    m: usize,
    n: usize,
    x_result: *mut f64,
) -> i32 {
    if a_data.is_null() || b_data.is_null() || x_result.is_null() {
        return -1;
    }

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };
    let a = Mat::from_fn(m, n, |i, j| a_slice[i + j * m]);

    let b_slice = unsafe { std::slice::from_raw_parts(b_data, m) };
    let b = Mat::from_fn(m, 1, |i, _| b_slice[i]);

    let x = lstsq(&a, &b);

    let out = unsafe { std::slice::from_raw_parts_mut(x_result, n) };
    for i in 0..n {
        out[i] = x[(i, 0)];
    }

    0
}

// ============================================================================
// UNIFIED FFI API (Uses Global Backend)
// ============================================================================

/// Initialize ULA with the specified backend
/// Call this once at startup before using other functions
/// backend: 0=Auto, 1=Faer, 2=MKL, 3=CUDA
/// Returns: 0=success, -1=invalid backend, -2=backend not available
#[no_mangle]
pub extern "C" fn ula_initialize(backend: i32) -> i32 {
    let backend_enum = match Backend::try_from(backend) {
        Ok(b) => b,
        Err(_) => return -1,
    };

    // Validate backend is available by trying to create a dispatcher
    match BackendDispatcher::new(backend_enum) {
        Ok(dispatcher) => {
            // Store the resolved backend (in case Auto was passed)
            GLOBAL_BACKEND.store(dispatcher.backend_type() as i32, Ordering::Relaxed);
            0
        }
        Err(_) => -2,
    }
}

/// Get the currently active backend
/// Returns: 0=Auto, 1=Faer, 2=MKL, 3=CUDA
#[no_mangle]
pub extern "C" fn ula_get_backend() -> i32 {
    GLOBAL_BACKEND.load(Ordering::Relaxed)
}

/// Get bitmask of available backends
/// Bit 1: Faer (always set)
/// Bit 2: MKL
/// Bit 3: CUDA
#[no_mangle]
pub extern "C" fn ula_get_available_backends() -> u32 {
    available_backends()
}

/// Set the pseudo-inverse method
/// method: 0=SVD, 1=Tikhonov (default)
/// Returns: 0=success, -1=invalid method
#[no_mangle]
pub extern "C" fn ula_set_pinv_method(method: i32) -> i32 {
    if method < 0 || method > 1 {
        return -1;
    }
    GLOBAL_PINV_METHOD.store(method, Ordering::Relaxed);
    0
}

/// Get the current pseudo-inverse method
/// Returns: 0=SVD, 1=Tikhonov
#[no_mangle]
pub extern "C" fn ula_get_pinv_method() -> i32 {
    GLOBAL_PINV_METHOD.load(Ordering::Relaxed)
}

/// Set the Tikhonov regularization parameter (λ)
/// lambda: regularization strength (must be > 0)
/// Returns: 0=success, -1=invalid lambda
#[no_mangle]
pub extern "C" fn ula_set_tikhonov_lambda(lambda: f64) -> i32 {
    if lambda <= 0.0 {
        return -1;
    }
    GLOBAL_TIKHONOV_LAMBDA.store(lambda.to_bits(), Ordering::Relaxed);
    0
}

/// Get the current Tikhonov regularization parameter
/// Returns: current lambda value
#[no_mangle]
pub extern "C" fn ula_get_tikhonov_lambda() -> f64 {
    get_tikhonov_lambda()
}

/// Matrix multiplication using global backend
/// C = A * B
#[no_mangle]
pub extern "C" fn ula_gemm(
    a_data: *const f64,
    b_data: *const f64,
    c_data: *mut f64,
    m: usize,
    n: usize,
    k: usize,
) -> i32 {
    if a_data.is_null() || b_data.is_null() || c_data.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * k) };
    let b_slice = unsafe { std::slice::from_raw_parts(b_data, k * n) };
    let c_slice = unsafe { std::slice::from_raw_parts_mut(c_data, m * n) };

    match dispatcher.matmul(m, n, k, a_slice, b_slice, c_slice) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// QR decomposition using global backend
/// A = Q * R
#[no_mangle]
pub extern "C" fn ula_qr(
    a_data: *const f64,
    m: usize,
    n: usize,
    q_result: *mut f64,
    r_result: *mut f64,
) -> i32 {
    if a_data.is_null() || q_result.is_null() || r_result.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };

    match dispatcher.qr(m, n, a_slice) {
        Ok((q, r)) => {
            let k = m.min(n);
            let q_out = unsafe { std::slice::from_raw_parts_mut(q_result, m * k) };
            let r_out = unsafe { std::slice::from_raw_parts_mut(r_result, k * n) };
            q_out.copy_from_slice(&q);
            r_out.copy_from_slice(&r);
            0
        }
        Err(_) => -3,
    }
}

/// Cholesky decomposition using global backend
/// A = L * L^T
#[no_mangle]
pub extern "C" fn ula_cholesky(
    a_data: *const f64,
    n: usize,
    l_result: *mut f64,
) -> i32 {
    if a_data.is_null() || l_result.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, n * n) };

    match dispatcher.cholesky(n, a_slice) {
        Ok(l) => {
            let l_out = unsafe { std::slice::from_raw_parts_mut(l_result, n * n) };
            l_out.copy_from_slice(&l);
            0
        }
        Err(UlaError::NotPositiveDefinite) => 1,
        Err(_) => -3,
    }
}

/// SVD decomposition using global backend
/// A = U * S * V^T
#[no_mangle]
pub extern "C" fn ula_svd(
    a_data: *const f64,
    m: usize,
    n: usize,
    u_result: *mut f64,
    s_result: *mut f64,
    vt_result: *mut f64,
) -> i32 {
    if a_data.is_null() || u_result.is_null() || s_result.is_null() || vt_result.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };

    match dispatcher.svd(m, n, a_slice) {
        Ok((u, s, vt)) => {
            let k = m.min(n);
            let u_out = unsafe { std::slice::from_raw_parts_mut(u_result, m * k) };
            let s_out = unsafe { std::slice::from_raw_parts_mut(s_result, k) };
            let vt_out = unsafe { std::slice::from_raw_parts_mut(vt_result, k * n) };
            u_out.copy_from_slice(&u);
            s_out.copy_from_slice(&s);
            vt_out.copy_from_slice(&vt);
            0
        }
        Err(_) => -3,
    }
}

/// Solve linear system using QR (global backend)
/// Solve A*x = b
#[no_mangle]
pub extern "C" fn ula_solve_qr(
    a_data: *const f64,
    b_data: *const f64,
    m: usize,
    n: usize,
    x_result: *mut f64,
) -> i32 {
    if a_data.is_null() || b_data.is_null() || x_result.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };
    let b_slice = unsafe { std::slice::from_raw_parts(b_data, m) };

    match dispatcher.solve_qr(m, n, a_slice, b_slice) {
        Ok(x) => {
            let x_out = unsafe { std::slice::from_raw_parts_mut(x_result, n) };
            x_out.copy_from_slice(&x);
            0
        }
        Err(UlaError::SingularMatrix) => 1,
        Err(_) => -3,
    }
}

/// Solve linear system using Cholesky (global backend)
/// Solve A*x = b where A is symmetric positive definite
#[no_mangle]
pub extern "C" fn ula_solve_cholesky(
    a_data: *const f64,
    b_data: *const f64,
    n: usize,
    x_result: *mut f64,
) -> i32 {
    if a_data.is_null() || b_data.is_null() || x_result.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, n * n) };
    let b_slice = unsafe { std::slice::from_raw_parts(b_data, n) };

    match dispatcher.solve_cholesky(n, a_slice, b_slice) {
        Ok(x) => {
            let x_out = unsafe { std::slice::from_raw_parts_mut(x_result, n) };
            x_out.copy_from_slice(&x);
            0
        }
        Err(UlaError::NotPositiveDefinite) => 1,
        Err(_) => -3,
    }
}

/// Pseudo-inverse using global settings
/// Uses either SVD or Tikhonov method based on ula_set_pinv_method()
/// For Tikhonov, uses lambda from ula_set_tikhonov_lambda() (default: 0.01)
/// The tolerance parameter is only used for SVD method
#[no_mangle]
pub extern "C" fn ula_pinv_unified(
    a_data: *const f64,
    m: usize,
    n: usize,
    tolerance: f64,
    result: *mut f64,
) -> i32 {
    if a_data.is_null() || result.is_null() {
        return -1;
    }

    let method = get_pinv_method();

    match method {
        PinvMethod::Tikhonov => {
            // Use Tikhonov regularization (default)
            let lambda = get_tikhonov_lambda();
            ula_pinv_tikhonov(a_data, m, n, lambda, result)
        }
        PinvMethod::SVD => {
            // Use SVD-based pseudo-inverse
            let dispatcher = match get_dispatcher() {
                Ok(d) => d,
                Err(_) => return -2,
            };

            let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };

            // Get SVD: A = U * S * Vt
            let (u, s, vt) = match dispatcher.svd(m, n, a_slice) {
                Ok(result) => result,
                Err(_) => return -3,
            };

            let k = m.min(n);

            // Compute tolerance
            let max_sv = s.iter().cloned().fold(0.0_f64, f64::max);
            let tol = if tolerance > 0.0 {
                tolerance
            } else {
                f64::EPSILON * (m.max(n) as f64) * max_sv
            };

            // Compute A+ = V * S+ * U^T
            // First: V * S+ (where S+ is reciprocal of S for non-zero values)
            let mut v_s_pinv = vec![0.0; n * k];
            for i in 0..n {
                for j in 0..k {
                    let s_pinv = if s[j].abs() > tol { 1.0 / s[j] } else { 0.0 };
                    v_s_pinv[i + j * n] = vt[j + i * k] * s_pinv; // Vt transposed = V
                }
            }

            // Then: (V * S+) * U^T
            let out = unsafe { std::slice::from_raw_parts_mut(result, n * m) };
            for i in 0..n {
                for j in 0..m {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += v_s_pinv[i + l * n] * u[j + l * m];
                    }
                    out[i + j * n] = sum;
                }
            }

            0
        }
    }
}

/// Tikhonov-regularized pseudo-inverse (Ridge regression)
/// A_λ^+ = (A^T A + λI)^(-1) A^T
/// Useful for noisy data (EPD, etc.) where standard pinv amplifies noise
#[no_mangle]
pub extern "C" fn ula_pinv_tikhonov(
    a_data: *const f64,
    m: usize,
    n: usize,
    lambda: f64,
    result: *mut f64,
) -> i32 {
    if a_data.is_null() || result.is_null() {
        return -1;
    }

    if lambda <= 0.0 {
        return -4; // Invalid lambda
    }

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };
    let a = Mat::from_fn(m, n, |i, j| a_slice[i + j * m]);

    match pinv_tikhonov(&a, lambda) {
        Ok(pinv_mat) => {
            let out = unsafe { std::slice::from_raw_parts_mut(result, n * m) };
            for i in 0..n {
                for j in 0..m {
                    out[i + j * n] = pinv_mat[(i, j)];
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Tikhonov-regularized least squares
/// Solve min ||Ax - b||^2 + λ||x||^2
#[no_mangle]
pub extern "C" fn ula_lstsq_tikhonov(
    a_data: *const f64,
    b_data: *const f64,
    m: usize,
    n: usize,
    lambda: f64,
    x_result: *mut f64,
) -> i32 {
    if a_data.is_null() || b_data.is_null() || x_result.is_null() {
        return -1;
    }

    if lambda <= 0.0 {
        return -4; // Invalid lambda
    }

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };
    let a = Mat::from_fn(m, n, |i, j| a_slice[i + j * m]);

    let b_slice = unsafe { std::slice::from_raw_parts(b_data, m) };
    let b = Mat::from_fn(m, 1, |i, _| b_slice[i]);

    match lstsq_tikhonov(&a, &b, lambda) {
        Ok(x) => {
            let out = unsafe { std::slice::from_raw_parts_mut(x_result, n) };
            for i in 0..n {
                out[i] = x[(i, 0)];
            }
            0
        }
        Err(_) => -3,
    }
}

/// Least squares using global backend
/// Solve min ||A*x - b|| using QR decomposition
#[no_mangle]
pub extern "C" fn ula_lstsq_unified(
    a_data: *const f64,
    b_data: *const f64,
    m: usize,
    n: usize,
    x_result: *mut f64,
) -> i32 {
    if a_data.is_null() || b_data.is_null() || x_result.is_null() {
        return -1;
    }

    let dispatcher = match get_dispatcher() {
        Ok(d) => d,
        Err(_) => return -2,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };
    let b_slice = unsafe { std::slice::from_raw_parts(b_data, m) };

    match dispatcher.solve_qr(m, n, a_slice, b_slice) {
        Ok(x) => {
            let x_out = unsafe { std::slice::from_raw_parts_mut(x_result, n) };
            x_out.copy_from_slice(&x);
            0
        }
        Err(UlaError::SingularMatrix) => 1,
        Err(_) => -3,
    }
}

/// Linear regression using global backend
#[no_mangle]
pub extern "C" fn ula_linear_regression(
    x_data: *const f64,
    y_data: *const f64,
    n_rows: usize,
    n_cols: usize,
    method: i32,
    result: *mut LinearRegressionResult,
) -> i32 {
    // Currently delegates to faer implementation
    // Future: could use backend for matrix operations
    ula_linear_regression_fit(x_data, y_data, n_rows, n_cols, method, result)
}

/// Simple linear regression using global backend
#[no_mangle]
pub extern "C" fn ula_simple_regression(
    x_data: *const f64,
    y_data: *const f64,
    n: usize,
    intercept: *mut f64,
    slope: *mut f64,
    r_squared: *mut f64,
) -> i32 {
    // Simple regression is pure computation, no matrix ops needed
    ula_simple_linear_regression(x_data, y_data, n, intercept, slope, r_squared)
}

// ============================================================================
// DMD FFI FUNCTIONS
// ============================================================================

/// Compute Dynamic Mode Decomposition
///
/// # Arguments
/// * `snapshots` - Input matrix data (n x m, column-major)
/// * `n` - State dimension (rows)
/// * `m` - Number of snapshots (columns)
/// * `lambda` - Tikhonov regularization parameter
/// * `rank` - Truncation rank (0 = full rank)
/// * `result` - Output structure to fill
///
/// # Returns
/// 0 on success, negative error code on failure
#[no_mangle]
pub extern "C" fn ula_dmd(
    snapshots: *const f64,
    n: usize,
    m: usize,
    lambda: f64,
    rank: usize,
    result: *mut DmdResultFFI,
) -> i32 {
    if snapshots.is_null() || result.is_null() {
        return -1;
    }

    if m < 2 {
        return -2;  // Not enough snapshots
    }

    // Convert input to faer matrix
    let data = unsafe { std::slice::from_raw_parts(snapshots, n * m) };
    let mut snap_mat = Mat::zeros(n, m);
    for j in 0..m {
        for i in 0..n {
            snap_mat[(i, j)] = data[i + j * n];
        }
    }

    // Compute DMD
    let dmd_result = match dmd(&snap_mat, lambda, rank) {
        Ok(r) => r,
        Err(_) => return -3,
    };

    // Allocate and copy results
    let n_modes = dmd_result.eigenvalues_real.len();
    let n_state = dmd_result.modes.nrows();

    unsafe {
        // Allocate arrays
        let eig_real = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_modes).unwrap()
        ) as *mut f64;
        let eig_imag = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_modes).unwrap()
        ) as *mut f64;
        let modes_ptr = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_state * n_modes).unwrap()
        ) as *mut f64;
        let a_ptr = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_state * n_state).unwrap()
        ) as *mut f64;

        if eig_real.is_null() || eig_imag.is_null() || modes_ptr.is_null() || a_ptr.is_null() {
            return -4;  // Allocation failed
        }

        // Copy eigenvalues
        for i in 0..n_modes {
            *eig_real.add(i) = dmd_result.eigenvalues_real[i];
            *eig_imag.add(i) = dmd_result.eigenvalues_imag[i];
        }

        // Copy modes (column-major)
        for j in 0..n_modes {
            for i in 0..n_state {
                *modes_ptr.add(i + j * n_state) = dmd_result.modes[(i, j)];
            }
        }

        // Copy A matrix (column-major)
        for j in 0..n_state {
            for i in 0..n_state {
                *a_ptr.add(i + j * n_state) = dmd_result.a_matrix[(i, j)];
            }
        }

        // Fill result structure
        (*result).eigenvalues_real = eig_real;
        (*result).eigenvalues_imag = eig_imag;
        (*result).modes = modes_ptr;
        (*result).a_matrix = a_ptr;
        (*result).n_modes = n_modes;
        (*result).n_state = n_state;
        (*result).error_code = 0;
    }

    0
}

/// Compute DMD with SVD-based dimensionality reduction (Exact DMD)
#[no_mangle]
pub extern "C" fn ula_dmd_svd(
    snapshots: *const f64,
    n: usize,
    m: usize,
    rank: usize,
    lambda: f64,
    result: *mut DmdResultFFI,
) -> i32 {
    if snapshots.is_null() || result.is_null() {
        return -1;
    }

    if m < 2 {
        return -2;
    }

    // Convert input to faer matrix
    let data = unsafe { std::slice::from_raw_parts(snapshots, n * m) };
    let mut snap_mat = Mat::zeros(n, m);
    for j in 0..m {
        for i in 0..n {
            snap_mat[(i, j)] = data[i + j * n];
        }
    }

    // Compute DMD with SVD
    let dmd_result = match dmd_svd(&snap_mat, rank, lambda) {
        Ok(r) => r,
        Err(_) => return -3,
    };

    // Allocate and copy results (same as ula_dmd)
    let n_modes = dmd_result.eigenvalues_real.len();
    let n_state = dmd_result.modes.nrows();

    unsafe {
        let eig_real = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_modes).unwrap()
        ) as *mut f64;
        let eig_imag = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_modes).unwrap()
        ) as *mut f64;
        let modes_ptr = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_state * n_modes).unwrap()
        ) as *mut f64;
        let a_ptr = std::alloc::alloc(
            std::alloc::Layout::array::<f64>(n_state * n_state).unwrap()
        ) as *mut f64;

        if eig_real.is_null() || eig_imag.is_null() || modes_ptr.is_null() || a_ptr.is_null() {
            return -4;
        }

        for i in 0..n_modes {
            *eig_real.add(i) = dmd_result.eigenvalues_real[i];
            *eig_imag.add(i) = dmd_result.eigenvalues_imag[i];
        }

        for j in 0..n_modes {
            for i in 0..n_state {
                *modes_ptr.add(i + j * n_state) = dmd_result.modes[(i, j)];
            }
        }

        for j in 0..n_state {
            for i in 0..n_state {
                *a_ptr.add(i + j * n_state) = dmd_result.a_matrix[(i, j)];
            }
        }

        (*result).eigenvalues_real = eig_real;
        (*result).eigenvalues_imag = eig_imag;
        (*result).modes = modes_ptr;
        (*result).a_matrix = a_ptr;
        (*result).n_modes = n_modes;
        (*result).n_state = n_state;
        (*result).error_code = 0;
    }

    0
}

/// Free DMD result memory
#[no_mangle]
pub extern "C" fn ula_dmd_free(result: *mut DmdResultFFI) {
    if result.is_null() {
        return;
    }

    unsafe {
        let res = &*result;
        let n_modes = res.n_modes;
        let n_state = res.n_state;

        if !res.eigenvalues_real.is_null() {
            std::alloc::dealloc(
                res.eigenvalues_real as *mut u8,
                std::alloc::Layout::array::<f64>(n_modes).unwrap()
            );
        }
        if !res.eigenvalues_imag.is_null() {
            std::alloc::dealloc(
                res.eigenvalues_imag as *mut u8,
                std::alloc::Layout::array::<f64>(n_modes).unwrap()
            );
        }
        if !res.modes.is_null() {
            std::alloc::dealloc(
                res.modes as *mut u8,
                std::alloc::Layout::array::<f64>(n_state * n_modes).unwrap()
            );
        }
        if !res.a_matrix.is_null() {
            std::alloc::dealloc(
                res.a_matrix as *mut u8,
                std::alloc::Layout::array::<f64>(n_state * n_state).unwrap()
            );
        }

        // Reset pointers
        (*result).eigenvalues_real = std::ptr::null_mut();
        (*result).eigenvalues_imag = std::ptr::null_mut();
        (*result).modes = std::ptr::null_mut();
        (*result).a_matrix = std::ptr::null_mut();
        (*result).n_modes = 0;
        (*result).n_state = 0;
    }
}

// ============================================================================
// EXTENDED FFI FUNCTIONS WITH EXPLICIT BACKEND SELECTION (Legacy)
// ============================================================================

/// Matrix multiplication with backend selection
/// Returns 0 on success, negative error code on failure
#[no_mangle]
pub extern "C" fn ula_matmul_ex(
    a: *const Matrix,
    b: *const Matrix,
    c: *mut Matrix,
    backend: i32,
) -> i32 {
    if a.is_null() || b.is_null() || c.is_null() {
        return -1;
    }

    let backend_enum = match Backend::try_from(backend) {
        Ok(b) => b,
        Err(_) => return -2,
    };

    let dispatcher = match BackendDispatcher::new(backend_enum) {
        Ok(d) => d,
        Err(_) => return -3,
    };

    let (a, b, c) = unsafe { (&*a, &*b, &mut *c) };

    // Convert to column-major slices
    let a_slice = unsafe { std::slice::from_raw_parts(a.data, a.rows * a.cols) };
    let b_slice = unsafe { std::slice::from_raw_parts(b.data, b.rows * b.cols) };
    let c_slice = unsafe { std::slice::from_raw_parts_mut(c.data, c.rows * c.cols) };

    match dispatcher.matmul(a.rows, b.cols, a.cols, a_slice, b_slice, c_slice) {
        Ok(()) => 0,
        Err(_) => -4,
    }
}

/// QR decomposition with backend selection
/// q_result: output Q matrix (column-major, m × min(m,n))
/// r_result: output R matrix (column-major, min(m,n) × n)
/// Returns 0 on success, negative error code on failure
#[no_mangle]
pub extern "C" fn ula_qr_ex(
    a_data: *const f64,
    m: usize,
    n: usize,
    q_result: *mut f64,
    r_result: *mut f64,
    backend: i32,
) -> i32 {
    if a_data.is_null() || q_result.is_null() || r_result.is_null() {
        return -1;
    }

    let backend_enum = match Backend::try_from(backend) {
        Ok(b) => b,
        Err(_) => return -2,
    };

    let dispatcher = match BackendDispatcher::new(backend_enum) {
        Ok(d) => d,
        Err(_) => return -3,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };

    match dispatcher.qr(m, n, a_slice) {
        Ok((q, r)) => {
            let k = m.min(n);
            let q_out = unsafe { std::slice::from_raw_parts_mut(q_result, m * k) };
            let r_out = unsafe { std::slice::from_raw_parts_mut(r_result, k * n) };
            q_out.copy_from_slice(&q);
            r_out.copy_from_slice(&r);
            0
        }
        Err(_) => -4,
    }
}

/// Cholesky decomposition with backend selection
/// l_result: output L matrix (column-major, n × n, lower triangular)
/// Returns 0 on success, positive if not positive definite, negative for other errors
#[no_mangle]
pub extern "C" fn ula_cholesky_ex(
    a_data: *const f64,
    n: usize,
    l_result: *mut f64,
    backend: i32,
) -> i32 {
    if a_data.is_null() || l_result.is_null() {
        return -1;
    }

    let backend_enum = match Backend::try_from(backend) {
        Ok(b) => b,
        Err(_) => return -2,
    };

    let dispatcher = match BackendDispatcher::new(backend_enum) {
        Ok(d) => d,
        Err(_) => return -3,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, n * n) };

    match dispatcher.cholesky(n, a_slice) {
        Ok(l) => {
            let l_out = unsafe { std::slice::from_raw_parts_mut(l_result, n * n) };
            l_out.copy_from_slice(&l);
            0
        }
        Err(UlaError::NotPositiveDefinite) => 1,
        Err(_) => -4,
    }
}

/// SVD decomposition with backend selection
/// u_result: output U matrix (column-major, m × min(m,n))
/// s_result: output S vector (min(m,n) singular values)
/// vt_result: output Vt matrix (column-major, min(m,n) × n)
/// Returns 0 on success, negative error code on failure
#[no_mangle]
pub extern "C" fn ula_svd_ex(
    a_data: *const f64,
    m: usize,
    n: usize,
    u_result: *mut f64,
    s_result: *mut f64,
    vt_result: *mut f64,
    backend: i32,
) -> i32 {
    if a_data.is_null() || u_result.is_null() || s_result.is_null() || vt_result.is_null() {
        return -1;
    }

    let backend_enum = match Backend::try_from(backend) {
        Ok(b) => b,
        Err(_) => return -2,
    };

    let dispatcher = match BackendDispatcher::new(backend_enum) {
        Ok(d) => d,
        Err(_) => return -3,
    };

    let a_slice = unsafe { std::slice::from_raw_parts(a_data, m * n) };

    match dispatcher.svd(m, n, a_slice) {
        Ok((u, s, vt)) => {
            let k = m.min(n);
            let u_out = unsafe { std::slice::from_raw_parts_mut(u_result, m * k) };
            let s_out = unsafe { std::slice::from_raw_parts_mut(s_result, k) };
            let vt_out = unsafe { std::slice::from_raw_parts_mut(vt_result, k * n) };
            u_out.copy_from_slice(&u);
            s_out.copy_from_slice(&s);
            vt_out.copy_from_slice(&vt);
            0
        }
        Err(_) => -4,
    }
}

/// Linear regression with backend selection
/// Uses backend for underlying QR/Cholesky decomposition
#[no_mangle]
pub extern "C" fn ula_linear_regression_fit_ex(
    x_data: *const f64,
    y_data: *const f64,
    n_rows: usize,
    n_cols: usize,
    method: i32,
    backend: i32,
    result: *mut LinearRegressionResult,
) -> i32 {
    // For now, delegate to the standard function
    // The backend parameter is for future optimization with MKL/CUDA
    let _ = backend;
    ula_linear_regression_fit(x_data, y_data, n_rows, n_cols, method, result)
}

// ============================================================================
// CUDA LIFECYCLE MANAGEMENT
// ============================================================================

/// Initialize CUDA context (optional, context is lazily initialized)
/// Returns 0 on success, -1 if CUDA is not available
#[no_mangle]
pub extern "C" fn ula_cuda_init() -> i32 {
    #[cfg(feature = "cuda")]
    {
        if backend::cuda::is_cuda_available() {
            0
        } else {
            -1
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        -1
    }
}

/// Cleanup CUDA resources
/// Returns 0 on success
#[no_mangle]
pub extern "C" fn ula_cuda_cleanup() -> i32 {
    // cudarc handles cleanup automatically when contexts are dropped
    0
}

/// Check if CUDA is available
/// Returns 1 if available, 0 if not
#[no_mangle]
pub extern "C" fn ula_cuda_available() -> i32 {
    #[cfg(feature = "cuda")]
    {
        if backend::cuda::is_cuda_available() { 1 } else { 0 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

// ============================================================================
// LEGACY CUDA STUB FUNCTIONS (for backward compatibility)
// ============================================================================

#[no_mangle]
pub extern "C" fn cublas_init() -> i32 {
    ula_cuda_init()
}

#[no_mangle]
pub extern "C" fn cublas_cleanup() -> i32 {
    ula_cuda_cleanup()
}

#[no_mangle]
pub extern "C" fn cublas_matmul(a: *const Matrix, b: *const Matrix, c: *mut Matrix) -> i32 {
    #[cfg(feature = "cuda")]
    {
        ula_matmul_ex(a, b, c, Backend::Cuda as i32)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, c);
        -1
    }
}

#[no_mangle]
pub extern "C" fn cublas_matmul_preloaded(
    _d_a: *mut f64, _d_b: *mut f64, _d_c: *mut f64,
    _m: i32, _k: i32, _n: i32,
) -> i32 { -1 }

#[no_mangle]
pub extern "C" fn cuda_malloc(_size: usize) -> *mut f64 { std::ptr::null_mut() }

#[no_mangle]
pub extern "C" fn cuda_free(_ptr: *mut f64) {}

#[no_mangle]
pub extern "C" fn cuda_memcpy_to_device(_dst: *mut f64, _src: *const f64, _size: usize) {}

#[no_mangle]
pub extern "C" fn cuda_memcpy_to_host(_dst: *mut f64, _src: *const f64, _size: usize) {}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn test_matmul_identity() {
        let a = Mat::from_fn(3, 3, |i, j| (i * 3 + j + 1) as f64);
        let identity = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });

        let result = matmul(&a, &identity);

        for i in 0..3 {
            for j in 0..3 {
                assert!((result[(i, j)] - a[(i, j)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_matmul_known_result() {
        let a = Mat::from_fn(2, 2, |i, j| (i * 2 + j + 1) as f64);
        let b = Mat::from_fn(2, 2, |i, j| (i * 2 + j + 5) as f64);

        let result = matmul(&a, &b);

        assert!((result[(0, 0)] - 19.0).abs() < 1e-10);
        assert!((result[(0, 1)] - 22.0).abs() < 1e-10);
        assert!((result[(1, 0)] - 43.0).abs() < 1e-10);
        assert!((result[(1, 1)] - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_simple_linear_regression() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![5.0, 8.0, 11.0, 14.0, 17.0];

        let (intercept, slope, r_squared) = simple_linear_regression(&x, &y);

        assert!((intercept - 2.0).abs() < 1e-10);
        assert!((slope - 3.0).abs() < 1e-10);
        assert!((r_squared - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_backend_availability() {
        let backends = available_backends();
        assert!(backends & (1 << Backend::Faer as u32) != 0, "Faer should always be available");
    }

    #[test]
    fn test_backend_dispatcher() {
        let dispatcher = BackendDispatcher::new(Backend::Faer).unwrap();
        assert_eq!(dispatcher.backend_type(), Backend::Faer);

        // Test matmul through dispatcher
        let a = vec![1.0, 3.0, 2.0, 4.0]; // [[1,2],[3,4]] column-major
        let b = vec![5.0, 7.0, 6.0, 8.0]; // [[5,6],[7,8]] column-major
        let mut c = vec![0.0; 4];

        dispatcher.matmul(2, 2, 2, &a, &b, &mut c).unwrap();

        assert!((c[0] - 19.0).abs() < 1e-10);
        assert!((c[1] - 43.0).abs() < 1e-10);
        assert!((c[2] - 22.0).abs() < 1e-10);
        assert!((c[3] - 50.0).abs() < 1e-10);
    }
}
