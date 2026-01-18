//! MKL backend implementation
//!
//! This backend uses Intel Math Kernel Library (MKL) for linear algebra operations.
//! It provides optimized BLAS and LAPACK routines for Intel CPUs.

use crate::backend::LinearAlgebraBackend;
use crate::error::{Backend, UlaError};

// Link to MKL at compile time
extern crate intel_mkl_src;

use cblas::{Layout, Transpose};

/// MKL backend for linear algebra operations
pub struct MklBackend;

impl MklBackend {
    /// Create a new MKL backend
    pub fn new() -> Self {
        Self
    }
}

impl Default for MklBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearAlgebraBackend for MklBackend {
    fn backend_type(&self) -> Backend {
        Backend::Mkl
    }

    fn gemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        b: &[f64],
        beta: f64,
        c: &mut [f64],
    ) -> Result<(), UlaError> {
        // Validate dimensions
        if a.len() != m * k {
            return Err(UlaError::DimensionMismatch {
                expected: (m, k),
                got: (a.len(), 1),
            });
        }
        if b.len() != k * n {
            return Err(UlaError::DimensionMismatch {
                expected: (k, n),
                got: (b.len(), 1),
            });
        }
        if c.len() != m * n {
            return Err(UlaError::DimensionMismatch {
                expected: (m, n),
                got: (c.len(), 1),
            });
        }

        // Use CBLAS dgemm
        // C = alpha * A * B + beta * C
        // A is m x k, B is k x n, C is m x n (all column-major)
        unsafe {
            cblas::dgemm(
                Layout::ColumnMajor,
                Transpose::None,
                Transpose::None,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a,
                m as i32, // leading dimension of A
                b,
                k as i32, // leading dimension of B
                beta,
                c,
                m as i32, // leading dimension of C
            );
        }

        Ok(())
    }

    fn qr(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>), UlaError> {
        if a.len() != m * n {
            return Err(UlaError::DimensionMismatch {
                expected: (m, n),
                got: (a.len(), 1),
            });
        }

        let k = m.min(n);
        let mut a_copy = a.to_vec();
        let mut tau = vec![0.0; k];
        let mut work = vec![0.0; n * 64]; // workspace
        let lwork = work.len() as i32;
        let mut info = 0i32;

        // LAPACK dgeqrf: A = Q * R
        unsafe {
            lapack::dgeqrf(
                m as i32,
                n as i32,
                &mut a_copy,
                m as i32,
                &mut tau,
                &mut work,
                lwork,
                &mut info,
            );
        }

        if info != 0 {
            return Err(UlaError::ComputationError(format!("dgeqrf failed with info={}", info)));
        }

        // Extract R (upper triangular part) - k x n
        let mut r = vec![0.0; k * n];
        for j in 0..n {
            for i in 0..k.min(j + 1) {
                r[i + j * k] = a_copy[i + j * m];
            }
        }

        // Generate Q explicitly using dorgqr - m x k
        let mut q = a_copy;
        let lwork_q = k as i32 * 64;
        let mut work_q = vec![0.0; lwork_q as usize];

        unsafe {
            lapack::dorgqr(
                m as i32,
                k as i32,
                k as i32,
                &mut q,
                m as i32,
                &tau,
                &mut work_q,
                lwork_q,
                &mut info,
            );
        }

        if info != 0 {
            return Err(UlaError::ComputationError(format!("dorgqr failed with info={}", info)));
        }

        // Truncate Q to m x k
        let mut q_out = vec![0.0; m * k];
        for j in 0..k {
            for i in 0..m {
                q_out[i + j * m] = q[i + j * m];
            }
        }

        Ok((q_out, r))
    }

    fn cholesky(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, UlaError> {
        if a.len() != n * n {
            return Err(UlaError::DimensionMismatch {
                expected: (n, n),
                got: (a.len(), 1),
            });
        }

        let mut l = a.to_vec();
        let mut info = 0i32;

        // LAPACK dpotrf: Cholesky factorization A = L * L^T
        // 'L' means lower triangular
        unsafe {
            lapack::dpotrf(
                b'L',
                n as i32,
                &mut l,
                n as i32,
                &mut info,
            );
        }

        if info > 0 {
            return Err(UlaError::NotPositiveDefinite);
        }
        if info < 0 {
            return Err(UlaError::ComputationError(format!("dpotrf failed with info={}", info)));
        }

        // Zero out upper triangular part (dpotrf only writes to lower)
        for j in 0..n {
            for i in 0..j {
                l[i + j * n] = 0.0;
            }
        }

        Ok(l)
    }

    fn svd(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), UlaError> {
        if a.len() != m * n {
            return Err(UlaError::DimensionMismatch {
                expected: (m, n),
                got: (a.len(), 1),
            });
        }

        let k = m.min(n);
        let mut a_copy = a.to_vec();
        let mut s = vec![0.0; k];
        let mut u = vec![0.0; m * k];
        let mut vt = vec![0.0; k * n];
        let mut work = vec![0.0; (3 * k.min(m * n) + m.max(n).max(4 * k * k + 4 * k)).max(1)];
        let lwork = work.len() as i32;
        let mut info = 0i32;

        // LAPACK dgesvd: A = U * S * Vt
        unsafe {
            lapack::dgesvd(
                b'S', // compute thin U
                b'S', // compute thin Vt
                m as i32,
                n as i32,
                &mut a_copy,
                m as i32,
                &mut s,
                &mut u,
                m as i32,
                &mut vt,
                k as i32,
                &mut work,
                lwork,
                &mut info,
            );
        }

        if info != 0 {
            return Err(UlaError::ComputationError(format!("dgesvd failed with info={}", info)));
        }

        Ok((u, s, vt))
    }

    fn solve_qr(&self, m: usize, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError> {
        if a.len() != m * n {
            return Err(UlaError::DimensionMismatch {
                expected: (m, n),
                got: (a.len(), 1),
            });
        }
        if b.len() != m {
            return Err(UlaError::DimensionMismatch {
                expected: (m, 1),
                got: (b.len(), 1),
            });
        }

        let k = m.min(n);
        let mut a_copy = a.to_vec();
        let mut b_copy = b.to_vec();
        let mut tau = vec![0.0; k];
        let mut work = vec![0.0; n * 64];
        let lwork = work.len() as i32;
        let mut info = 0i32;

        // QR factorization
        unsafe {
            lapack::dgeqrf(
                m as i32,
                n as i32,
                &mut a_copy,
                m as i32,
                &mut tau,
                &mut work,
                lwork,
                &mut info,
            );
        }

        if info != 0 {
            return Err(UlaError::ComputationError(format!("dgeqrf failed with info={}", info)));
        }

        // Apply Q^T to b: b = Q^T * b
        unsafe {
            lapack::dormqr(
                b'L', // side
                b'T', // trans = Q^T
                m as i32,
                1,
                k as i32,
                &a_copy,
                m as i32,
                &tau,
                &mut b_copy,
                m as i32,
                &mut work,
                lwork,
                &mut info,
            );
        }

        if info != 0 {
            return Err(UlaError::ComputationError(format!("dormqr failed with info={}", info)));
        }

        // Back substitution to solve R * x = Q^T * b
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = b_copy[i];
            for j in (i + 1)..n {
                sum -= a_copy[i + j * m] * x[j];
            }
            let r_ii = a_copy[i + i * m];
            if r_ii.abs() < 1e-14 {
                return Err(UlaError::SingularMatrix);
            }
            x[i] = sum / r_ii;
        }

        Ok(x)
    }

    fn solve_cholesky(&self, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError> {
        if a.len() != n * n {
            return Err(UlaError::DimensionMismatch {
                expected: (n, n),
                got: (a.len(), 1),
            });
        }
        if b.len() != n {
            return Err(UlaError::DimensionMismatch {
                expected: (n, 1),
                got: (b.len(), 1),
            });
        }

        let mut a_copy = a.to_vec();
        let mut x = b.to_vec();
        let mut info = 0i32;

        // Cholesky factorization
        unsafe {
            lapack::dpotrf(
                b'L',
                n as i32,
                &mut a_copy,
                n as i32,
                &mut info,
            );
        }

        if info > 0 {
            return Err(UlaError::NotPositiveDefinite);
        }
        if info < 0 {
            return Err(UlaError::ComputationError(format!("dpotrf failed with info={}", info)));
        }

        // Solve A * x = b using the Cholesky factorization
        unsafe {
            lapack::dpotrs(
                b'L',
                n as i32,
                1,
                &a_copy,
                n as i32,
                &mut x,
                n as i32,
                &mut info,
            );
        }

        if info != 0 {
            return Err(UlaError::ComputationError(format!("dpotrs failed with info={}", info)));
        }

        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemm() {
        let backend = MklBackend::new();

        // A = [[1, 2], [3, 4]] (column-major: [1, 3, 2, 4])
        // B = [[5, 6], [7, 8]] (column-major: [5, 7, 6, 8])
        // C = A * B = [[19, 22], [43, 50]]
        let a = vec![1.0, 3.0, 2.0, 4.0];
        let b = vec![5.0, 7.0, 6.0, 8.0];
        let mut c = vec![0.0; 4];

        backend.gemm(2, 2, 2, 1.0, &a, &b, 0.0, &mut c).unwrap();

        assert!((c[0] - 19.0).abs() < 1e-10);
        assert!((c[1] - 43.0).abs() < 1e-10);
        assert!((c[2] - 22.0).abs() < 1e-10);
        assert!((c[3] - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_solve_qr() {
        let backend = MklBackend::new();

        // Solve [[1, 2], [3, 4]] * x = [5, 11]
        // Solution: x = [1, 2]
        let a = vec![1.0, 3.0, 2.0, 4.0];
        let b = vec![5.0, 11.0];
        let x = backend.solve_qr(2, 2, &a, &b).unwrap();

        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 2.0).abs() < 1e-10);
    }
}
