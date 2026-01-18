//! Faer backend implementation (Pure Rust)
//!
//! This backend uses the faer crate for linear algebra operations.
//! It is always available and provides a baseline for comparison.

use crate::backend::LinearAlgebraBackend;
use crate::error::{Backend, UlaError};
use faer::Mat;

/// Faer backend for linear algebra operations
pub struct FaerBackend;

impl FaerBackend {
    /// Create a new Faer backend
    pub fn new() -> Self {
        Self
    }
}

impl Default for FaerBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearAlgebraBackend for FaerBackend {
    fn backend_type(&self) -> Backend {
        Backend::Faer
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

        // Convert to faer matrices (column-major)
        let a_mat = Mat::from_fn(m, k, |i, j| a[i + j * m]);
        let b_mat = Mat::from_fn(k, n, |i, j| b[i + j * k]);
        let mut c_mat = Mat::from_fn(m, n, |i, j| c[i + j * m]);

        // Perform matrix multiplication: C = alpha * A * B + beta * C
        faer::linalg::matmul::matmul(
            c_mat.as_mut(),
            a_mat.as_ref(),
            b_mat.as_ref(),
            Some(beta),
            alpha,
            faer::Parallelism::Rayon(0),
        );

        // Copy result back to output array
        for j in 0..n {
            for i in 0..m {
                c[i + j * m] = c_mat[(i, j)];
            }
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

        let a_mat = Mat::from_fn(m, n, |i, j| a[i + j * m]);
        let qr = a_mat.qr();
        let q = qr.compute_thin_q();
        let r = qr.compute_thin_r();

        let k = m.min(n);

        // Convert Q to column-major vector (m x k)
        let mut q_vec = vec![0.0; m * k];
        for j in 0..k {
            for i in 0..m {
                q_vec[i + j * m] = q[(i, j)];
            }
        }

        // Convert R to column-major vector (k x n)
        let mut r_vec = vec![0.0; k * n];
        for j in 0..n {
            for i in 0..k {
                r_vec[i + j * k] = r[(i, j)];
            }
        }

        Ok((q_vec, r_vec))
    }

    fn cholesky(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, UlaError> {
        if a.len() != n * n {
            return Err(UlaError::DimensionMismatch {
                expected: (n, n),
                got: (a.len(), 1),
            });
        }

        // Manual Cholesky decomposition: A = L * L^T
        let mut l = vec![0.0; n * n];

        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i + j * n];
                for k in 0..j {
                    sum -= l[i + k * n] * l[j + k * n];
                }

                if i == j {
                    if sum <= 0.0 {
                        return Err(UlaError::NotPositiveDefinite);
                    }
                    l[i + j * n] = sum.sqrt();
                } else {
                    let l_jj = l[j + j * n];
                    if l_jj.abs() < 1e-14 {
                        return Err(UlaError::SingularMatrix);
                    }
                    l[i + j * n] = sum / l_jj;
                }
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

        let a_mat = Mat::from_fn(m, n, |i, j| a[i + j * m]);
        let svd = a_mat.svd();

        let u = svd.u();
        let s = svd.s_diagonal();
        let v = svd.v();

        let k = m.min(n);

        // Convert U to column-major vector (m x k)
        let mut u_vec = vec![0.0; m * k];
        for j in 0..k {
            for i in 0..m {
                u_vec[i + j * m] = u[(i, j)];
            }
        }

        // Copy singular values
        let mut s_vec = vec![0.0; k];
        for i in 0..k {
            s_vec[i] = s[i];
        }

        // Convert V^T to column-major vector (k x n)
        // Note: faer returns V, not V^T, so we need to transpose
        let mut vt_vec = vec![0.0; k * n];
        for j in 0..n {
            for i in 0..k {
                vt_vec[i + j * k] = v[(j, i)];
            }
        }

        Ok((u_vec, s_vec, vt_vec))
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

        let a_mat = Mat::from_fn(m, n, |i, j| a[i + j * m]);
        let b_mat = Mat::from_fn(m, 1, |i, _| b[i]);

        let qr = a_mat.qr();
        let q = qr.compute_thin_q();
        let r = qr.compute_thin_r();

        // Compute Q^T * b
        let qtb = q.transpose() * &b_mat;

        // Back substitution to solve R * x = Q^T * b
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = qtb[(i, 0)];
            for j in (i + 1)..n {
                sum -= r[(i, j)] * x[j];
            }
            if r[(i, i)].abs() < 1e-14 {
                return Err(UlaError::SingularMatrix);
            }
            x[i] = sum / r[(i, i)];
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

        // Get Cholesky decomposition: A = L * L^T
        let l = self.cholesky(n, a)?;

        // Forward substitution: L * y = b
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[i];
            for j in 0..i {
                sum -= l[i + j * n] * y[j];
            }
            y[i] = sum / l[i + i * n];
        }

        // Back substitution: L^T * x = y
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= l[j + i * n] * x[j];
            }
            x[i] = sum / l[i + i * n];
        }

        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemm() {
        let backend = FaerBackend::new();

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
    fn test_qr() {
        let backend = FaerBackend::new();

        // Simple 3x2 matrix
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (q, r) = backend.qr(3, 2, &a).unwrap();

        // Q should be 3x2, R should be 2x2
        assert_eq!(q.len(), 6);
        assert_eq!(r.len(), 4);

        // Verify Q^T Q = I (orthonormal)
        let mut qtq = vec![0.0; 4];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..3 {
                    qtq[i + j * 2] += q[k + i * 3] * q[k + j * 3];
                }
            }
        }

        assert!((qtq[0] - 1.0).abs() < 1e-10);
        assert!((qtq[3] - 1.0).abs() < 1e-10);
        assert!(qtq[1].abs() < 1e-10);
        assert!(qtq[2].abs() < 1e-10);
    }

    #[test]
    fn test_cholesky() {
        let backend = FaerBackend::new();

        // A = [[4, 2], [2, 5]] - symmetric positive definite
        let a = vec![4.0, 2.0, 2.0, 5.0];
        let l = backend.cholesky(2, &a).unwrap();

        // Verify L * L^T = A
        let mut aat = vec![0.0; 4];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    aat[i + j * 2] += l[i + k * 2] * l[j + k * 2];
                }
            }
        }

        assert!((aat[0] - a[0]).abs() < 1e-10);
        assert!((aat[1] - a[1]).abs() < 1e-10);
        assert!((aat[2] - a[2]).abs() < 1e-10);
        assert!((aat[3] - a[3]).abs() < 1e-10);
    }

    #[test]
    fn test_svd() {
        let backend = FaerBackend::new();

        // Simple 3x2 matrix
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (u, s, vt) = backend.svd(3, 2, &a).unwrap();

        // U should be 3x2, S should be 2, Vt should be 2x2
        assert_eq!(u.len(), 6);
        assert_eq!(s.len(), 2);
        assert_eq!(vt.len(), 4);

        // Verify U * S * Vt = A
        let mut result = vec![0.0; 6];
        for i in 0..3 {
            for j in 0..2 {
                for k in 0..2 {
                    result[i + j * 3] += u[i + k * 3] * s[k] * vt[k + j * 2];
                }
            }
        }

        for i in 0..6 {
            assert!((result[i] - a[i]).abs() < 1e-10, "Mismatch at {}: {} vs {}", i, result[i], a[i]);
        }
    }

    #[test]
    fn test_solve_qr() {
        let backend = FaerBackend::new();

        // Solve [[1, 2], [3, 4]] * x = [5, 11]
        // Solution: x = [1, 2]
        let a = vec![1.0, 3.0, 2.0, 4.0];
        let b = vec![5.0, 11.0];
        let x = backend.solve_qr(2, 2, &a, &b).unwrap();

        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 2.0).abs() < 1e-10);
    }
}
