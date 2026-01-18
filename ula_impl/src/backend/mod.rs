//! Backend abstraction for linear algebra operations
//!
//! This module provides a unified interface for different linear algebra backends:
//! - Faer: Pure Rust implementation (always available)
//! - MKL: Intel Math Kernel Library (optional, requires `mkl` feature)
//! - CUDA: NVIDIA GPU acceleration (optional, requires `cuda` feature)

pub mod faer;

#[cfg(feature = "mkl")]
pub mod mkl;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(not(feature = "cuda"))]
pub mod cuda {
    //! Stub module when CUDA is not available
    pub fn is_cuda_available() -> bool {
        false
    }
}

use crate::error::{Backend, UlaError};

/// Trait for linear algebra backend implementations
pub trait LinearAlgebraBackend {
    /// Get the backend type
    fn backend_type(&self) -> Backend;

    /// Matrix multiplication: C = alpha * A * B + beta * C
    /// All matrices are in column-major order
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
    ) -> Result<(), UlaError>;

    /// QR decomposition
    /// Returns (Q, R) matrices in column-major order
    fn qr(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>), UlaError>;

    /// Cholesky decomposition of symmetric positive definite matrix
    /// Returns L such that A = L * L^T
    fn cholesky(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, UlaError>;

    /// Singular Value Decomposition
    /// Returns (U, S, Vt) where A = U * diag(S) * Vt
    fn svd(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), UlaError>;

    /// Solve linear system Ax = b using QR decomposition
    fn solve_qr(&self, m: usize, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError>;

    /// Solve linear system Ax = b using Cholesky decomposition
    /// A must be symmetric positive definite
    fn solve_cholesky(&self, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError>;
}

/// Get the backend implementation for the specified backend type
pub fn get_backend(backend: Backend) -> Result<Box<dyn LinearAlgebraBackend>, UlaError> {
    let resolved = backend.resolve();

    match resolved {
        Backend::Auto => unreachable!("Auto should be resolved"),
        Backend::Faer => Ok(Box::new(faer::FaerBackend::new())),
        Backend::Mkl => {
            #[cfg(feature = "mkl")]
            {
                Ok(Box::new(mkl::MklBackend::new()))
            }
            #[cfg(not(feature = "mkl"))]
            {
                Err(UlaError::BackendNotAvailable(Backend::Mkl))
            }
        }
        Backend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                if cuda::is_cuda_available() {
                    cuda::CudaBackend::new().map(|b| Box::new(b) as Box<dyn LinearAlgebraBackend>)
                } else {
                    Err(UlaError::BackendNotAvailable(Backend::Cuda))
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(UlaError::BackendNotAvailable(Backend::Cuda))
            }
        }
    }
}

/// Dispatcher that routes operations to the appropriate backend
pub struct BackendDispatcher {
    backend: Box<dyn LinearAlgebraBackend>,
}

impl BackendDispatcher {
    /// Create a new dispatcher with the specified backend
    pub fn new(backend: Backend) -> Result<Self, UlaError> {
        Ok(Self {
            backend: get_backend(backend)?,
        })
    }

    /// Get the backend type
    pub fn backend_type(&self) -> Backend {
        self.backend.backend_type()
    }

    /// Matrix multiplication: C = A * B
    pub fn matmul(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f64],
        b: &[f64],
        c: &mut [f64],
    ) -> Result<(), UlaError> {
        self.backend.gemm(m, n, k, 1.0, a, b, 0.0, c)
    }

    /// QR decomposition
    pub fn qr(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>), UlaError> {
        self.backend.qr(m, n, a)
    }

    /// Cholesky decomposition
    pub fn cholesky(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, UlaError> {
        self.backend.cholesky(n, a)
    }

    /// SVD decomposition
    pub fn svd(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), UlaError> {
        self.backend.svd(m, n, a)
    }

    /// Solve linear system using QR
    pub fn solve_qr(&self, m: usize, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError> {
        self.backend.solve_qr(m, n, a, b)
    }

    /// Solve linear system using Cholesky
    pub fn solve_cholesky(&self, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError> {
        self.backend.solve_cholesky(n, a, b)
    }
}
