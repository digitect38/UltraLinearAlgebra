//! Unified error types for ULA library

use std::fmt;

/// Error type for ULA operations
#[derive(Debug, Clone)]
pub enum UlaError {
    /// Invalid dimensions for the operation
    DimensionMismatch {
        expected: (usize, usize),
        got: (usize, usize),
    },
    /// Matrix is singular or nearly singular
    SingularMatrix,
    /// Matrix is not positive definite (Cholesky decomposition failed)
    NotPositiveDefinite,
    /// Not enough observations for the number of predictors
    InsufficientObservations {
        observations: usize,
        predictors: usize,
    },
    /// Invalid input (null pointer, etc.)
    InvalidInput(&'static str),
    /// Backend not available
    BackendNotAvailable(Backend),
    /// CUDA-specific error
    #[cfg(feature = "cuda")]
    CudaError(String),
    /// MKL-specific error
    #[cfg(feature = "mkl")]
    MklError(String),
    /// Generic computation error
    ComputationError(String),
}

impl fmt::Display for UlaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UlaError::DimensionMismatch { expected, got } => {
                write!(f, "Dimension mismatch: expected {:?}, got {:?}", expected, got)
            }
            UlaError::SingularMatrix => write!(f, "Matrix is singular or nearly singular"),
            UlaError::NotPositiveDefinite => {
                write!(f, "Matrix is not positive definite (Cholesky decomposition failed)")
            }
            UlaError::InsufficientObservations { observations, predictors } => {
                write!(
                    f,
                    "Not enough observations ({}) for the number of predictors ({})",
                    observations, predictors
                )
            }
            UlaError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            UlaError::BackendNotAvailable(backend) => {
                write!(f, "Backend {:?} is not available", backend)
            }
            #[cfg(feature = "cuda")]
            UlaError::CudaError(msg) => write!(f, "CUDA error: {}", msg),
            #[cfg(feature = "mkl")]
            UlaError::MklError(msg) => write!(f, "MKL error: {}", msg),
            UlaError::ComputationError(msg) => write!(f, "Computation error: {}", msg),
        }
    }
}

impl std::error::Error for UlaError {}

/// Backend selection for linear algebra operations
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    /// Auto-detect best available backend
    #[default]
    Auto = 0,
    /// Pure Rust implementation using faer (always available)
    Faer = 1,
    /// Intel MKL backend (requires mkl feature)
    Mkl = 2,
    /// NVIDIA CUDA backend (requires cuda feature)
    Cuda = 3,
}

impl Backend {
    /// Check if this backend is available at runtime
    pub fn is_available(&self) -> bool {
        match self {
            Backend::Auto => true,
            Backend::Faer => true,
            Backend::Mkl => cfg!(feature = "mkl"),
            Backend::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    // Check if CUDA is actually available at runtime
                    crate::backend::cuda::is_cuda_available()
                }
                #[cfg(not(feature = "cuda"))]
                {
                    false
                }
            }
        }
    }

    /// Get the best available backend
    pub fn best_available() -> Backend {
        // Priority: CUDA > MKL > Faer
        #[cfg(feature = "cuda")]
        {
            if crate::backend::cuda::is_cuda_available() {
                return Backend::Cuda;
            }
        }
        #[cfg(feature = "mkl")]
        {
            return Backend::Mkl;
        }
        #[allow(unreachable_code)]
        Backend::Faer
    }

    /// Resolve Auto to an actual backend
    pub fn resolve(&self) -> Backend {
        match self {
            Backend::Auto => Backend::best_available(),
            other => *other,
        }
    }
}

impl TryFrom<i32> for Backend {
    type Error = UlaError;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Backend::Auto),
            1 => Ok(Backend::Faer),
            2 => Ok(Backend::Mkl),
            3 => Ok(Backend::Cuda),
            _ => Err(UlaError::InvalidInput("Invalid backend value")),
        }
    }
}

/// Get bitmask of available backends
pub fn available_backends() -> u32 {
    let mut mask = 0u32;
    mask |= 1 << (Backend::Faer as u32); // Faer always available

    #[cfg(feature = "mkl")]
    {
        mask |= 1 << (Backend::Mkl as u32);
    }

    #[cfg(feature = "cuda")]
    {
        if crate::backend::cuda::is_cuda_available() {
            mask |= 1 << (Backend::Cuda as u32);
        }
    }

    mask
}
