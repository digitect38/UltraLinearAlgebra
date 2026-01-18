//! CUDA backend implementation
//!
//! This backend uses NVIDIA CUDA for GPU-accelerated linear algebra operations.
//! It provides cuBLAS for BLAS operations and cuSOLVER for decompositions (SVD, etc.).

use crate::backend::LinearAlgebraBackend;
use crate::error::{Backend, UlaError};

use cudarc::cublas::{CudaBlas, Gemm};
use cudarc::cusolver::sys as cusolver_sys;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtrMut};
use std::sync::Arc;

/// Check if CUDA is available at runtime
pub fn is_cuda_available() -> bool {
    CudaContext::new(0).is_ok()
}

/// CUDA backend for linear algebra operations
pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    cusolver_handle: cusolver_sys::cusolverDnHandle_t,
}

impl CudaBackend {
    /// Create a new CUDA backend
    pub fn new() -> Result<Self, UlaError> {
        let ctx = CudaContext::new(0)
            .map_err(|e| UlaError::CudaError(format!("Failed to initialize CUDA context: {}", e)))?;

        let stream = ctx.default_stream();

        let blas = CudaBlas::new(stream.clone())
            .map_err(|e| UlaError::CudaError(format!("Failed to initialize cuBLAS: {}", e)))?;

        // Initialize cuSOLVER handle
        let mut cusolver_handle: cusolver_sys::cusolverDnHandle_t = std::ptr::null_mut();
        let status = unsafe { cusolver_sys::cusolverDnCreate(&mut cusolver_handle) };
        if status != cusolver_sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
            return Err(UlaError::CudaError(format!(
                "Failed to initialize cuSOLVER: {:?}",
                status
            )));
        }

        // Set cuSOLVER stream to match the default stream
        unsafe {
            let stream_ptr = stream.cu_stream();
            cusolver_sys::cusolverDnSetStream(cusolver_handle, stream_ptr as cusolver_sys::cudaStream_t);
        }

        Ok(Self { ctx, stream, blas, cusolver_handle })
    }

    /// Copy data to device (creates new allocation)
    fn to_device(&self, data: &[f64]) -> Result<CudaSlice<f64>, UlaError> {
        self.stream
            .clone_htod(data)
            .map_err(|e| UlaError::CudaError(format!("Failed to copy to device: {}", e)))
    }

    /// Copy data from device (creates new Vec)
    fn from_device(&self, device_data: &CudaSlice<f64>) -> Result<Vec<f64>, UlaError> {
        self.stream
            .clone_dtoh(device_data)
            .map_err(|e| UlaError::CudaError(format!("Failed to copy from device: {}", e)))
    }

    /// Copy i32 data from device
    fn from_device_i32(&self, device_data: &CudaSlice<i32>) -> Result<Vec<i32>, UlaError> {
        self.stream
            .clone_dtoh(device_data)
            .map_err(|e| UlaError::CudaError(format!("Failed to copy from device: {}", e)))
    }

    /// Allocate zeros on device
    fn alloc_zeros(&self, len: usize) -> Result<CudaSlice<f64>, UlaError> {
        self.stream
            .alloc_zeros::<f64>(len)
            .map_err(|e| UlaError::CudaError(format!("Failed to allocate device memory: {}", e)))
    }

    /// Allocate zeros on device (i32)
    fn alloc_zeros_i32(&self, len: usize) -> Result<CudaSlice<i32>, UlaError> {
        self.stream
            .alloc_zeros::<i32>(len)
            .map_err(|e| UlaError::CudaError(format!("Failed to allocate device memory: {}", e)))
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            cusolver_sys::cusolverDnDestroy(self.cusolver_handle);
        }
    }
}

impl LinearAlgebraBackend for CudaBackend {
    fn backend_type(&self) -> Backend {
        Backend::Cuda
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

        // Copy data to device
        let d_a = self.to_device(a)?;
        let d_b = self.to_device(b)?;
        let mut d_c = self.to_device(c)?;

        // Execute GEMM using cuBLAS
        // C = alpha * A * B + beta * C
        // cuBLAS uses column-major by default
        let cfg = cudarc::cublas::GemmConfig {
            transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            alpha,
            lda: m as i32,
            ldb: k as i32,
            beta,
            ldc: m as i32,
        };

        unsafe {
            self.blas
                .gemm(cfg, &d_a, &d_b, &mut d_c)
                .map_err(|e| UlaError::CudaError(format!("cuBLAS gemm failed: {}", e)))?;
        }

        // Copy result back to host
        let result = self.from_device(&d_c)?;
        c.copy_from_slice(&result);

        Ok(())
    }

    fn qr(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>), UlaError> {
        // Fall back to CPU implementation using faer for QR
        let faer_backend = crate::backend::faer::FaerBackend::new();
        faer_backend.qr(m, n, a)
    }

    fn cholesky(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, UlaError> {
        // Fall back to CPU implementation using faer for Cholesky
        let faer_backend = crate::backend::faer::FaerBackend::new();
        faer_backend.cholesky(n, a)
    }

    fn svd(&self, m: usize, n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), UlaError> {
        // Use cuSOLVER for GPU-accelerated SVD
        let k = m.min(n);

        // Copy input matrix to device
        let mut d_a = self.to_device(a)?;

        // Allocate output arrays on device
        let mut d_s = self.alloc_zeros(k)?;
        let mut d_u = self.alloc_zeros(m * k)?;
        let mut d_vt = self.alloc_zeros(k * n)?;

        // Query workspace size
        let mut lwork: i32 = 0;
        let jobu = b'S' as i8;  // Compute first k columns of U
        let jobvt = b'S' as i8; // Compute first k rows of Vt

        unsafe {
            let status = cusolver_sys::cusolverDnDgesvd_bufferSize(
                self.cusolver_handle,
                m as i32,
                n as i32,
                &mut lwork,
            );
            if status != cusolver_sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
                return Err(UlaError::CudaError(format!(
                    "cusolverDnDgesvd_bufferSize failed: {:?}",
                    status
                )));
            }
        }

        // Allocate workspace
        let mut d_work = self.alloc_zeros(lwork as usize)?;

        // Allocate rwork for complex SVD (not needed for real, but some implementations require it)
        let mut d_rwork = self.alloc_zeros(k.saturating_sub(1).max(1))?;

        // Allocate device info
        let mut d_info = self.alloc_zeros_i32(1)?;

        // Execute SVD - get raw device pointers
        unsafe {
            let (d_a_ptr, _guard_a) = d_a.device_ptr_mut(&self.stream);
            let (d_s_ptr, _guard_s) = d_s.device_ptr_mut(&self.stream);
            let (d_u_ptr, _guard_u) = d_u.device_ptr_mut(&self.stream);
            let (d_vt_ptr, _guard_vt) = d_vt.device_ptr_mut(&self.stream);
            let (d_work_ptr, _guard_work) = d_work.device_ptr_mut(&self.stream);
            let (d_rwork_ptr, _guard_rwork) = d_rwork.device_ptr_mut(&self.stream);
            let (d_info_ptr, _guard_info) = d_info.device_ptr_mut(&self.stream);

            let status = cusolver_sys::cusolverDnDgesvd(
                self.cusolver_handle,
                jobu,
                jobvt,
                m as i32,
                n as i32,
                d_a_ptr as *mut f64,
                m as i32, // lda
                d_s_ptr as *mut f64,
                d_u_ptr as *mut f64,
                m as i32, // ldu
                d_vt_ptr as *mut f64,
                k as i32, // ldvt
                d_work_ptr as *mut f64,
                lwork,
                d_rwork_ptr as *mut f64,
                d_info_ptr as *mut i32,
            );
            if status != cusolver_sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
                return Err(UlaError::CudaError(format!(
                    "cusolverDnDgesvd failed: {:?}",
                    status
                )));
            }
        }

        // Synchronize to ensure computation is complete
        self.stream.synchronize()
            .map_err(|e| UlaError::CudaError(format!("Stream sync failed: {}", e)))?;

        // Check info
        let info = self.from_device_i32(&d_info)?;
        if info[0] != 0 {
            return Err(UlaError::CudaError(format!(
                "cusolverDnDgesvd computation failed with info = {}",
                info[0]
            )));
        }

        // Copy results back to host
        let u = self.from_device(&d_u)?;
        let s = self.from_device(&d_s)?;
        let vt = self.from_device(&d_vt)?;

        Ok((u, s, vt))
    }

    fn solve_qr(&self, m: usize, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError> {
        // Fall back to CPU implementation
        let faer_backend = crate::backend::faer::FaerBackend::new();
        faer_backend.solve_qr(m, n, a, b)
    }

    fn solve_cholesky(&self, n: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, UlaError> {
        // Fall back to CPU implementation
        let faer_backend = crate::backend::faer::FaerBackend::new();
        faer_backend.solve_cholesky(n, a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_available() {
        // This test just checks if we can query CUDA availability
        let available = is_cuda_available();
        println!("CUDA available: {}", available);
    }

    #[test]
    fn test_gemm() {
        if !is_cuda_available() {
            println!("CUDA not available, skipping test");
            return;
        }

        let backend = CudaBackend::new().unwrap();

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
    fn test_svd() {
        if !is_cuda_available() {
            println!("CUDA not available, skipping test");
            return;
        }

        let backend = CudaBackend::new().unwrap();

        // Simple 2x2 matrix (column-major)
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let (u, s, vt) = backend.svd(2, 2, &a).unwrap();

        // Check that singular values are positive and sorted in descending order
        assert!(s[0] >= s[1]);
        assert!(s[0] > 0.0);
        println!("Singular values: {:?}", s);
        println!("U: {:?}", u);
        println!("Vt: {:?}", vt);
    }
}
