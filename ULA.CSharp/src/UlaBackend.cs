namespace ULA;

/// <summary>
/// Backend selection for linear algebra operations
/// </summary>
public enum UlaBackend
{
    /// <summary>Auto-detect best available backend</summary>
    Auto = 0,

    /// <summary>Pure Rust implementation using faer (always available)</summary>
    Faer = 1,

    /// <summary>Intel MKL backend (requires mkl feature)</summary>
    Mkl = 2,

    /// <summary>NVIDIA CUDA backend (requires cuda feature)</summary>
    Cuda = 3,
}

/// <summary>
/// Solver method for linear regression
/// </summary>
public enum SolveMethod
{
    /// <summary>QR decomposition (default) - more numerically stable</summary>
    QR = 0,

    /// <summary>Cholesky decomposition - faster but less stable</summary>
    Cholesky = 1,
}

/// <summary>
/// Pseudo-inverse computation method
/// </summary>
public enum PinvMethod
{
    /// <summary>
    /// Standard SVD-based pseudo-inverse (Moore-Penrose).
    /// A⁺ = V Σ⁺ Uᵀ
    /// </summary>
    SVD = 0,

    /// <summary>
    /// Tikhonov regularization (Ridge regression, default).
    /// A_λ⁺ = (AᵀA + λI)⁻¹ Aᵀ
    /// Better for noisy data (EPD, sensors, etc.)
    /// </summary>
    Tikhonov = 1,
}
