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
