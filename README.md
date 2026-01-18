# ULA - Ultra Linear Algebra Library

A high-performance linear algebra library written in Rust with C# interop support. ULA provides multiple backend options including pure Rust (Faer), Intel MKL, and NVIDIA CUDA for GPU acceleration.

## Features

- **Multiple Backends**: Faer (pure Rust), Intel MKL, NVIDIA CUDA
- **Matrix Operations**: Multiplication (GEMM), transpose
- **Matrix Decompositions**: QR, Cholesky, SVD
- **Solvers**: Linear systems (QR/Cholesky), Least squares
- **Advanced**: Moore-Penrose pseudo-inverse, Linear regression
- **C# Interop**: Full P/Invoke bindings for .NET applications

## Project Structure

```
Rust_CS/
├── ula_impl/              # Rust library source
│   ├── src/
│   │   ├── lib.rs         # Main library and FFI exports
│   │   ├── error.rs       # Error types
│   │   └── backend/       # Backend implementations
│   │       ├── mod.rs     # Backend trait
│   │       ├── faer.rs    # Pure Rust backend
│   │       ├── mkl.rs     # Intel MKL backend
│   │       └── cuda.rs    # NVIDIA CUDA backend
│   ├── examples/
│   │   └── benchmark.rs   # Multi-backend benchmark
│   └── Cargo.toml
├── csharp_app/            # C# application
│   ├── Program.cs         # Main program with wrapper classes
│   ├── UlaTests.cs        # Comprehensive test suite
│   └── PinvBenchmark.cs   # Pseudo-inverse benchmark
└── README.md
```

## Building

### Rust Library

```bash
cd ula_impl

# Build with Faer only (default)
cargo build --release

# Build with Intel MKL
cargo build --release --features mkl

# Build with NVIDIA CUDA
cargo build --release --features cuda

# Build with all backends
cargo build --release --features mkl,cuda
```

### C# Application

```bash
cd csharp_app

# Copy the native library
cp ../ula_impl/target/release/ula.dll .

# Build and run
dotnet run --configuration Release

# Run tests
dotnet run --configuration Release -- --test

# Run pseudo-inverse benchmark
dotnet run --configuration Release -- --pinv
```

## Backend Selection

### Available Backends

| Backend | Feature Flag | Description |
|---------|--------------|-------------|
| Faer | (default) | Pure Rust implementation, always available |
| MKL | `mkl` | Intel Math Kernel Library, optimized for Intel CPUs |
| CUDA | `cuda` | NVIDIA GPU acceleration via cuBLAS/cuSOLVER |

### Backend Availability at Runtime

```csharp
// Check available backends
var backends = Ula.AvailableBackends;
foreach (var b in backends)
    Console.WriteLine($"Available: {b}");

// Check specific backend
if (Ula.IsAvailable(UlaBackend.Cuda))
    Console.WriteLine("CUDA is available!");
```

## API Reference

### Unified API (Recommended)

The unified API uses a globally configured backend:

```csharp
// Initialize with a backend (call once at startup)
Ula.Initialize(UlaBackend.Auto);  // Auto-detect best
Ula.Initialize(UlaBackend.Faer);  // Force Faer
Ula.Initialize(UlaBackend.Cuda);  // Force CUDA

// All operations use the selected backend
var c = new double[m, n];
Ula.Gemm(a, b, c);                        // Matrix multiplication
var (Q, R) = Ula.QR(a);                   // QR decomposition
var L = Ula.Cholesky(spd);                // Cholesky decomposition
var (U, S, Vt) = Ula.SVD(a);              // SVD decomposition
var x = Ula.SolveQR(a, b);                // Solve Ax = b
var pinv = Ula.PseudoInverse(a);          // Moore-Penrose inverse
var x = Ula.LeastSquares(a, b);           // Least squares
var (intercept, slope, r2) = Ula.SimpleRegression(x, y);
```

### Legacy API (Per-operation backend)

```csharp
// Specify backend per operation
UlaMatrix.Matmul(a, b, c, UlaBackend.Cuda);
var (Q, R) = UlaQR.Decompose(a, UlaBackend.Faer);
var (U, S, Vt) = UlaSVD.Decompose(a, UlaBackend.Cuda);
```

### Linear Regression

```csharp
// Multiple linear regression with full statistics
using var model = FaerLinearRegression.Fit(X, y, SolveMethod.QR);
Console.WriteLine($"R² = {model.RSquared}");
Console.WriteLine($"Coefficients: {string.Join(", ", model.Coefficients)}");

// Make predictions
var predictions = model.Predict(XTest);

// Simple linear regression (single predictor)
var (intercept, slope, r2) = UlaSimpleRegression.Fit(x, y);
```

## Performance

### Matrix Multiplication (GEMM)

| Size | Faer | CUDA | Speedup |
|------|------|------|---------|
| 500×500 | 3.27 ms | 3.18 ms | 1.03x |
| 1000×1000 | 19.15 ms | 15.27 ms | 1.25x |
| 2000×2000 | 113.66 ms | 89.97 ms | 1.26x |
| 4000×4000 | 706.00 ms | 533.28 ms | 1.32x |

### SVD Decomposition

| Size | Faer | CUDA cuSOLVER | Notes |
|------|------|---------------|-------|
| 200×200 | 6.20 ms | 59.27 ms | GPU overhead dominates |
| 500×500 | 52.07 ms | 132.99 ms | GPU overhead |
| 1000×1000 | 260.77 ms | 360.64 ms | Approaching crossover |

**Note**: cuSOLVER SVD shows benefit only for matrices larger than ~3000×3000 due to GPU transfer overhead.

### Pseudo-Inverse

| Size | Faer | CUDA | Speedup |
|------|------|------|---------|
| 200×200 | 15.28 ms | 54.78 ms | 0.28x |
| 500×500 | 257.36 ms | 300.29 ms | 0.86x |
| 1000×1000 | 2179.79 ms | 2074.46 ms | 1.05x |
| 2000×2000 | 45333.43 ms | 44361.32 ms | 1.02x |

## CUDA Backend Details

The CUDA backend provides:

- **cuBLAS**: GPU-accelerated GEMM (matrix multiplication)
- **cuSOLVER**: GPU-accelerated SVD decomposition
- **Fallback**: QR and Cholesky still use Faer CPU implementation

### When to Use CUDA

| Operation | Recommended for |
|-----------|-----------------|
| GEMM | Matrices >= 1000×1000 |
| SVD | Matrices >= 3000×3000 |
| Pseudo-inverse | Matrices >= 1000×1000 |
| QR/Cholesky | Always use Faer (faster) |

### CUDA Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.x installed
- cuBLAS and cuSOLVER libraries

## Error Handling

```csharp
try
{
    var L = Ula.Cholesky(matrix);
}
catch (Exception ex) when (ex.Message.Contains("not positive definite"))
{
    Console.WriteLine("Matrix must be symmetric positive definite");
}
```

Error codes returned by native functions:
- `0`: Success
- `1`: Matrix is singular or not positive definite
- `2`: Dimension mismatch
- `3`: Backend not available
- Other: Backend-specific error

## License

MIT License

## Contributing

Contributions are welcome! Please ensure:
1. All tests pass: `dotnet run -- --test`
2. Benchmarks don't regress significantly
3. New features include appropriate tests
