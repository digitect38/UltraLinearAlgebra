# ULA C# User Guide

This guide provides detailed instructions for C# developers using the ULA (Ultra Linear Algebra) library.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Backend Selection](#backend-selection)
3. [Matrix Operations](#matrix-operations)
4. [Matrix Decompositions](#matrix-decompositions)
5. [Linear Solvers](#linear-solvers)
6. [Pseudo-Inverse and Least Squares](#pseudo-inverse-and-least-squares)
7. [Linear Regression](#linear-regression)
8. [Performance Tips](#performance-tips)
9. [Troubleshooting](#troubleshooting)

---

## Getting Started

### Prerequisites

1. .NET 8.0 or later
2. ULA native library (`ula.dll` on Windows, `libula.so` on Linux)

### Setup

1. Copy the native library to your project directory:
   ```bash
   cp ula_impl/target/release/ula.dll csharp_app/
   ```

2. Reference the wrapper classes from `Program.cs` in your project.

### Quick Start

```csharp
using System;

class Program
{
    static void Main()
    {
        // Initialize ULA with auto-detected backend
        Ula.Initialize(UlaBackend.Auto);

        // Check current backend
        Console.WriteLine($"Using backend: {Ula.CurrentBackend}");

        // Perform matrix multiplication
        var a = new double[,] { { 1, 2 }, { 3, 4 } };
        var b = new double[,] { { 5, 6 }, { 7, 8 } };
        var c = new double[2, 2];

        Ula.Gemm(a, b, c);

        Console.WriteLine($"Result[0,0] = {c[0, 0]}");  // 19
        Console.WriteLine($"Result[1,1] = {c[1, 1]}");  // 50
    }
}
```

---

## Backend Selection

### Available Backends

| Backend | Enum Value | Description |
|---------|------------|-------------|
| Auto | `UlaBackend.Auto` | Automatically select best available |
| Faer | `UlaBackend.Faer` | Pure Rust (always available) |
| MKL | `UlaBackend.Mkl` | Intel Math Kernel Library |
| CUDA | `UlaBackend.Cuda` | NVIDIA GPU acceleration |

### Checking Backend Availability

```csharp
// List all available backends
Console.WriteLine("Available backends:");
foreach (var backend in Ula.AvailableBackends)
{
    Console.WriteLine($"  - {backend}");
}

// Check specific backend
if (Ula.IsAvailable(UlaBackend.Cuda))
{
    Console.WriteLine("CUDA is available!");
    Ula.Initialize(UlaBackend.Cuda);
}
else
{
    Console.WriteLine("CUDA not available, using Faer");
    Ula.Initialize(UlaBackend.Faer);
}

// Check current backend
Console.WriteLine($"Current backend: {Ula.CurrentBackend}");
```

### Backend Selection Strategy

```csharp
// Strategy: Use CUDA for large matrices, Faer for small ones
void ProcessMatrix(double[,] matrix)
{
    int size = matrix.GetLength(0);

    if (size >= 1000 && Ula.IsAvailable(UlaBackend.Cuda))
    {
        Ula.Initialize(UlaBackend.Cuda);
    }
    else
    {
        Ula.Initialize(UlaBackend.Faer);
    }

    // Process matrix...
}
```

---

## Matrix Operations

### Matrix Multiplication (GEMM)

Computes C = A × B:

```csharp
// Using Unified API (recommended)
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var b = new double[,] { { 5, 6 }, { 7, 8 } };
var c = new double[2, 2];

Ula.Gemm(a, b, c);
// c = [[19, 22], [43, 50]]

// Using legacy API with explicit backend
UlaMatrix.Matmul(a, b, c, UlaBackend.Cuda);
```

### Matrix Dimensions

- A: m × k
- B: k × n
- C: m × n (output)

```csharp
int m = 100, k = 50, n = 75;
var a = new double[m, k];
var b = new double[k, n];
var c = new double[m, n];

// Fill matrices...
Ula.Gemm(a, b, c);
```

---

## Matrix Decompositions

### QR Decomposition

Factorizes A = Q × R where Q is orthogonal and R is upper triangular:

```csharp
var a = new double[,] {
    { 1, 2 },
    { 3, 4 },
    { 5, 6 }
};

var (Q, R) = Ula.QR(a);

// Q: 3×2 orthogonal matrix
// R: 2×2 upper triangular matrix
// Verify: Q × R ≈ A

Console.WriteLine($"Q dimensions: {Q.GetLength(0)}×{Q.GetLength(1)}");
Console.WriteLine($"R dimensions: {R.GetLength(0)}×{R.GetLength(1)}");
```

### Cholesky Decomposition

For symmetric positive definite matrices, factorizes A = L × L^T:

```csharp
// Symmetric positive definite matrix
var spd = new double[,] {
    { 4, 2 },
    { 2, 5 }
};

var L = Ula.Cholesky(spd);

// L: lower triangular matrix
// Verify: L × L^T ≈ A
```

**Important**: The input matrix must be symmetric positive definite, otherwise an exception is thrown.

### SVD Decomposition

Singular Value Decomposition: A = U × S × V^T

```csharp
var a = new double[,] {
    { 1, 2, 3 },
    { 4, 5, 6 }
};

var (U, S, Vt) = Ula.SVD(a);

// U: m × k matrix (left singular vectors)
// S: k-length array (singular values, descending)
// Vt: k × n matrix (right singular vectors, transposed)
// k = min(m, n)

Console.WriteLine($"Singular values: {string.Join(", ", S)}");
```

---

## Linear Solvers

### Solve Using QR

Solves A × x = b using QR decomposition:

```csharp
var a = new double[,] {
    { 1, 0 },
    { 0, 1 }
};
var b = new double[] { 3, 4 };

var x = Ula.SolveQR(a, b);
// x = [3, 4]
```

### Solve Using Cholesky

For symmetric positive definite matrices (faster but less stable):

```csharp
var spd = new double[,] {
    { 4, 2 },
    { 2, 5 }
};
var b = new double[] { 1, 1 };

var x = Ula.SolveCholesky(spd, b);
```

---

## Pseudo-Inverse and Least Squares

### Moore-Penrose Pseudo-Inverse

Computes A⁺ such that A × A⁺ × A = A:

```csharp
// Square matrix
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var pinv = Ula.PseudoInverse(a);
// pinv × a ≈ I

// Rectangular matrix (overdetermined)
var tall = new double[,] {
    { 1, 2 },
    { 3, 4 },
    { 5, 6 }
};
var pinvTall = Ula.PseudoInverse(tall);
// pinvTall: 2×3 matrix
// pinvTall × tall ≈ I (left inverse)

// With custom tolerance
var pinvCustom = Ula.PseudoInverse(a, tolerance: 1e-10);
```

### Least Squares

Solves min ‖A × x - b‖:

```csharp
// Fit a line: y = intercept + slope × x
var a = new double[,] {
    { 1, 1 },   // [1, x₁]
    { 1, 2 },   // [1, x₂]
    { 1, 3 }    // [1, x₃]
};
var b = new double[] { 1, 2, 3 };  // y values

var x = Ula.LeastSquares(a, b);
// x[0] = intercept ≈ 0
// x[1] = slope ≈ 1
```

---

## Linear Regression

### Simple Linear Regression

For single predictor: y = intercept + slope × x

```csharp
var x = new double[] { 1, 2, 3, 4, 5 };
var y = new double[] { 5, 8, 11, 14, 17 };  // y = 2 + 3x

var (intercept, slope, r2) = Ula.SimpleRegression(x, y);

Console.WriteLine($"Intercept: {intercept}");  // ≈ 2.0
Console.WriteLine($"Slope: {slope}");          // ≈ 3.0
Console.WriteLine($"R²: {r2}");                // ≈ 1.0
```

### Multiple Linear Regression

For multiple predictors with full statistics:

```csharp
// y = β₀ + β₁×x₁ + β₂×x₂
var X = new double[,] {
    { 1, 1 },
    { 2, 1 },
    { 1, 2 },
    { 2, 2 },
    { 3, 3 }
};
var y = new double[] { 6, 8, 9, 11, 16 };  // y = 1 + 2×x₁ + 3×x₂

using var model = FaerLinearRegression.Fit(X, y, SolveMethod.QR);

// Results
Console.WriteLine($"R²: {model.RSquared}");
Console.WriteLine($"Adjusted R²: {model.AdjustedRSquared}");
Console.WriteLine($"Standard Error: {model.StandardError}");
Console.WriteLine($"F-Statistic: {model.FStatistic}");

// Coefficients [intercept, β₁, β₂, ...]
Console.WriteLine("Coefficients:");
for (int i = 0; i < model.Coefficients.Length; i++)
{
    Console.WriteLine($"  β{i} = {model.Coefficients[i]:F4} " +
                     $"(SE: {model.CoefficientStdErrors[i]:F4}, " +
                     $"t: {model.TStatistics[i]:F4})");
}

// Make predictions
var XTest = new double[,] { { 2, 3 }, { 4, 5 } };
var predictions = model.Predict(XTest);
```

### Solver Methods

| Method | Enum | Pros | Cons |
|--------|------|------|------|
| QR | `SolveMethod.QR` | More numerically stable | Slower |
| Cholesky | `SolveMethod.Cholesky` | Faster | Less stable for ill-conditioned matrices |

```csharp
// Use Cholesky for speed (if matrix is well-conditioned)
using var modelChol = FaerLinearRegression.Fit(X, y, SolveMethod.Cholesky);

// Use QR for stability (default)
using var modelQR = FaerLinearRegression.Fit(X, y, SolveMethod.QR);
```

---

## Performance Tips

### 1. Choose the Right Backend

| Matrix Size | Recommended Backend |
|-------------|---------------------|
| < 500×500 | Faer (CPU overhead of GPU) |
| 500-2000 | Either (test your workload) |
| > 2000×2000 | CUDA (if available) |

### 2. Backend Switching Overhead

Minimize backend switching - initialize once at startup:

```csharp
// Good: Initialize once
Ula.Initialize(UlaBackend.Cuda);
for (int i = 0; i < 1000; i++)
{
    Ula.Gemm(a, b, c);  // Uses CUDA
}

// Bad: Switching every iteration
for (int i = 0; i < 1000; i++)
{
    Ula.Initialize(UlaBackend.Cuda);  // Overhead!
    Ula.Gemm(a, b, c);
}
```

### 3. Memory Layout

ULA uses column-major internally (Fortran style). The C# wrappers handle conversion automatically, but for maximum performance with large matrices, consider pre-converting:

```csharp
// The wrapper handles this automatically, but you can avoid
// repeated conversions by keeping data in column-major format
// for batch operations
```

### 4. Avoid Unnecessary Allocations

Reuse output arrays when possible:

```csharp
// Allocate once
var c = new double[m, n];

// Reuse for multiple operations
for (int i = 0; i < iterations; i++)
{
    Ula.Gemm(a[i], b[i], c);  // Reuses c
    ProcessResult(c);
}
```

### 5. Operation-Specific Recommendations

| Operation | Best Backend | Notes |
|-----------|--------------|-------|
| GEMM (large) | CUDA | Scales well on GPU |
| QR | Faer | CUDA falls back to CPU anyway |
| Cholesky | Faer | CUDA falls back to CPU anyway |
| SVD (small) | Faer | GPU overhead dominates |
| SVD (large) | CUDA | > 3000×3000 benefits from GPU |
| Pseudo-inverse | Context-dependent | Based on SVD backend |

---

## Troubleshooting

### Common Errors

#### "Matrix is not positive definite"

```csharp
// Cholesky requires symmetric positive definite matrix
var notSpd = new double[,] { { 1, 2 }, { 3, 4 } };  // Not SPD

try
{
    var L = Ula.Cholesky(notSpd);
}
catch (Exception ex)
{
    Console.WriteLine("Use a symmetric positive definite matrix");
}

// Create SPD matrix: A × A^T is always SPD
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var spd = Multiply(a, Transpose(a));
```

#### "Dimension mismatch"

```csharp
// Ensure dimensions match for multiplication
var a = new double[2, 3];  // 2×3
var b = new double[4, 2];  // 4×2 - WRONG! Should be 3×something

// Correct:
var b = new double[3, 2];  // 3×2 - matches inner dimension
var c = new double[2, 2];  // 2×2 - outer dimensions
```

#### "CUDA not available"

```csharp
if (!Ula.IsAvailable(UlaBackend.Cuda))
{
    Console.WriteLine("CUDA not available. Check:");
    Console.WriteLine("1. NVIDIA GPU installed?");
    Console.WriteLine("2. CUDA Toolkit 12.x installed?");
    Console.WriteLine("3. Library compiled with --features cuda?");

    // Fall back to Faer
    Ula.Initialize(UlaBackend.Faer);
}
```

### Debugging

Enable verbose output by checking return codes:

```csharp
int result = NativeLib.ula_gemm(aPtr, bPtr, cPtr, m, n, k);
if (result != 0)
{
    Console.WriteLine($"GEMM failed with error code: {result}");
    // 0 = Success
    // 1 = Singular/not positive definite
    // 2 = Dimension mismatch
    // 3 = Backend not available
}
```

### Memory Management

The `FaerLinearRegression` class allocates native memory. Always use `using` or call `Dispose()`:

```csharp
// Good: using statement
using var model = FaerLinearRegression.Fit(X, y);

// Also good: explicit dispose
var model = FaerLinearRegression.Fit(X, y);
try
{
    // Use model...
}
finally
{
    model.Dispose();
}
```

---

## Version History

- **v0.1.0**: Initial release with Faer backend
- **v0.2.0**: Added MKL and CUDA backends
- **v0.3.0**: Added cuSOLVER SVD support for GPU-accelerated pseudo-inverse

---

## Support

For issues and feature requests, please refer to the project repository.
