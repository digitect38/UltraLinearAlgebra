# ULA.CSharp

C# wrapper for the ULA (Ultra Linear Algebra) library - a high-performance linear algebra library with Rust backend.

## Quick Setup

### 1. Copy Native Library

Copy `ula.dll` to the `native` folder:

```bash
# From the ula_impl directory, build and copy
cd ../ula_impl
cargo build --release --features cuda
cp target/release/ula.dll ../ULA.CSharp/native/
```

### 2. Add Reference to Your Project

```bash
# Add project reference
dotnet add reference ../ULA.CSharp/ULA.CSharp.csproj

# Or copy the source files directly
```

### 3. Use in Your Code

```csharp
using ULA;

// Initialize with auto-detected backend
Ula.Initialize(UlaBackend.Auto);

// Check available backends
Console.WriteLine($"Available: {string.Join(", ", Ula.AvailableBackends)}");
Console.WriteLine($"Current: {Ula.CurrentBackend}");

// Matrix multiplication
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var b = new double[,] { { 5, 6 }, { 7, 8 } };
var c = new double[2, 2];
Ula.Gemm(a, b, c);

// QR decomposition
var (Q, R) = Ula.QR(a);

// SVD decomposition
var (U, S, Vt) = Ula.SVD(a);

// Pseudo-inverse
var pinv = Ula.PseudoInverse(a);

// Linear regression
using var model = LinearRegression.Fit(X, y, SolveMethod.QR);
Console.WriteLine($"R² = {model.RSquared}");
model.PrintSummary();
```

## API Reference

### Backend Selection

```csharp
// Initialize (call once at startup)
Ula.Initialize(UlaBackend.Auto);   // Auto-detect best
Ula.Initialize(UlaBackend.Faer);   // Pure Rust (always available)
Ula.Initialize(UlaBackend.Cuda);   // NVIDIA CUDA

// Check availability
bool hasCuda = Ula.IsAvailable(UlaBackend.Cuda);
UlaBackend current = Ula.CurrentBackend;
```

### Matrix Operations

| Method | Description |
|--------|-------------|
| `Ula.Gemm(a, b, c)` | Matrix multiplication C = A × B |
| `Ula.QR(a)` | QR decomposition → (Q, R) |
| `Ula.Cholesky(a)` | Cholesky decomposition → L |
| `Ula.SVD(a)` | SVD decomposition → (U, S, Vt) |
| `Ula.SolveQR(a, b)` | Solve Ax=b using QR |
| `Ula.SolveCholesky(a, b)` | Solve Ax=b using Cholesky |
| `Ula.PseudoInverse(a)` | Moore-Penrose pseudo-inverse |
| `Ula.LeastSquares(a, b)` | Least squares solution |
| `Ula.SimpleRegression(x, y)` | Simple linear regression |

### Linear Regression

```csharp
// Multiple linear regression with statistics
using var model = LinearRegression.Fit(X, y, SolveMethod.QR);

// Access results
Console.WriteLine($"R² = {model.RSquared}");
Console.WriteLine($"Adjusted R² = {model.AdjustedRSquared}");
Console.WriteLine($"Coefficients: {string.Join(", ", model.Coefficients)}");

// Make predictions
double[] predictions = model.Predict(XTest);

// Print summary table
model.PrintSummary();
```

## File Structure

```
ULA.CSharp/
├── ULA.CSharp.csproj      # Project file
├── README.md              # This file
├── native/
│   └── ula.dll            # Native library (copy here)
└── src/
    ├── Ula.cs             # Main unified API
    ├── UlaBackend.cs      # Enums (UlaBackend, SolveMethod)
    ├── UlaException.cs    # Exception class
    ├── NativeBindings.cs  # P/Invoke declarations
    ├── MatrixHelper.cs    # Matrix utilities
    └── LinearRegression.cs # Regression model
```

## Building Native Library

```bash
cd ula_impl

# Faer only (default)
cargo build --release

# With CUDA support
cargo build --release --features cuda

# With Intel MKL
cargo build --release --features mkl

# All backends
cargo build --release --features cuda,mkl
```

## Requirements

- .NET 8.0 or later
- Native library built for your platform:
  - Windows: `ula.dll`
  - Linux: `libula.so`
  - macOS: `libula.dylib`
- For CUDA: NVIDIA GPU with CUDA 12.x
- For MKL: Intel MKL runtime

## License

MIT License
