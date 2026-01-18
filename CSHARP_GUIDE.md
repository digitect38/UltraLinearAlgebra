# ULA C# User Guide

A comprehensive guide for C# developers using the ULA (Ultra Linear Algebra) library - a high-performance linear algebra library with a Rust backend.

## Table of Contents

1. [Installation & Setup](#installation--setup)
   - [Using ULA Setup Installer](#using-ula-setup-installer)
   - [Manual Setup](#manual-setup)
   - [Using ULA.CS (Single-File Approach)](#using-ulacs-single-file-approach)
   - [Using the Project Creator Batch File](#using-the-project-creator-batch-file)
   - [Project Configuration](#project-configuration)
2. [Quick Start](#quick-start)
3. [Backend Selection](#backend-selection)
4. [Matrix Operations](#matrix-operations)
5. [Matrix Decompositions](#matrix-decompositions)
6. [Linear Solvers](#linear-solvers)
7. [Pseudo-Inverse and Least Squares](#pseudo-inverse-and-least-squares)
8. [Linear Regression](#linear-regression)
9. [Performance Tips](#performance-tips)
10. [Troubleshooting](#troubleshooting)
11. [Complete API Reference](#complete-api-reference)

---

## Installation & Setup

### Using ULA Setup Installer

The easiest way to set up ULA for C# development is using the ULA Setup installer.

#### Step 1: Run the Installer

```
ULA.Setup.exe
```

The installer provides a graphical interface with the following options:

| Option | Description |
|--------|-------------|
| **Installation folder** | Default: `C:\Program Files\ULA` |
| **Add to PATH** | Adds the native library folder to system PATH (recommended) |
| **Create sample project** | Creates a ready-to-run sample project |

#### Step 2: What Gets Installed

After installation, the following structure is created:

```
C:\Program Files\ULA\
├── lib/
│   └── ULA.CSharp.dll       # C# wrapper library (reference this)
├── native/
│   └── ula.dll              # Native Rust library (must be in PATH or output)
├── src/                     # Source files for reference
│   ├── Ula.cs
│   ├── UlaBackend.cs
│   ├── UlaException.cs
│   ├── NativeBindings.cs
│   ├── MatrixHelper.cs
│   └── LinearRegression.cs
├── samples/
│   └── ULA.Sample/          # Sample project (if selected)
│       ├── ULA.Sample.csproj
│       └── Program.cs
├── create-ula-project.bat   # Project creator script
├── install.info             # Installation details
└── uninstall.bat            # Uninstaller script
```

#### Step 3: Reference in Your Project

After installation, add a reference to `ULA.CSharp.dll` in your project:

**Option A: Using Visual Studio**
1. Right-click your project -> Add -> Reference
2. Browse to `C:\Program Files\ULA\lib\ULA.CSharp.dll`
3. Click Add

**Option B: Edit .csproj directly**
```xml
<ItemGroup>
  <Reference Include="ULA.CSharp">
    <HintPath>C:\Program Files\ULA\lib\ULA.CSharp.dll</HintPath>
  </Reference>
</ItemGroup>

<ItemGroup>
  <!-- Ensure native library is copied to output -->
  <ContentWithTargetPath Include="C:\Program Files\ULA\native\ula.dll"
                         TargetPath="ula.dll"
                         CopyToOutputDirectory="PreserveNewest" />
</ItemGroup>
```

---

### Manual Setup

If you prefer to set up ULA manually without the installer:

#### Step 1: Build the Native Library

```bash
cd ula_impl

# Build with Faer backend only (default, always available)
cargo build --release

# Build with CUDA support (requires NVIDIA GPU + CUDA Toolkit)
cargo build --release --features cuda

# Build with Intel MKL support
cargo build --release --features mkl

# Build with all backends
cargo build --release --features cuda,mkl
```

#### Step 2: Copy Files to Your Project

```bash
# Copy the native library
cp ula_impl/target/release/ula.dll your_project/

# Add reference to ULA.CSharp project or copy source files
dotnet add reference ../ULA.CSharp/ULA.CSharp.csproj
```

#### Step 3: Configure Your Project

Ensure `ula.dll` is copied to your output directory. Add to your `.csproj`:

```xml
<ItemGroup>
  <None Include="ula.dll">
    <CopyToOutputDirectory>PreserveNewest</CopyToOutputDirectory>
  </None>
</ItemGroup>
```

---

### Using ULA.CS (Single-File Approach)

For simple projects or when you prefer not to reference an external DLL, you can use the single-file `Ula.cs` approach. This embeds the P/Invoke bindings directly in your project.

#### Step 1: Copy Ula.cs to Your Project

Copy the `Ula.cs` file from the `cs_ula_practice` folder (or create it manually):

```csharp
using System;
using System.Runtime.InteropServices;

public enum UlaBackend
{
    Auto = 0,
    Faer = 1,
    Mkl = 2,
    Cuda = 3
}

public static class Ula
{
    private const string DllName = "ula.dll";

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern int ula_initialize(int backend);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern int ula_get_backend();

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static unsafe extern int ula_gemm(
        double* a_data, double* b_data, double* c_data,
        nuint m, nuint n, nuint k);

    public static UlaBackend CurrentBackend => (UlaBackend)ula_get_backend();

    public static void Initialize(UlaBackend backend)
    {
        int result = ula_initialize((int)backend);
        if (result < 0)
            throw new InvalidOperationException($"Failed to initialize ULA backend: error code {result}");
    }

    public static unsafe void Gemm(double[,] a, double[,] b, double[,] c)
    {
        int m = a.GetLength(0);
        int k = a.GetLength(1);
        int n = b.GetLength(1);

        if (b.GetLength(0) != k)
            throw new ArgumentException("Matrix dimensions do not match for multiplication");
        if (c.GetLength(0) != m || c.GetLength(1) != n)
            throw new ArgumentException("Output matrix has incorrect dimensions");

        // Convert row-major C# arrays to column-major for Rust
        double[] aCol = new double[m * k];
        double[] bCol = new double[k * n];
        double[] cCol = new double[m * n];

        for (int i = 0; i < m; i++)
            for (int j = 0; j < k; j++)
                aCol[i + j * m] = a[i, j];

        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++)
                bCol[i + j * k] = b[i, j];

        fixed (double* aPtr = aCol, bPtr = bCol, cPtr = cCol)
        {
            int result = ula_gemm(aPtr, bPtr, cPtr, (nuint)m, (nuint)n, (nuint)k);
            if (result < 0)
                throw new InvalidOperationException($"Matrix multiplication failed: error code {result}");
        }

        // Convert column-major result back to row-major
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                c[i, j] = cCol[i + j * m];
    }
}
```

#### Step 2: Enable Unsafe Code

Since the single-file approach uses pointers for P/Invoke, you must enable unsafe code in your project:

```xml
<PropertyGroup>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
</PropertyGroup>
```

#### Step 3: Place Native Library

Ensure `ula.dll` is in your output directory or in the system PATH.

#### Step 4: Use in Your Code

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

#### Choosing the Right Approach

| Approach | Use When | API Coverage |
|----------|----------|--------------|
| **ULA.CSharp.dll** | Production use, don't want source files in project | Full API |
| **Project Creator (create-ula-project.bat)** | Quick start, want source files for debugging/customization | Full API |
| **Manual ULA.CS (Single-File)** | Minimal footprint, only need GEMM | GEMM only |

**Recommendation**: Use the **Project Creator** for new projects - it provides the full API with source files you can inspect and modify. Use the DLL approach for larger projects where you prefer compiled dependencies.

#### Using the Project Creator Batch File

After running ULA Setup, you can use the included `create-ula-project.bat` script to quickly create new ULA projects:

**Step 1: Run the Script**

```
C:\Program Files\ULA\create-ula-project.bat
```

Or navigate to the ULA installation folder and double-click `create-ula-project.bat`.

**Step 2: Enter Project Details**

The script will prompt you for:
1. **Project name** - Name of your new project (e.g., `MyMatrixApp`)
2. **Location** - Where to create the project (current directory or custom path)

**Step 3: Project Created**

The script automatically creates a ready-to-run project with the full ULA API:

```
MyMatrixApp/
├── MyMatrixApp.csproj    # Pre-configured project file
├── Program.cs            # Sample code demonstrating ULA features
├── Ula.cs                # Main ULA interface
├── UlaBackend.cs         # Backend enumeration
├── UlaException.cs       # Exception types
├── NativeBindings.cs     # P/Invoke declarations
├── MatrixHelper.cs       # Matrix conversion utilities
├── LinearRegression.cs   # Regression support
└── ula.dll               # Native library
```

This gives you access to the full ULA API including GEMM, QR, SVD, Cholesky, pseudo-inverse, least squares, and linear regression.

**Step 4: Build and Run**

```bash
cd MyMatrixApp
dotnet build
dotnet run
```

**Example Session:**

```
============================================
  ULA Project Creator
  Creates a new C# project with ULA support
============================================

Enter project name: MatrixDemo

Where would you like to create the project?
  [1] Current directory: C:\Projects
  [2] Specify custom path

Enter choice (1 or 2): 1

Creating project: MatrixDemo
Location: C:\Projects\MatrixDemo

Creating project file...
Copying ULA source files...
Copying native library...
Creating Program.cs...

============================================
  Project created successfully!
============================================

Project location: C:\Projects\MatrixDemo

Files created:
  - MatrixDemo.csproj  (project file)
  - Program.cs             (sample code)
  - 7 ULA source files:
    - LinearRegression.cs
    - MatrixHelper.cs
    - NativeBindings.cs
    - Ula.cs
    - UlaBackend.cs
    - UlaException.cs
  - ula.dll                (native library)

To build and run:
  cd "C:\Projects\MatrixDemo"
  dotnet build
  dotnet run
```

---

### Project Configuration

#### Minimal .csproj Configuration

```xml
<Project Sdk="Microsoft.NET.Sdk">

  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
  </PropertyGroup>

  <ItemGroup>
    <Reference Include="ULA.CSharp">
      <HintPath>C:\Program Files\ULA\lib\ULA.CSharp.dll</HintPath>
    </Reference>
  </ItemGroup>

  <ItemGroup>
    <ContentWithTargetPath Include="C:\Program Files\ULA\native\ula.dll"
                           TargetPath="ula.dll"
                           CopyToOutputDirectory="PreserveNewest" />
  </ItemGroup>

</Project>
```

#### Platform Requirements

| Platform | Native Library | Requirements |
|----------|----------------|--------------|
| Windows | `ula.dll` | .NET 8.0+ |
| Linux | `libula.so` | .NET 8.0+ |
| macOS | `libula.dylib` | .NET 8.0+ |

**For CUDA backend:**
- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.x installed
- cuBLAS and cuSOLVER libraries

**For MKL backend:**
- Intel MKL runtime libraries

---

## Quick Start

```csharp
using ULA;

class Program
{
    static void Main()
    {
        // Step 1: Initialize ULA (required, call once at startup)
        if (!Ula.Initialize(UlaBackend.Auto))
        {
            Console.WriteLine("Failed to initialize ULA!");
            return;
        }

        // Step 2: Check what's available
        Console.WriteLine($"Backend: {Ula.CurrentBackend}");
        Console.WriteLine($"Available: {string.Join(", ", Ula.AvailableBackends)}");

        // Step 3: Use the library
        var a = new double[,] { { 1, 2 }, { 3, 4 } };
        var b = new double[,] { { 5, 6 }, { 7, 8 } };
        var c = new double[2, 2];

        Ula.Gemm(a, b, c);

        Console.WriteLine($"Result: [{c[0,0]}, {c[0,1]}; {c[1,0]}, {c[1,1]}]");
        // Output: Result: [19, 22; 43, 50]
    }
}
```

---

## Backend Selection

### Available Backends

| Backend | Enum Value | Description | When to Use |
|---------|------------|-------------|-------------|
| Auto | `UlaBackend.Auto` | Auto-select best available | Default choice |
| Faer | `UlaBackend.Faer` | Pure Rust (always available) | Small matrices, CPU-only |
| MKL | `UlaBackend.Mkl` | Intel Math Kernel Library | Intel CPUs |
| CUDA | `UlaBackend.Cuda` | NVIDIA GPU acceleration | Large matrices (1000+) |

### Initialization

```csharp
// Auto-detect best backend (recommended)
Ula.Initialize(UlaBackend.Auto);

// Force specific backend
Ula.Initialize(UlaBackend.Faer);   // Pure Rust
Ula.Initialize(UlaBackend.Cuda);   // NVIDIA GPU
Ula.Initialize(UlaBackend.Mkl);    // Intel MKL
```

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

### Dynamic Backend Selection

```csharp
void ProcessMatrix(double[,] matrix)
{
    int size = matrix.GetLength(0);

    // Use CUDA for large matrices, Faer for small ones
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

Computes C = A x B:

```csharp
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var b = new double[,] { { 5, 6 }, { 7, 8 } };
var c = new double[2, 2];

Ula.Gemm(a, b, c);
// c = [[19, 22], [43, 50]]
```

### Matrix Dimensions

- A: m x k
- B: k x n
- C: m x n (output)

```csharp
int m = 100, k = 50, n = 75;
var a = new double[m, k];
var b = new double[k, n];
var c = new double[m, n];

// Fill matrices...
Ula.Gemm(a, b, c);
```

### Large Matrix Example

```csharp
// Generate random matrices
var rand = new Random(42);
int size = 1000;

var a = new double[size, size];
var b = new double[size, size];
var c = new double[size, size];

for (int i = 0; i < size; i++)
    for (int j = 0; j < size; j++)
    {
        a[i, j] = rand.NextDouble();
        b[i, j] = rand.NextDouble();
    }

// Multiply (uses selected backend)
Ula.Gemm(a, b, c);
```

---

## Matrix Decompositions

### QR Decomposition

Factorizes A = Q x R where Q is orthogonal and R is upper triangular:

```csharp
var a = new double[,] {
    { 1, 2 },
    { 3, 4 },
    { 5, 6 }
};

var (Q, R) = Ula.QR(a);

// Q: 3x2 orthogonal matrix
// R: 2x2 upper triangular matrix
Console.WriteLine($"Q dimensions: {Q.GetLength(0)}x{Q.GetLength(1)}");
Console.WriteLine($"R dimensions: {R.GetLength(0)}x{R.GetLength(1)}");

// Verify: Q x R = A
```

### Cholesky Decomposition

For symmetric positive definite matrices, factorizes A = L x L^T:

```csharp
// Symmetric positive definite matrix
var spd = new double[,] {
    { 4, 2 },
    { 2, 5 }
};

var L = Ula.Cholesky(spd);

// L: lower triangular matrix
Console.WriteLine($"L[0,0] = {L[0,0]:F4}");  // 2.0
Console.WriteLine($"L[1,0] = {L[1,0]:F4}");  // 1.0
Console.WriteLine($"L[1,1] = {L[1,1]:F4}");  // 2.0
```

**Important**: The input matrix must be symmetric positive definite, otherwise a `UlaException` is thrown.

### SVD Decomposition

Singular Value Decomposition: A = U x S x V^T

```csharp
var a = new double[,] {
    { 1, 2, 3 },
    { 4, 5, 6 }
};

var (U, S, Vt) = Ula.SVD(a);

// U: m x k matrix (left singular vectors)
// S: k-length array (singular values, descending)
// Vt: k x n matrix (right singular vectors, transposed)
// k = min(m, n)

Console.WriteLine($"Singular values: {string.Join(", ", S.Select(x => x.ToString("F4")))}");
```

### Creating a Symmetric Positive Definite Matrix

```csharp
// A x A^T is always SPD for any matrix A
double[,] CreateSPD(double[,] a)
{
    int m = a.GetLength(0);
    int n = a.GetLength(1);
    var result = new double[m, m];

    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
            for (int k = 0; k < n; k++)
                result[i, j] += a[i, k] * a[j, k];

    return result;
}
```

---

## Linear Solvers

### Solve Using QR

Solves A x x = b using QR decomposition (stable, general-purpose):

```csharp
var a = new double[,] {
    { 2, 1 },
    { 1, 3 }
};
var b = new double[] { 5, 6 };

var x = Ula.SolveQR(a, b);

Console.WriteLine($"x = [{x[0]:F4}, {x[1]:F4}]");
// Verify: 2*x[0] + x[1] = 5, x[0] + 3*x[1] = 6
```

### Solve Using Cholesky

For symmetric positive definite matrices (faster but requires SPD):

```csharp
var spd = new double[,] {
    { 4, 2 },
    { 2, 5 }
};
var b = new double[] { 1, 1 };

var x = Ula.SolveCholesky(spd, b);

Console.WriteLine($"x = [{x[0]:F4}, {x[1]:F4}]");
```

### When to Use Which Solver

| Solver | Matrix Type | Speed | Stability |
|--------|-------------|-------|-----------|
| `SolveQR` | Any square matrix | Slower | More stable |
| `SolveCholesky` | Symmetric positive definite | Faster | Less stable |

---

## Pseudo-Inverse and Least Squares

### Moore-Penrose Pseudo-Inverse

Computes A+ such that A x A+ x A = A:

```csharp
// Square matrix
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var pinv = Ula.PseudoInverse(a);

// Verify: pinv x a = I (approximately)

// Rectangular matrix (overdetermined)
var tall = new double[,] {
    { 1, 2 },
    { 3, 4 },
    { 5, 6 }
};
var pinvTall = Ula.PseudoInverse(tall);
// pinvTall: 2x3 matrix (left inverse)

// With custom tolerance for singular values
var pinvCustom = Ula.PseudoInverse(a, tolerance: 1e-10);
```

### Least Squares

Solves min ||A x x - b||:

```csharp
// Fit a line: y = intercept + slope * x
// Using design matrix [1, x]
var a = new double[,] {
    { 1, 1 },   // [1, x_1]
    { 1, 2 },   // [1, x_2]
    { 1, 3 }    // [1, x_3]
};
var b = new double[] { 1, 2, 3 };  // y values

var x = Ula.LeastSquares(a, b);

Console.WriteLine($"Intercept: {x[0]:F4}");  // ~ 0
Console.WriteLine($"Slope: {x[1]:F4}");      // ~ 1
```

---

## Linear Regression

### Simple Linear Regression

For single predictor: y = intercept + slope * x

```csharp
var x = new double[] { 1, 2, 3, 4, 5 };
var y = new double[] { 5, 8, 11, 14, 17 };  // y = 2 + 3x

var (intercept, slope, r2) = Ula.SimpleRegression(x, y);

Console.WriteLine($"Intercept: {intercept:F4}");  // 2.0
Console.WriteLine($"Slope: {slope:F4}");          // 3.0
Console.WriteLine($"R-squared: {r2:F4}");         // 1.0
```

### Multiple Linear Regression

For multiple predictors with full statistics:

```csharp
// y = beta_0 + beta_1*x1 + beta_2*x2
var X = new double[,] {
    { 1, 1 },
    { 2, 1 },
    { 1, 2 },
    { 2, 2 },
    { 3, 3 }
};
var y = new double[] { 6, 8, 9, 11, 16 };  // y = 1 + 2*x1 + 3*x2

using var model = LinearRegression.Fit(X, y, SolveMethod.QR);

// Access results
Console.WriteLine($"R-squared: {model.RSquared:F6}");
Console.WriteLine($"Adjusted R-squared: {model.AdjustedRSquared:F6}");
Console.WriteLine($"Standard Error: {model.StandardError:F6}");
Console.WriteLine($"F-Statistic: {model.FStatistic:F4}");
Console.WriteLine($"Observations: {model.Observations}");

// Coefficients [intercept, beta_1, beta_2, ...]
Console.WriteLine("\nCoefficients:");
for (int i = 0; i < model.Coefficients.Length; i++)
{
    string name = i == 0 ? "(Intercept)" : $"X{i}";
    Console.WriteLine($"  {name}: {model.Coefficients[i]:F4} " +
                     $"(SE: {model.CoefficientStdErrors[i]:F4}, " +
                     $"t: {model.TStatistics[i]:F4})");
}

// Make predictions
var XTest = new double[,] { { 2, 3 }, { 4, 5 } };
var predictions = model.Predict(XTest);
Console.WriteLine($"\nPredictions: [{string.Join(", ", predictions.Select(p => p.ToString("F2")))}]");
```

### Print Summary Table

```csharp
using var model = LinearRegression.Fit(X, y, SolveMethod.QR);
model.PrintSummary();

/* Output:
Linear Regression Summary
==================================================
Observations: 5
R-squared: 1.000000
Adjusted R-squared: 1.000000
Standard Error: 0.000000
F-statistic: Inf

Coefficients:
Name            Estimate    Std.Error     t-value
--------------------------------------------------
(Intercept)     1.000000     0.000000       Inf
X1              2.000000     0.000000       Inf
X2              3.000000     0.000000       Inf
*/
```

### Solver Methods

| Method | Enum | Pros | Cons |
|--------|------|------|------|
| QR | `SolveMethod.QR` | More numerically stable | Slower |
| Cholesky | `SolveMethod.Cholesky` | Faster | Less stable for ill-conditioned data |

```csharp
// Use QR for stability (default, recommended)
using var modelQR = LinearRegression.Fit(X, y, SolveMethod.QR);

// Use Cholesky for speed (if data is well-conditioned)
using var modelChol = LinearRegression.Fit(X, y, SolveMethod.Cholesky);
```

### Memory Management

The `LinearRegression` class allocates native memory. Always dispose properly:

```csharp
// Preferred: using statement
using var model = LinearRegression.Fit(X, y);
// Automatically disposed at end of scope

// Alternative: explicit dispose
var model2 = LinearRegression.Fit(X, y);
try
{
    // Use model...
}
finally
{
    model2.Dispose();
}
```

---

## Performance Tips

### 1. Choose the Right Backend

| Matrix Size | Recommended Backend | Reason |
|-------------|---------------------|--------|
| < 500x500 | Faer | GPU overhead exceeds benefit |
| 500-2000 | Either | Test your specific workload |
| > 2000x2000 | CUDA | GPU parallelism benefits |

### 2. Initialize Once

Minimize backend switching overhead:

```csharp
// Good: Initialize once at startup
Ula.Initialize(UlaBackend.Cuda);
for (int i = 0; i < 1000; i++)
{
    Ula.Gemm(a, b, c);  // Uses CUDA
}

// Bad: Switching every iteration (overhead!)
for (int i = 0; i < 1000; i++)
{
    Ula.Initialize(UlaBackend.Cuda);
    Ula.Gemm(a, b, c);
}
```

### 3. Reuse Output Arrays

Avoid allocations in loops:

```csharp
// Good: Allocate once, reuse
var c = new double[m, n];
for (int i = 0; i < iterations; i++)
{
    Ula.Gemm(a[i], b[i], c);
    ProcessResult(c);
}

// Bad: Allocating in loop
for (int i = 0; i < iterations; i++)
{
    var c = new double[m, n];  // Allocation every iteration!
    Ula.Gemm(a[i], b[i], c);
}
```

### 4. Operation-Specific Backend Recommendations

| Operation | Best Backend | Notes |
|-----------|--------------|-------|
| GEMM (large) | CUDA | Scales well on GPU |
| GEMM (small) | Faer | GPU overhead dominates |
| QR | Faer | CUDA falls back to CPU |
| Cholesky | Faer | CUDA falls back to CPU |
| SVD (small) | Faer | GPU overhead dominates |
| SVD (large) | CUDA | > 3000x3000 benefits from GPU |
| Pseudo-inverse | Context-dependent | Based on underlying SVD |

### 5. Benchmark Data

**Matrix Multiplication (GEMM):**

| Size | Faer | CUDA | Speedup |
|------|------|------|---------|
| 500x500 | 3.27 ms | 3.18 ms | 1.03x |
| 1000x1000 | 19.15 ms | 15.27 ms | 1.25x |
| 2000x2000 | 113.66 ms | 89.97 ms | 1.26x |
| 4000x4000 | 706.00 ms | 533.28 ms | 1.32x |

---

## Troubleshooting

### Common Errors

#### "Failed to initialize ULA library"

```csharp
if (!Ula.Initialize(UlaBackend.Auto))
{
    Console.WriteLine("Check:");
    Console.WriteLine("1. Is ula.dll in the application directory?");
    Console.WriteLine("2. Is the native library path in system PATH?");
    Console.WriteLine("3. Was ULA Setup run with 'Add to PATH' checked?");
}
```

**Solutions:**
1. Run ULA Setup with "Add to PATH" checked
2. Copy `ula.dll` to your output directory
3. Add native library path to `PATH` environment variable

#### "Matrix is not positive definite"

```csharp
// Cholesky requires symmetric positive definite matrix
var notSpd = new double[,] { { 1, 2 }, { 3, 4 } };  // Not SPD

try
{
    var L = Ula.Cholesky(notSpd);
}
catch (UlaException ex)
{
    Console.WriteLine("Use a symmetric positive definite matrix");

    // Create SPD: A * A^T is always SPD
    var spd = MultiplyTranspose(notSpd, notSpd);
}
```

#### "Dimension mismatch"

```csharp
// For multiplication A(m,k) * B(k,n) = C(m,n)
// Inner dimensions must match!

var a = new double[2, 3];  // 2x3
var b = new double[4, 2];  // 4x2 - WRONG! Should be 3xN

// Correct:
var bCorrect = new double[3, 2];  // 3x2 - inner dimension matches
var c = new double[2, 2];         // 2x2 - outer dimensions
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

### Native Library Error Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Matrix is singular or not positive definite |
| 2 | Dimension mismatch |
| 3 | Backend not available |
| Other | Backend-specific error |

### Debugging Tips

```csharp
// Check return values explicitly
int result = NativeLib.ula_gemm(aPtr, bPtr, cPtr, m, n, k);
if (result != 0)
{
    Console.WriteLine($"GEMM failed with error code: {result}");
}

// Verify backend availability before use
Console.WriteLine($"Available backends: {string.Join(", ", Ula.AvailableBackends)}");
Console.WriteLine($"Current backend: {Ula.CurrentBackend}");
Console.WriteLine($"CUDA available: {Ula.IsAvailable(UlaBackend.Cuda)}");
```

---

## Complete API Reference

### Ula Static Class

#### Initialization

| Method | Description |
|--------|-------------|
| `bool Initialize(UlaBackend backend)` | Initialize with specified backend. Returns true on success. |
| `UlaBackend CurrentBackend` | Get the currently active backend. |
| `bool IsAvailable(UlaBackend backend)` | Check if a specific backend is available. |
| `UlaBackend[] AvailableBackends` | Get all available backends. |

#### Matrix Operations

| Method | Description |
|--------|-------------|
| `void Gemm(double[,] a, double[,] b, double[,] c)` | Matrix multiplication: C = A x B |
| `(double[,] Q, double[,] R) QR(double[,] a)` | QR decomposition |
| `double[,] Cholesky(double[,] a)` | Cholesky decomposition (requires SPD matrix) |
| `(double[,] U, double[] S, double[,] Vt) SVD(double[,] a)` | SVD decomposition |

#### Solvers

| Method | Description |
|--------|-------------|
| `double[] SolveQR(double[,] a, double[] b)` | Solve Ax=b using QR |
| `double[] SolveCholesky(double[,] a, double[] b)` | Solve Ax=b using Cholesky (requires SPD) |
| `double[,] PseudoInverse(double[,] a, double tolerance = -1)` | Moore-Penrose pseudo-inverse |
| `double[] LeastSquares(double[,] a, double[] b)` | Least squares solution |
| `(double, double, double) SimpleRegression(double[] x, double[] y)` | Simple linear regression (intercept, slope, R^2) |

### LinearRegression Class

#### Static Methods

| Method | Description |
|--------|-------------|
| `LinearRegression Fit(double[,] x, double[] y)` | Fit using QR decomposition |
| `LinearRegression Fit(double[,] x, double[] y, SolveMethod method)` | Fit using specified solver |

#### Properties

| Property | Type | Description |
|----------|------|-------------|
| `Coefficients` | `double[]` | Regression coefficients [intercept, beta_1, ...] |
| `RSquared` | `double` | Coefficient of determination |
| `AdjustedRSquared` | `double` | Adjusted R-squared |
| `StandardError` | `double` | Standard error of the regression |
| `FStatistic` | `double` | F-statistic for overall significance |
| `CoefficientStdErrors` | `double[]` | Standard errors for each coefficient |
| `TStatistics` | `double[]` | T-statistics for each coefficient |
| `Observations` | `int` | Number of observations |

#### Methods

| Method | Description |
|--------|-------------|
| `double[] Predict(double[,] x)` | Make predictions for new data |
| `void PrintSummary()` | Print formatted model summary |
| `void Dispose()` | Release native resources |

### Enumerations

#### UlaBackend

| Value | Description |
|-------|-------------|
| `Auto` | Auto-detect best available backend |
| `Faer` | Pure Rust implementation (always available) |
| `Mkl` | Intel Math Kernel Library |
| `Cuda` | NVIDIA CUDA acceleration |

#### SolveMethod

| Value | Description |
|-------|-------------|
| `QR` | QR decomposition (more stable, default) |
| `Cholesky` | Cholesky decomposition (faster, less stable) |

---

## Version History

- **v1.0.0**: Initial release with Faer, MKL, and CUDA backends
- ULA Setup installer with GUI
- Complete C# wrapper library

---

## Support

For issues and feature requests, please refer to the project repository.
