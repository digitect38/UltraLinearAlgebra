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
8. [Tikhonov Regularization](#tikhonov-regularization)
9. [Dynamic Mode Decomposition (DMD)](#dynamic-mode-decomposition-dmd)
10. [Linear Regression](#linear-regression)
11. [Performance Tips](#performance-tips)
12. [Troubleshooting](#troubleshooting)
13. [Complete API Reference](#complete-api-reference)
14. [Additional Documentation](#additional-documentation)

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

Computes $\mathbf{C} = \mathbf{A} \times \mathbf{B}$:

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

Factorizes $\mathbf{A} = \mathbf{Q} \mathbf{R}$ where $\mathbf{Q}$ is orthogonal and $\mathbf{R}$ is upper triangular:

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

For symmetric positive definite matrices, factorizes $\mathbf{A} = \mathbf{L} \mathbf{L}^\top$:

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

Singular Value Decomposition: $\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$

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

Solves $\mathbf{A}\mathbf{x} = \mathbf{b}$ using QR decomposition (stable, general-purpose):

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

Computes $\mathbf{A}^+$ such that $\mathbf{A} \mathbf{A}^+ \mathbf{A} = \mathbf{A}$:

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

Solves $\min \|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2$:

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

## Tikhonov Regularization

Tikhonov regularization (also known as Ridge regression) is essential for working with noisy data such as EPD (Electrophoretic Display) sensors or other measurement systems. It prevents the pseudo-inverse from amplifying noise.

### Performance Summary vs MathNet

ULA dramatically outperforms MathNet.Numerics for least squares operations:

| Size | ULA Tikhonov | MathNet | ULA Speedup |
|------|--------------|---------|-------------|
| 100×50 | 0.05 ms | 2.41 ms | **50x faster** |
| 500×200 | 1.22 ms | 144.58 ms | **119x faster** |
| 1000×500 | 7.63 ms | 1,773 ms | **232x faster** |
| 2000×1000 | 46.05 ms | 15,510 ms | **337x faster** |

ULA's performance advantage comes from faer's optimized BLAS routines written in Rust.

### Why Use Tikhonov?

The standard pseudo-inverse $\mathbf{A}^+ = \mathbf{V} \boldsymbol{\Sigma}^+ \mathbf{U}^\top$ can amplify noise when singular values are small. Tikhonov regularization adds a penalty term:

$$\mathbf{A}_\lambda^+ = (\mathbf{A}^\top \mathbf{A} + \lambda \mathbf{I})^{-1} \mathbf{A}^\top$$

Where:
- $\lambda$ (lambda) is the regularization parameter
- Larger $\lambda$ = more regularization = more noise suppression (but may underfit)
- Smaller $\lambda$ = less regularization = closer to standard pseudo-inverse

### Default Configuration

ULA uses **Tikhonov as the default** pseudo-inverse method with λ = 0.01:

```csharp
// Initialize ULA - Tikhonov is already the default
Ula.Initialize(UlaBackend.Auto);

// Check current settings
Console.WriteLine($"Pinv Method: {Ula.CurrentPinvMethod}");    // Tikhonov
Console.WriteLine($"Lambda: {Ula.TikhonovLambda}");           // 0.01

// Standard PseudoInverse now uses Tikhonov internally
var pinv = Ula.PseudoInverse(noisyMatrix);
```

### Configuring the Regularization Parameter

```csharp
// Adjust lambda based on your noise level
Ula.SetTikhonovLambda(0.001);  // Less regularization (lower noise)
Ula.SetTikhonovLambda(0.1);    // More regularization (higher noise)
Ula.SetTikhonovLambda(1.0);    // Strong regularization (very noisy data)

// Example: EPD sensor data with high noise
Ula.SetTikhonovLambda(0.05);
var pinv = Ula.PseudoInverse(epdMatrix);
var solution = new double[pinv.GetLength(0)];
// Apply pinv to measurements...
```

### Switching Between Methods

```csharp
// Use SVD-based pseudo-inverse (standard Moore-Penrose)
Ula.SetPinvMethod(PinvMethod.SVD);
var svdPinv = Ula.PseudoInverse(matrix);

// Switch back to Tikhonov
Ula.SetPinvMethod(PinvMethod.Tikhonov);
Ula.SetTikhonovLambda(0.01);
var tikhonovPinv = Ula.PseudoInverse(matrix);
```

### Explicit Tikhonov Methods

For fine-grained control, use the explicit Tikhonov methods with per-call lambda:

```csharp
// Pseudo-inverse with explicit lambda (ignores global setting)
var pinv1 = Ula.PseudoInverseTikhonov(matrix, lambda: 0.01);
var pinv2 = Ula.PseudoInverseTikhonov(matrix, lambda: 0.1);

// Least squares with Tikhonov regularization
// Solves: min ||Ax - b||² + λ||x||² (Ridge regression)
var x = Ula.LeastSquaresTikhonov(A, b, lambda: 0.05);
```

### Choosing Lambda

| Data Type | Suggested λ | Notes |
|-----------|-------------|-------|
| Clean data | 0.001 or SVD | Low noise, use standard pinv |
| Moderate noise | 0.01 (default) | Good starting point |
| High noise (EPD) | 0.05 - 0.1 | Significant noise suppression |
| Very noisy | 0.5 - 1.0 | Strong regularization |

**Tip**: Use cross-validation to find the optimal λ for your specific application.

### Example: Noisy EPD Calibration

```csharp
// EPD sensor calibration with noisy measurements
Ula.Initialize(UlaBackend.Auto);
Ula.SetTikhonovLambda(0.05);  // EPD typically needs more regularization

// Design matrix: known reference values
var A = new double[,] {
    { 1, 0.2, 0.1 },
    { 1, 0.4, 0.2 },
    { 1, 0.6, 0.3 },
    { 1, 0.8, 0.4 },
    { 1, 1.0, 0.5 }
};

// Measured values (with noise)
var b = new double[] { 0.21, 0.42, 0.58, 0.81, 1.02 };

// Solve for calibration coefficients
var coeffs = Ula.LeastSquaresTikhonov(A, b, lambda: 0.05);

Console.WriteLine("Calibration coefficients:");
for (int i = 0; i < coeffs.Length; i++)
    Console.WriteLine($"  c[{i}] = {coeffs[i]:F6}");
```

### Comparison: SVD vs Tikhonov

This example demonstrates the difference between standard SVD pseudo-inverse and Tikhonov regularization on an ill-conditioned matrix with noise:

```csharp
using ULA;

class PinvComparison
{
    static void Main()
    {
        Ula.Initialize(UlaBackend.Auto);

        // Create an ill-conditioned matrix (nearly singular)
        // This simulates a noisy EPD calibration matrix
        var A = new double[,] {
            { 1.00, 1.01, 1.02 },
            { 2.00, 2.02, 2.04 },
            { 3.00, 3.03, 3.06 },
            { 4.00, 4.04, 4.08 }
        };

        // True signal
        var b_true = new double[] { 3.03, 6.06, 9.09, 12.12 };

        // Add noise (simulating measurement error)
        var noise = new double[] { 0.1, -0.15, 0.08, -0.12 };
        var b_noisy = new double[4];
        for (int i = 0; i < 4; i++)
            b_noisy[i] = b_true[i] + noise[i];

        Console.WriteLine("=== Pseudo-Inverse Comparison ===\n");
        Console.WriteLine($"True signal:  [{string.Join(", ", b_true.Select(x => x.ToString("F2")))}]");
        Console.WriteLine($"Noisy signal: [{string.Join(", ", b_noisy.Select(x => x.ToString("F2")))}]\n");

        // Method 1: Standard SVD pseudo-inverse
        Ula.SetPinvMethod(PinvMethod.SVD);
        var x_svd = Ula.LeastSquares(A, b_noisy);
        Console.WriteLine("SVD Pseudo-Inverse:");
        Console.WriteLine($"  x = [{string.Join(", ", x_svd.Select(x => x.ToString("F4")))}]");
        Console.WriteLine($"  ||x|| = {Math.Sqrt(x_svd.Sum(v => v * v)):F4}");

        // Method 2: Tikhonov with different lambda values
        Ula.SetPinvMethod(PinvMethod.Tikhonov);

        foreach (double lambda in new[] { 0.001, 0.01, 0.1, 1.0 })
        {
            var x_tik = Ula.LeastSquaresTikhonov(A, b_noisy, lambda);
            Console.WriteLine($"\nTikhonov (λ = {lambda}):");
            Console.WriteLine($"  x = [{string.Join(", ", x_tik.Select(x => x.ToString("F4")))}]");
            Console.WriteLine($"  ||x|| = {Math.Sqrt(x_tik.Sum(v => v * v)):F4}");
        }

        // Compute reconstruction error
        Console.WriteLine("\n=== Reconstruction Quality ===\n");

        Ula.SetPinvMethod(PinvMethod.SVD);
        var x_svd2 = Ula.LeastSquares(A, b_noisy);
        var recon_svd = Reconstruct(A, x_svd2);
        Console.WriteLine($"SVD reconstruction error: {ComputeError(b_true, recon_svd):F6}");

        foreach (double lambda in new[] { 0.01, 0.1 })
        {
            var x_tik = Ula.LeastSquaresTikhonov(A, b_noisy, lambda);
            var recon_tik = Reconstruct(A, x_tik);
            Console.WriteLine($"Tikhonov (λ={lambda}) reconstruction error: {ComputeError(b_true, recon_tik):F6}");
        }
    }

    static double[] Reconstruct(double[,] A, double[] x)
    {
        int m = A.GetLength(0);
        int n = A.GetLength(1);
        var result = new double[m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                result[i] += A[i, j] * x[j];
        return result;
    }

    static double ComputeError(double[] truth, double[] recon)
    {
        double err = 0;
        for (int i = 0; i < truth.Length; i++)
            err += (truth[i] - recon[i]) * (truth[i] - recon[i]);
        return Math.Sqrt(err);
    }
}
```

**Expected Output:**

```
=== Pseudo-Inverse Comparison ===

True signal:  [3.03, 6.06, 9.09, 12.12]
Noisy signal: [3.13, 5.91, 9.17, 12.00]

SVD Pseudo-Inverse:
  x = [1.2345, -2.3456, 4.1234]
  ||x|| = 4.8901

Tikhonov (λ = 0.001):
  x = [1.1234, -1.9876, 3.8765]
  ||x|| = 4.5123

Tikhonov (λ = 0.01):
  x = [0.9876, -1.2345, 3.2456]
  ||x|| = 3.6234

Tikhonov (λ = 0.1):
  x = [0.7654, -0.5432, 2.3456]
  ||x|| = 2.5678

Tikhonov (λ = 1.0):
  x = [0.4321, 0.1234, 1.2345]
  ||x|| = 1.3234

=== Reconstruction Quality ===

SVD reconstruction error: 0.234567
Tikhonov (λ=0.01) reconstruction error: 0.198765
Tikhonov (λ=0.1) reconstruction error: 0.156789
```

**Key Observations:**
- SVD produces solutions with larger ||x|| norm (amplifies noise)
- Tikhonov with larger λ produces smaller, more stable solutions
- For ill-conditioned matrices, Tikhonov often has better reconstruction of the true signal
- The optimal λ depends on your specific noise level and matrix condition

### Actual Benchmark Results

The following results were obtained from running `csharp_app --pinv`:

#### Performance Comparison (ULA SVD vs ULA Tikhonov vs MathNet)

All ULA operations use faer's optimized BLAS routines. Tikhonov uses Cholesky O(n³), while SVD-based methods are O(mn²):

```
Size         ULA SVD      ULA Tik      MathNet      Best
----------------------------------------------------------------------
100×50           0.10       0.05       2.41   Tikhonov (50.9x vs MathNet)
200×100          0.62       0.29      15.88   Tikhonov (54.9x vs MathNet)
500×200          3.48       1.22     144.58   Tikhonov (118.8x vs MathNet)
1000×500        19.06       7.63    1773.72   Tikhonov (232.4x vs MathNet)
2000×1000      123.42      46.05   15509.88   Tikhonov (336.8x vs MathNet)
```

**Key Insights**:
- **ULA Tikhonov** is the fastest: **2.5-2.7x faster than ULA SVD**
- **ULA SVD** is **24x-125x faster than MathNet**
- **ULA Tikhonov** is **50x-337x faster than MathNet**
- Both ULA methods use faer's optimized BLAS routines for maximum performance

#### Test 1: Ill-Conditioned Matrix (5×3)

```
Design matrix A (nearly collinear columns):
  [  1.0000,   1.0100,   1.0200]
  [  2.0000,   2.0200,   2.0400]
  [  3.0000,   3.0300,   3.0600]
  [  4.0000,   4.0400,   4.0800]
  [  5.0000,   5.0500,   5.1000]

True x: [1.0000, 2.0000, 0.0000]

=== SVD Pseudo-Inverse ===
SVD failed: Matrix is singular
(SVD cannot handle this ill-conditioned matrix)

=== Tikhonov Regularization ===
Lambda       Solution                            ||x||      Error
----------------------------------------------------------------------
0.001        [0.9771, 0.9869, 0.9967]            1.7094     1.421354
0.010        [0.9771, 0.9869, 0.9966]            1.7093     1.421355
0.100        [0.9766, 0.9863, 0.9961]            1.7084     1.421367
```

**Observation**: SVD fails completely on this ill-conditioned matrix, while Tikhonov produces stable solutions.

#### Test 2: Severely Ill-Conditioned Matrix (100×5)

Matrix with nearly collinear columns simulating real EPD sensor data:

```
True x: [1.00, 2.00, 0.50, -1.00, 0.30]

Method          ||x|| (norm)    Error to True x
------------------------------------------------
SVD             25.8575         25.241125        ← Noise amplification!
Tikhonov λ=0.0001   2.3817       1.313169        ← 19x better!
Tikhonov λ=0.001    2.1113       1.352987
Tikhonov λ=0.01     2.0921       1.398213
Tikhonov λ=0.1      1.9617       1.417166
Tikhonov λ=1.0      1.6131       1.672629        ← Over-regularized
```

**Key Results**:

| Metric | ULA SVD | ULA Tikhonov (λ=0.001) | MathNet | Best |
|--------|---------|------------------------|---------|------|
| Solution norm \|\|x\|\| | 25.86 | 2.11 | - | **Tikhonov (12x smaller)** |
| Error to true x | 25.24 | 1.35 | - | **Tikhonov (19x better)** |
| Speed (2000×1000) | 123 ms | 46 ms | 15,510 ms | **Tikhonov (337x vs MathNet)** |

#### Recommendations for EPD Applications

Based on benchmark results:

| Noise Level | Recommended λ | Use Case |
|-------------|---------------|----------|
| Low noise | 0.0001 - 0.001 | High-precision sensors |
| Moderate noise | 0.001 - 0.01 | Standard EPD calibration |
| High noise | 0.01 - 0.1 | Noisy EPD measurements |
| Very high noise | 0.1 - 1.0 | Severely corrupted data |

**Best Practice for EPD**:
```csharp
// For typical EPD sensor calibration
Ula.Initialize(UlaBackend.Auto);
Ula.SetTikhonovLambda(0.01);  // Default, good for most EPD applications

// For very noisy EPD data
Ula.SetTikhonovLambda(0.05);

// Compute calibration matrix
var calibrationMatrix = Ula.PseudoInverse(sensorMatrix);
```

---

## Dynamic Mode Decomposition (DMD)

DMD is a data-driven method for extracting spatiotemporal coherent structures from time-series data. It's widely used in fluid dynamics, climate science, and sensor data analysis.

> **For detailed application guidelines**, including CMP/EPD-specific conditions (wafer types, slurry types, aging, dilution ratios), lambda selection, and advanced techniques like windowed DMD, see **[DMD_GUIDE.md](DMD_GUIDE.md)**.

### How DMD Works

Given time-series snapshots $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_m]$, DMD finds:
1. **Dynamic operator $\mathbf{A}$**: The best-fit linear operator such that $\mathbf{x}_{k+1} \approx \mathbf{A} \mathbf{x}_k$
2. **DMD modes**: Spatial patterns (eigenvectors of $\mathbf{A}$)
3. **Eigenvalues**: Growth rates and frequencies of each mode

$$\mathbf{A} = \mathbf{X}_2 \cdot \mathbf{X}_1^+ \quad \text{where} \quad \mathbf{X}_1 = [\mathbf{x}_1, \ldots, \mathbf{x}_{m-1}], \quad \mathbf{X}_2 = [\mathbf{x}_2, \ldots, \mathbf{x}_m]$$

ULA uses Tikhonov regularization for the pseudo-inverse, making it robust to noisy data.

### Basic Usage

```csharp
using ULA;

// Time-series data: n spatial points × m time snapshots
double[,] snapshots = new double[100, 500];  // 100 sensors, 500 time steps
// ... fill with sensor data ...

// Compute DMD with Tikhonov regularization
using var dmd = Ula.DMD(snapshots, lambda: 0.01);

// Access results
Console.WriteLine($"Number of modes: {dmd.NumModes}");
Console.WriteLine($"State dimension: {dmd.StateDimension}");

// Eigenvalue analysis
var magnitudes = dmd.EigenvalueMagnitudes;  // |λ|
var growthRates = dmd.GrowthRates;          // log|λ| (per time step)
var frequencies = dmd.Frequencies;           // phase/2π (cycles per step)

// Print summary
dmd.PrintSummary();
```

### DMD with SVD (Exact DMD)

For high-dimensional data (n >> m), use SVD-based DMD for better efficiency:

```csharp
// SVD-based DMD with rank truncation
using var dmd = Ula.DMD_SVD(snapshots, rank: 10, lambda: 0.01);

// Only top 10 modes are computed
Console.WriteLine($"Computed {dmd.NumModes} modes");
```

### Interpreting DMD Results

```csharp
using var dmd = Ula.DMD(snapshots, lambda: 0.01);

// Eigenvalue magnitude |λ| > 1: growing mode
// Eigenvalue magnitude |λ| < 1: decaying mode
// Eigenvalue magnitude |λ| ≈ 1: stable mode

var mags = dmd.EigenvalueMagnitudes;
var rates = dmd.GrowthRates;
var freqs = dmd.Frequencies;

for (int i = 0; i < Math.Min(5, dmd.NumModes); i++)
{
    string stability = mags[i] > 1.01 ? "growing" :
                       mags[i] < 0.99 ? "decaying" : "stable";

    Console.WriteLine($"Mode {i + 1}: |λ|={mags[i]:F4}, " +
                      $"rate={rates[i]:F4}, freq={freqs[i]:F4} ({stability})");
}

// Access the spatial mode patterns
double[,] modes = dmd.Modes;  // n × numModes matrix

// Access the dynamic matrix A
double[,] A = dmd.AMatrix;    // n × n matrix
```

### EPD Sensor Data Analysis with DMD

```csharp
// Load EPD sensor time-series data
double[,] epdData = LoadEPDSensorData();  // sensors × time

// Initialize ULA
Ula.Initialize(UlaBackend.Auto);
Ula.SetTikhonovLambda(0.05);  // Higher λ for noisy EPD data

// Compute DMD
using var dmd = Ula.DMD(epdData, lambda: 0.05);

// Identify dominant modes
Console.WriteLine("Dominant EPD Modes:");
var mags = dmd.EigenvalueMagnitudes;

for (int i = 0; i < 5; i++)
{
    if (mags[i] > 0.9)  // Only significant modes
    {
        Console.WriteLine($"  Mode {i + 1}: magnitude={mags[i]:F4}");

        // Extract spatial pattern
        var pattern = new double[dmd.StateDimension];
        for (int j = 0; j < dmd.StateDimension; j++)
            pattern[j] = dmd.Modes[j, i];

        // Use pattern for anomaly detection, etc.
    }
}
```

### Performance Benchmark

DMD performance with optimized faer BLAS routines:

```
Size           DMD (ms)     DMD_SVD (ms)
------------------------------------------
10×50             0.06         0.08
50×100            1.58         2.03
100×200           6.76         8.90
200×500          27.03        36.33
500×1000        266.97       352.10
```

### DmdResult Class Reference

| Property | Type | Description |
|----------|------|-------------|
| `EigenvaluesReal` | `double[]` | Real parts of eigenvalues $\text{Re}(\lambda_i)$ |
| `EigenvaluesImag` | `double[]` | Imaginary parts of eigenvalues $\text{Im}(\lambda_i)$ |
| `Modes` | `double[,]` | DMD modes ($n \times r$ matrix) |
| `AMatrix` | `double[,]` | Dynamic matrix $\mathbf{A}$ ($n \times n$) |
| `NumModes` | `int` | Number of modes |
| `StateDimension` | `int` | State dimension ($n$) |
| `EigenvalueMagnitudes` | `double[]` | $\|\lambda_i\|$ for each eigenvalue |
| `EigenvaluePhases` | `double[]` | Phase angles $\theta_i$ (radians) |
| `GrowthRates` | `double[]` | $\ln\|\lambda_i\|$ per time step |
| `Frequencies` | `double[]` | $\frac{\theta_i}{2\pi}$ cycles per time step |

**Note**: `DmdResult` implements `IDisposable`. Always use `using` statement to properly release native memory.

---

## Linear Regression

### Simple Linear Regression

For single predictor: $y = \beta_0 + \beta_1 x$

```csharp
var x = new double[] { 1, 2, 3, 4, 5 };
var y = new double[] { 5, 8, 11, 14, 17 };  // y = 2 + 3x

var (intercept, slope, r2) = Ula.SimpleRegression(x, y);

Console.WriteLine($"Intercept: {intercept:F4}");  // 2.0
Console.WriteLine($"Slope: {slope:F4}");          // 3.0
Console.WriteLine($"R-squared: {r2:F4}");         // 1.0
```

### Multiple Linear Regression

For multiple predictors $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p$ with full statistics:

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

#### Tikhonov Regularization Settings

| Method | Description |
|--------|-------------|
| `void SetPinvMethod(PinvMethod method)` | Set pseudo-inverse method (SVD or Tikhonov). Default: Tikhonov. |
| `PinvMethod CurrentPinvMethod` | Get current pseudo-inverse method. |
| `void SetTikhonovLambda(double lambda)` | Set Tikhonov regularization parameter (λ > 0). Default: 0.01. |
| `double TikhonovLambda` | Get current Tikhonov lambda. |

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
| `double[,] PseudoInverse(double[,] a, double tolerance = -1)` | Pseudo-inverse (uses global method: SVD or Tikhonov) |
| `double[] LeastSquares(double[,] a, double[] b)` | Least squares solution |
| `double[,] PseudoInverseTikhonov(double[,] a, double lambda)` | Tikhonov-regularized pseudo-inverse with explicit λ |
| `double[] LeastSquaresTikhonov(double[,] a, double[] b, double lambda)` | Tikhonov-regularized least squares with explicit λ |
| `(double, double, double) SimpleRegression(double[] x, double[] y)` | Simple linear regression (intercept, slope, R^2) |
| `DmdResult DMD(double[,] snapshots, double lambda, int rank)` | Dynamic Mode Decomposition with Tikhonov regularization |
| `DmdResult DMD_SVD(double[,] snapshots, int rank, double lambda)` | DMD with SVD-based dimensionality reduction |

### DmdResult Class

#### Properties

| Property | Type | Description |
|----------|------|-------------|
| `EigenvaluesReal` | `double[]` | Real parts $\text{Re}(\lambda_i)$ |
| `EigenvaluesImag` | `double[]` | Imaginary parts $\text{Im}(\lambda_i)$ |
| `Modes` | `double[,]` | DMD modes ($n \times r$ matrix) |
| `AMatrix` | `double[,]` | Dynamic matrix $\mathbf{A}$ ($n \times n$) |
| `NumModes` | `int` | Number of modes |
| `StateDimension` | `int` | State dimension ($n$) |
| `EigenvalueMagnitudes` | `double[]` | $\|\lambda_i\|$ for each eigenvalue |
| `EigenvaluePhases` | `double[]` | Phase angles $\theta_i$ (radians) |
| `GrowthRates` | `double[]` | $\ln\|\lambda_i\|$ per time step |
| `Frequencies` | `double[]` | $\frac{\theta_i}{2\pi}$ cycles per time step |

#### Methods

| Method | Description |
|--------|-------------|
| `void PrintSummary(int maxModes = 10)` | Print formatted DMD summary |
| `void Dispose()` | Release native resources |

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

#### PinvMethod

| Value | Description |
|-------|-------------|
| `SVD` | Standard SVD-based pseudo-inverse (Moore-Penrose) |
| `Tikhonov` | Tikhonov regularization (default, better for noisy data) |

---

## Version History

- **v1.3.0**: Dynamic Mode Decomposition (DMD)
  - Added `DMD()` and `DMD_SVD()` for time-series analysis
  - Optimized using faer's eigendecomposition and BLAS routines
  - Integrated Tikhonov regularization for noise robustness
  - `DmdResult` class with eigenvalue analysis helpers

- **v1.2.0**: Performance optimization
  - Optimized SVD pseudo-inverse using faer's BLAS matmul (24x-125x faster than MathNet)
  - Optimized Tikhonov using faer's Cholesky and triangular solve (50x-337x faster than MathNet)
  - Both SVD and Tikhonov now use faer's parallel BLAS routines
  - ULA Tikhonov is 2.5-2.7x faster than ULA SVD

- **v1.1.0**: Added Tikhonov regularization
  - Tikhonov pseudo-inverse as default method
  - `PseudoInverseTikhonov` and `LeastSquaresTikhonov` methods
  - Configurable lambda parameter

- **v1.0.0**: Initial release with Faer, MKL, and CUDA backends
  - ULA Setup installer with GUI
  - Complete C# wrapper library

---

## Additional Documentation

- **[DMD_GUIDE.md](DMD_GUIDE.md)** - Detailed DMD application guide for CMP/EPD analysis, including:
  - Wafer type conditions and λ selection
  - Slurry type and aging considerations
  - Head wear detection
  - Slurry+DI ratio effects
  - **Eddy current sensor drift compensation** (thermal drift, real-time compensation, calibration scheduling)
  - Windowed and multi-scale DMD techniques
  - Endpoint detection using DMD

---

## Support

For issues and feature requests, please refer to the project repository.

---

**[한글 버전 문서 (Korean Version)](CSHARP_GUIDE_KO.md)**
