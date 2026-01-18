using System.Runtime.InteropServices;

namespace ULA;

/// <summary>
/// Main ULA library interface with unified backend management.
/// Initialize once at startup, then use the same API regardless of backend.
/// </summary>
public static class Ula
{
    /// <summary>
    /// Initialize ULA with the specified backend.
    /// Call this once at application startup.
    /// </summary>
    /// <param name="backend">Backend to use (Auto, Faer, Mkl, or Cuda)</param>
    /// <returns>True if initialization succeeded</returns>
    public static bool Initialize(UlaBackend backend = UlaBackend.Auto)
    {
        int result = NativeLib.ula_initialize((int)backend);
        return result == 0;
    }

    /// <summary>Get the currently active backend</summary>
    public static UlaBackend CurrentBackend =>
        (UlaBackend)NativeLib.ula_get_backend();

    /// <summary>Check if a specific backend is available</summary>
    public static bool IsAvailable(UlaBackend backend)
    {
        uint mask = NativeLib.ula_get_available_backends();
        return (mask & (1u << (int)backend)) != 0;
    }

    /// <summary>Get all available backends</summary>
    public static UlaBackend[] AvailableBackends
    {
        get
        {
            uint mask = NativeLib.ula_get_available_backends();
            var list = new List<UlaBackend>();
            foreach (UlaBackend b in Enum.GetValues(typeof(UlaBackend)))
            {
                if (b != UlaBackend.Auto && (mask & (1u << (int)b)) != 0)
                    list.Add(b);
            }
            return list.ToArray();
        }
    }

    /// <summary>
    /// Matrix multiplication: C = A * B
    /// Uses the globally initialized backend.
    /// </summary>
    public static void Gemm(double[,] a, double[,] b, double[,] c)
    {
        int m = a.GetLength(0);
        int k = a.GetLength(1);
        int n = b.GetLength(1);

        if (b.GetLength(0) != k)
            throw new ArgumentException("Matrix dimensions don't match for multiplication");
        if (c.GetLength(0) != m || c.GetLength(1) != n)
            throw new ArgumentException("Output matrix has wrong dimensions");

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var bFlat = MatrixHelper.ToColumnMajor(b);
        var cFlat = new double[m * n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var bHandle = GCHandle.Alloc(bFlat, GCHandleType.Pinned);
        var cHandle = GCHandle.Alloc(cFlat, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_gemm(
                aHandle.AddrOfPinnedObject(),
                bHandle.AddrOfPinnedObject(),
                cHandle.AddrOfPinnedObject(),
                (nuint)m, (nuint)n, (nuint)k);

            if (result != 0)
                throw new UlaException($"GEMM failed with error code {result}");

            MatrixHelper.FromColumnMajor(cFlat, c);
        }
        finally
        {
            aHandle.Free();
            bHandle.Free();
            cHandle.Free();
        }
    }

    /// <summary>
    /// QR decomposition: A = Q * R
    /// </summary>
    public static (double[,] Q, double[,] R) QR(double[,] a)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);
        int k = Math.Min(m, n);

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var qFlat = new double[m * k];
        var rFlat = new double[k * n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var qHandle = GCHandle.Alloc(qFlat, GCHandleType.Pinned);
        var rHandle = GCHandle.Alloc(rFlat, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_qr(
                aHandle.AddrOfPinnedObject(),
                (nuint)m, (nuint)n,
                qHandle.AddrOfPinnedObject(),
                rHandle.AddrOfPinnedObject());

            if (result != 0)
                throw new UlaException($"QR failed with error code {result}");

            var Q = new double[m, k];
            var R = new double[k, n];
            MatrixHelper.FromColumnMajor(qFlat, Q, m, k);
            MatrixHelper.FromColumnMajor(rFlat, R, k, n);

            return (Q, R);
        }
        finally
        {
            aHandle.Free();
            qHandle.Free();
            rHandle.Free();
        }
    }

    /// <summary>
    /// Cholesky decomposition: A = L * L^T
    /// </summary>
    public static double[,] Cholesky(double[,] a)
    {
        int n = a.GetLength(0);
        if (a.GetLength(1) != n)
            throw new ArgumentException("Matrix must be square");

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var lFlat = new double[n * n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var lHandle = GCHandle.Alloc(lFlat, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_cholesky(
                aHandle.AddrOfPinnedObject(),
                (nuint)n,
                lHandle.AddrOfPinnedObject());

            if (result == 1)
                throw new UlaException("Matrix is not positive definite");
            if (result != 0)
                throw new UlaException($"Cholesky failed with error code {result}");

            var L = new double[n, n];
            MatrixHelper.FromColumnMajor(lFlat, L, n, n);
            return L;
        }
        finally
        {
            aHandle.Free();
            lHandle.Free();
        }
    }

    /// <summary>
    /// SVD decomposition: A = U * S * V^T
    /// </summary>
    public static (double[,] U, double[] S, double[,] Vt) SVD(double[,] a)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);
        int k = Math.Min(m, n);

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var uFlat = new double[m * k];
        var s = new double[k];
        var vtFlat = new double[k * n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var uHandle = GCHandle.Alloc(uFlat, GCHandleType.Pinned);
        var sHandle = GCHandle.Alloc(s, GCHandleType.Pinned);
        var vtHandle = GCHandle.Alloc(vtFlat, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_svd(
                aHandle.AddrOfPinnedObject(),
                (nuint)m, (nuint)n,
                uHandle.AddrOfPinnedObject(),
                sHandle.AddrOfPinnedObject(),
                vtHandle.AddrOfPinnedObject());

            if (result != 0)
                throw new UlaException($"SVD failed with error code {result}");

            var U = new double[m, k];
            var Vt = new double[k, n];
            MatrixHelper.FromColumnMajor(uFlat, U, m, k);
            MatrixHelper.FromColumnMajor(vtFlat, Vt, k, n);

            return (U, s, Vt);
        }
        finally
        {
            aHandle.Free();
            uHandle.Free();
            sHandle.Free();
            vtHandle.Free();
        }
    }

    /// <summary>
    /// Solve A*x = b using QR decomposition
    /// </summary>
    public static double[] SolveQR(double[,] a, double[] b)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);

        if (b.Length != m)
            throw new ArgumentException("Vector b must have length m");

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var x = new double[n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var bHandle = GCHandle.Alloc(b, GCHandleType.Pinned);
        var xHandle = GCHandle.Alloc(x, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_solve_qr(
                aHandle.AddrOfPinnedObject(),
                bHandle.AddrOfPinnedObject(),
                (nuint)m, (nuint)n,
                xHandle.AddrOfPinnedObject());

            if (result == 1)
                throw new UlaException("Matrix is singular");
            if (result != 0)
                throw new UlaException($"SolveQR failed with error code {result}");

            return x;
        }
        finally
        {
            aHandle.Free();
            bHandle.Free();
            xHandle.Free();
        }
    }

    /// <summary>
    /// Solve A*x = b using Cholesky decomposition (A must be SPD)
    /// </summary>
    public static double[] SolveCholesky(double[,] a, double[] b)
    {
        int n = a.GetLength(0);
        if (a.GetLength(1) != n)
            throw new ArgumentException("Matrix must be square");
        if (b.Length != n)
            throw new ArgumentException("Vector b must have length n");

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var x = new double[n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var bHandle = GCHandle.Alloc(b, GCHandleType.Pinned);
        var xHandle = GCHandle.Alloc(x, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_solve_cholesky(
                aHandle.AddrOfPinnedObject(),
                bHandle.AddrOfPinnedObject(),
                (nuint)n,
                xHandle.AddrOfPinnedObject());

            if (result == 1)
                throw new UlaException("Matrix is not positive definite");
            if (result != 0)
                throw new UlaException($"SolveCholesky failed with error code {result}");

            return x;
        }
        finally
        {
            aHandle.Free();
            bHandle.Free();
            xHandle.Free();
        }
    }

    /// <summary>
    /// Compute Moore-Penrose pseudo-inverse: A+
    /// </summary>
    /// <param name="a">Input matrix (m x n)</param>
    /// <param name="tolerance">Tolerance for singular values (default: auto)</param>
    /// <returns>Pseudo-inverse matrix (n x m)</returns>
    public static double[,] PseudoInverse(double[,] a, double tolerance = -1.0)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var resultFlat = new double[n * m];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var resultHandle = GCHandle.Alloc(resultFlat, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_pinv_unified(
                aHandle.AddrOfPinnedObject(),
                (nuint)m, (nuint)n,
                tolerance,
                resultHandle.AddrOfPinnedObject());

            if (result != 0)
                throw new UlaException($"PseudoInverse failed with error code {result}");

            var pinv = new double[n, m];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    pinv[i, j] = resultFlat[i + j * n];

            return pinv;
        }
        finally
        {
            aHandle.Free();
            resultHandle.Free();
        }
    }

    /// <summary>
    /// Solve least squares problem: min ||A*x - b||
    /// </summary>
    public static double[] LeastSquares(double[,] a, double[] b)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);

        if (b.Length != m)
            throw new ArgumentException("Vector b must have length m");

        var aFlat = MatrixHelper.ToColumnMajor(a);
        var x = new double[n];

        var aHandle = GCHandle.Alloc(aFlat, GCHandleType.Pinned);
        var bHandle = GCHandle.Alloc(b, GCHandleType.Pinned);
        var xHandle = GCHandle.Alloc(x, GCHandleType.Pinned);

        try
        {
            int result = NativeLib.ula_lstsq_unified(
                aHandle.AddrOfPinnedObject(),
                bHandle.AddrOfPinnedObject(),
                (nuint)m, (nuint)n,
                xHandle.AddrOfPinnedObject());

            if (result == 1)
                throw new UlaException("Matrix is singular");
            if (result != 0)
                throw new UlaException($"LeastSquares failed with error code {result}");

            return x;
        }
        finally
        {
            aHandle.Free();
            bHandle.Free();
            xHandle.Free();
        }
    }

    /// <summary>
    /// Simple linear regression: y = intercept + slope * x
    /// </summary>
    public static (double Intercept, double Slope, double RSquared) SimpleRegression(double[] x, double[] y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("x and y must have the same length");

        var xHandle = GCHandle.Alloc(x, GCHandleType.Pinned);
        var yHandle = GCHandle.Alloc(y, GCHandleType.Pinned);

        try
        {
            int err = NativeLib.ula_simple_regression(
                xHandle.AddrOfPinnedObject(),
                yHandle.AddrOfPinnedObject(),
                (nuint)x.Length,
                out double intercept,
                out double slope,
                out double rSquared);

            if (err != 0)
                throw new UlaException($"SimpleRegression failed with error code {err}");

            return (intercept, slope, rSquared);
        }
        finally
        {
            xHandle.Free();
            yHandle.Free();
        }
    }
}
