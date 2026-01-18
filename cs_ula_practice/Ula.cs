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
