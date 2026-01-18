namespace ULA;

/// <summary>
/// Helper methods for matrix operations and memory layout conversion
/// </summary>
internal static class MatrixHelper
{
    /// <summary>Convert row-major to column-major layout</summary>
    public static double[] ToColumnMajor(double[,] a)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);
        var flat = new double[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                flat[i + j * m] = a[i, j];
        return flat;
    }

    /// <summary>Convert column-major to row-major layout</summary>
    public static void FromColumnMajor(double[] flat, double[,] a)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                a[i, j] = flat[i + j * m];
    }

    /// <summary>Convert column-major to row-major layout with explicit dimensions</summary>
    public static void FromColumnMajor(double[] flat, double[,] a, int m, int n)
    {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                a[i, j] = flat[i + j * m];
    }

    /// <summary>Create identity matrix</summary>
    public static double[,] Identity(int n)
    {
        var I = new double[n, n];
        for (int i = 0; i < n; i++)
            I[i, i] = 1.0;
        return I;
    }

    /// <summary>Matrix transpose</summary>
    public static double[,] Transpose(double[,] a)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);
        var t = new double[n, m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                t[j, i] = a[i, j];
        return t;
    }

    /// <summary>Matrix multiplication (for verification)</summary>
    public static double[,] Multiply(double[,] a, double[,] b)
    {
        int m = a.GetLength(0);
        int k = a.GetLength(1);
        int n = b.GetLength(1);
        var c = new double[m, n];

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int l = 0; l < k; l++)
                    c[i, j] += a[i, l] * b[l, j];

        return c;
    }
}
