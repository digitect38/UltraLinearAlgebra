using System;
using ULA;

/// <summary>
/// Comprehensive test suite for ULA (Ultra Linear Algebra) library
/// Uses installed ULA library from C:\Program Files\ULA
/// </summary>
class UlaTests
{
    private static int _passed = 0;
    private static int _failed = 0;

    public static void RunAllTests()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("ULA Library Test Suite");
        Console.WriteLine("(Using installed ULA from Program Files)");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        // Initialize ULA
        if (!Ula.Initialize(UlaBackend.Auto))
        {
            Console.WriteLine("ERROR: Failed to initialize ULA library.");
            Console.WriteLine("Make sure you have run setup.exe first.");
            return;
        }

        // Backend tests
        TestBackendAvailability();

        // Unified API tests
        TestUnifiedAPI();
        TestUnifiedPseudoInverse();
        TestUnifiedLeastSquares();
        TestUnifiedSimpleRegression();

        // Matrix operations tests
        TestMatmulKnownResult();
        TestQRDecomposition();
        TestCholeskyDecomposition();
        TestSVDDecomposition();

        // Linear regression tests
        TestSimpleLinearRegression();
        TestMultipleLinearRegression();

        // Summary
        Console.WriteLine();
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine($"Test Results: {_passed} passed, {_failed} failed");
        Console.WriteLine("=".PadRight(70, '='));
    }

    #region Test Helpers

    private static void Assert(bool condition, string testName, string message = "")
    {
        if (condition)
        {
            Console.WriteLine($"  [PASS] {testName}");
            _passed++;
        }
        else
        {
            Console.WriteLine($"  [FAIL] {testName}: {message}");
            _failed++;
        }
    }

    private static void AssertClose(double expected, double actual, double tolerance, string testName)
    {
        bool pass = Math.Abs(expected - actual) < tolerance;
        if (pass)
        {
            Console.WriteLine($"  [PASS] {testName}");
            _passed++;
        }
        else
        {
            Console.WriteLine($"  [FAIL] {testName}: expected {expected}, got {actual}");
            _failed++;
        }
    }

    private static void AssertMatrixClose(double[,] expected, double[,] actual, double tolerance, string testName)
    {
        int m = expected.GetLength(0);
        int n = expected.GetLength(1);

        if (actual.GetLength(0) != m || actual.GetLength(1) != n)
        {
            Console.WriteLine($"  [FAIL] {testName}: dimension mismatch");
            _failed++;
            return;
        }

        double maxDiff = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                maxDiff = Math.Max(maxDiff, Math.Abs(expected[i, j] - actual[i, j]));

        if (maxDiff < tolerance)
        {
            Console.WriteLine($"  [PASS] {testName} (max diff: {maxDiff:E2})");
            _passed++;
        }
        else
        {
            Console.WriteLine($"  [FAIL] {testName}: max diff {maxDiff:E2} exceeds tolerance {tolerance:E2}");
            _failed++;
        }
    }

    private static double[,] MatMul(double[,] a, double[,] b)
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

    private static double[,] Transpose(double[,] a)
    {
        int m = a.GetLength(0);
        int n = a.GetLength(1);
        var t = new double[n, m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                t[j, i] = a[i, j];
        return t;
    }

    private static double[,] Identity(int n)
    {
        var I = new double[n, n];
        for (int i = 0; i < n; i++)
            I[i, i] = 1.0;
        return I;
    }

    #endregion

    #region Backend Tests

    private static void TestBackendAvailability()
    {
        Console.WriteLine("\n--- Backend Availability Tests ---");

        var backends = Ula.AvailableBackends;
        Assert(backends.Length > 0, "At least one backend available");
        Assert(Ula.IsAvailable(UlaBackend.Faer), "Faer backend available");

        Console.WriteLine($"  Available backends: {string.Join(", ", backends)}");
        Console.WriteLine($"  Current backend: {Ula.CurrentBackend}");
        Console.WriteLine($"  CUDA available: {Ula.IsAvailable(UlaBackend.Cuda)}");
    }

    #endregion

    #region Unified API Tests

    public static void TestUnifiedAPI()
    {
        Console.WriteLine("\n--- Unified API Tests ---");

        // Test GEMM
        var a = new double[,] { { 1, 2 }, { 3, 4 } };
        var b = new double[,] { { 5, 6 }, { 7, 8 } };
        var c = new double[2, 2];
        Ula.Gemm(a, b, c);
        AssertClose(19.0, c[0, 0], 1e-10, "Ula.Gemm result[0,0]");
        AssertClose(50.0, c[1, 1], 1e-10, "Ula.Gemm result[1,1]");

        // Test QR
        var (Q, R) = Ula.QR(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 } });
        Assert(Q.GetLength(0) == 3 && Q.GetLength(1) == 2, "Ula.QR Q dimensions");
        Assert(R.GetLength(0) == 2 && R.GetLength(1) == 2, "Ula.QR R dimensions");

        // Test Cholesky
        var spd = new double[,] { { 4, 2 }, { 2, 5 } };
        var L = Ula.Cholesky(spd);
        Assert(L.GetLength(0) == 2 && L.GetLength(1) == 2, "Ula.Cholesky L dimensions");

        // Test SVD
        var (U, S, Vt) = Ula.SVD(new double[,] { { 1, 2 }, { 3, 4 } });
        Assert(S.Length == 2, "Ula.SVD S length");

        // Test SolveQR
        var A = new double[,] { { 1, 0 }, { 0, 1 } };
        var bVec = new double[] { 3, 4 };
        var x = Ula.SolveQR(A, bVec);
        AssertClose(3.0, x[0], 1e-10, "Ula.SolveQR x[0]");
        AssertClose(4.0, x[1], 1e-10, "Ula.SolveQR x[1]");
    }

    private static void TestUnifiedPseudoInverse()
    {
        Console.WriteLine("\n--- Unified API: Pseudo-Inverse ---");

        var a = new double[,] { { 1, 2 }, { 3, 4 } };
        var pinv = Ula.PseudoInverse(a);

        // A * pinv(A) should be identity for full-rank square matrix
        var product = MatMul(a, pinv);
        var I = Identity(2);
        AssertMatrixClose(I, product, 1e-10, "Ula.PseudoInverse: A * pinv(A) = I");
    }

    private static void TestUnifiedLeastSquares()
    {
        Console.WriteLine("\n--- Unified API: Least Squares ---");

        // Overdetermined system: fit a line y = intercept + slope*x
        var a = new double[,] { { 1, 1 }, { 1, 2 }, { 1, 3 } };
        var b = new double[] { 1, 2, 3 };

        var x = Ula.LeastSquares(a, b);
        AssertClose(0.0, x[0], 1e-10, "Ula.LeastSquares intercept = 0");
        AssertClose(1.0, x[1], 1e-10, "Ula.LeastSquares slope = 1");
    }

    private static void TestUnifiedSimpleRegression()
    {
        Console.WriteLine("\n--- Unified API: Simple Regression ---");

        var x = new double[] { 1, 2, 3, 4, 5 };
        var y = new double[] { 5, 8, 11, 14, 17 }; // y = 2 + 3*x

        var (intercept, slope, r2) = Ula.SimpleRegression(x, y);
        AssertClose(2.0, intercept, 1e-10, "Ula.SimpleRegression intercept = 2");
        AssertClose(3.0, slope, 1e-10, "Ula.SimpleRegression slope = 3");
        AssertClose(1.0, r2, 1e-10, "Ula.SimpleRegression R² = 1");
    }

    #endregion

    #region Matrix Operations Tests

    private static void TestMatmulKnownResult()
    {
        Console.WriteLine("\n--- Matrix Multiplication: Known Result ---");

        // [[1, 2], [3, 4]] * [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
        var a = new double[,] { { 1, 2 }, { 3, 4 } };
        var b = new double[,] { { 5, 6 }, { 7, 8 } };
        var expected = new double[,] { { 19, 22 }, { 43, 50 } };
        var c = new double[2, 2];

        Ula.Gemm(a, b, c);
        AssertMatrixClose(expected, c, 1e-10, "2x2 matmul");
    }

    private static void TestQRDecomposition()
    {
        Console.WriteLine("\n--- QR Decomposition ---");

        var a = new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 } };
        var (Q, R) = Ula.QR(a);

        Assert(Q.GetLength(0) == 3 && Q.GetLength(1) == 2, "Q dimensions (3x2)");
        Assert(R.GetLength(0) == 2 && R.GetLength(1) == 2, "R dimensions (2x2)");

        // Verify A = Q * R
        var reconstructed = MatMul(Q, R);
        AssertMatrixClose(a, reconstructed, 1e-10, "A = Q * R");
    }

    private static void TestCholeskyDecomposition()
    {
        Console.WriteLine("\n--- Cholesky Decomposition ---");

        // Symmetric positive definite matrix
        var a = new double[,] { { 4, 2 }, { 2, 5 } };
        var L = Ula.Cholesky(a);

        Assert(L.GetLength(0) == 2 && L.GetLength(1) == 2, "L dimensions (2x2)");

        // Verify A = L * L^T
        var LLt = MatMul(L, Transpose(L));
        AssertMatrixClose(a, LLt, 1e-10, "A = L * L^T");
    }

    private static void TestSVDDecomposition()
    {
        Console.WriteLine("\n--- SVD Decomposition ---");

        var a = new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 } };
        var (U, S, Vt) = Ula.SVD(a);

        Assert(U.GetLength(0) == 3 && U.GetLength(1) == 2, "U dimensions (3x2)");
        Assert(S.Length == 2, "S length (2)");
        Assert(Vt.GetLength(0) == 2 && Vt.GetLength(1) == 2, "Vt dimensions (2x2)");

        // Singular values should be non-negative and descending
        Assert(S[0] >= S[1], "Singular values descending");
        Assert(S[1] >= 0, "Singular values non-negative");
    }

    #endregion

    #region Linear Regression Tests

    private static void TestSimpleLinearRegression()
    {
        Console.WriteLine("\n--- Simple Linear Regression ---");

        // y = 2 + 3*x with no noise
        var x = new double[] { 1, 2, 3, 4, 5 };
        var y = new double[] { 5, 8, 11, 14, 17 };

        var (intercept, slope, r2) = Ula.SimpleRegression(x, y);

        AssertClose(2.0, intercept, 1e-10, "intercept = 2");
        AssertClose(3.0, slope, 1e-10, "slope = 3");
        AssertClose(1.0, r2, 1e-10, "R² = 1 (perfect fit)");
    }

    private static void TestMultipleLinearRegression()
    {
        Console.WriteLine("\n--- Multiple Linear Regression ---");

        // y = 1 + 2*x1 + 3*x2
        var X = new double[,]
        {
            { 1, 1 },
            { 2, 1 },
            { 1, 2 },
            { 2, 2 },
            { 3, 3 }
        };
        var y = new double[] { 6, 8, 9, 11, 16 }; // 1 + 2*x1 + 3*x2

        using var model = LinearRegression.Fit(X, y, SolveMethod.QR);

        Assert(model.Coefficients.Length == 3, "3 coefficients (intercept + 2 features)");
        AssertClose(1.0, model.Coefficients[0], 1e-8, "intercept = 1");
        AssertClose(2.0, model.Coefficients[1], 1e-8, "coef[1] = 2");
        AssertClose(3.0, model.Coefficients[2], 1e-8, "coef[2] = 3");
        AssertClose(1.0, model.RSquared, 1e-8, "R² = 1");
    }

    #endregion
}
