using System;
using System.Diagnostics;
using System.Linq;
using ULA;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Double;

/// <summary>
/// Pseudo-inverse benchmark comparing ULA (SVD, Tikhonov) vs MathNet
/// </summary>
class PinvBenchmark
{
    const int WARMUP = 3;
    const int RUNS = 10;

    public static void Run()
    {
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine("Pseudo-Inverse Comparison: ULA SVD vs ULA Tikhonov vs MathNet");
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine();

        // Initialize ULA
        if (!Ula.Initialize(UlaBackend.Auto))
        {
            Console.WriteLine("ERROR: Failed to initialize ULA library.");
            return;
        }

        Console.WriteLine($"ULA Backend: {Ula.CurrentBackend}");
        Console.WriteLine($"Default Pinv Method: {Ula.CurrentPinvMethod}");
        Console.WriteLine($"Default Lambda: {Ula.TikhonovLambda}");
        Console.WriteLine();

        // Run comparison on noisy data
        RunNoisyDataComparison();

        Console.WriteLine();

        // Run performance benchmark (SVD vs Tikhonov vs MathNet)
        RunPerformanceBenchmark();

        Console.WriteLine();

        // Run ill-conditioned matrix test
        RunIllConditionedTest();
    }

    static void RunNoisyDataComparison()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Test 1: Noisy Data Comparison");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        // Create an ill-conditioned matrix (simulating EPD calibration)
        var A = new double[,] {
            { 1.00, 1.01, 1.02 },
            { 2.00, 2.02, 2.04 },
            { 3.00, 3.03, 3.06 },
            { 4.00, 4.04, 4.08 },
            { 5.00, 5.05, 5.10 }
        };

        // True signal (what we're trying to recover)
        var x_true = new double[] { 1.0, 2.0, 0.0 };

        // Compute true b = A * x_true
        int m = A.GetLength(0);
        int n = A.GetLength(1);
        var b_true = new double[m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                b_true[i] += A[i, j] * x_true[j];

        // Add noise
        var rand = new Random(42);
        var b_noisy = new double[m];
        for (int i = 0; i < m; i++)
            b_noisy[i] = b_true[i] + (rand.NextDouble() - 0.5) * 0.5;

        Console.WriteLine("Design matrix A (5×3, ill-conditioned):");
        PrintMatrix(A);
        Console.WriteLine();

        Console.WriteLine($"True x:       [{string.Join(", ", x_true.Select(v => v.ToString("F4")))}]");
        Console.WriteLine($"True b:       [{string.Join(", ", b_true.Select(v => v.ToString("F4")))}]");
        Console.WriteLine($"Noisy b:      [{string.Join(", ", b_noisy.Select(v => v.ToString("F4")))}]");
        Console.WriteLine();

        // SVD pseudo-inverse
        Console.WriteLine("=== SVD Pseudo-Inverse ===");
        Ula.SetPinvMethod(PinvMethod.SVD);
        try
        {
            var x_svd = Ula.LeastSquares(A, b_noisy);
            var error_svd = ComputeError(x_true, x_svd);
            var norm_svd = ComputeNorm(x_svd);
            Console.WriteLine($"Solution x:   [{string.Join(", ", x_svd.Select(v => v.ToString("F4")))}]");
            Console.WriteLine($"||x||:        {norm_svd:F4}");
            Console.WriteLine($"Error ||x - x_true||: {error_svd:F6}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"SVD failed: {ex.Message}");
            Console.WriteLine("(This is expected for ill-conditioned matrices - SVD amplifies small singular values)");
        }
        Console.WriteLine();

        // Tikhonov with various lambda values
        Console.WriteLine("=== Tikhonov Regularization ===");
        Console.WriteLine($"{"Lambda",-12} {"Solution",-35} {"||x||",-10} {"Error",-12}");
        Console.WriteLine("-".PadRight(70, '-'));

        foreach (var lambda in new[] { 0.001, 0.01, 0.05, 0.1, 0.5, 1.0 })
        {
            var x_tik = Ula.LeastSquaresTikhonov(A, b_noisy, lambda);
            var error_tik = ComputeError(x_true, x_tik);
            var norm_tik = ComputeNorm(x_tik);

            string solStr = $"[{string.Join(", ", x_tik.Select(v => v.ToString("F4")))}]";
            Console.WriteLine($"{lambda,-12:F3} {solStr,-35} {norm_tik,-10:F4} {error_tik,-12:F6}");
        }

        Console.WriteLine();
        Console.WriteLine("Observation: Tikhonov produces smaller ||x|| and often better error on noisy data.");
    }

    static void RunPerformanceBenchmark()
    {
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine("Test 2: Performance Benchmark (ULA SVD vs ULA Tikhonov vs MathNet)");
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine();

        var sizes = new (int m, int n)[] {
            (100, 50),
            (200, 100),
            (500, 200),
            (1000, 500),
            (2000, 1000)
        };

        Console.WriteLine($"{"Size",-12} {"ULA SVD",-12} {"ULA Tik",-12} {"MathNet",-12} {"Best",-20}");
        Console.WriteLine("-".PadRight(70, '-'));

        foreach (var (m, n) in sizes)
        {
            var rand = new Random(42);
            var a = new double[m, n];
            var b = new double[m];

            for (int i = 0; i < m; i++)
            {
                b[i] = rand.NextDouble();
                for (int j = 0; j < n; j++)
                    a[i, j] = rand.NextDouble();
            }

            // Convert to MathNet format
            var mathNetA = DenseMatrix.OfArray(a);
            var mathNetB = DenseVector.OfArray(b);

            // ULA SVD benchmark
            Ula.SetPinvMethod(PinvMethod.SVD);
            for (int i = 0; i < WARMUP; i++)
                Ula.LeastSquares(a, b);

            var svdTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                Ula.LeastSquares(a, b);
                sw.Stop();
                svdTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            double svdAvg = svdTimes.Average();

            // ULA Tikhonov benchmark
            for (int i = 0; i < WARMUP; i++)
                Ula.LeastSquaresTikhonov(a, b, 0.01);

            var tikTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                Ula.LeastSquaresTikhonov(a, b, 0.01);
                sw.Stop();
                tikTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            double tikAvg = tikTimes.Average();

            // MathNet benchmark (SVD-based least squares)
            for (int i = 0; i < WARMUP; i++)
                mathNetA.Svd().Solve(mathNetB);

            var mathNetTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                mathNetA.Svd().Solve(mathNetB);
                sw.Stop();
                mathNetTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            double mathNetAvg = mathNetTimes.Average();

            // Determine best
            string best;
            double minTime = Math.Min(Math.Min(svdAvg, tikAvg), mathNetAvg);
            if (minTime == tikAvg)
                best = $"Tikhonov ({mathNetAvg / tikAvg:F1}x vs MN)";
            else if (minTime == svdAvg)
                best = $"ULA SVD ({mathNetAvg / svdAvg:F1}x vs MN)";
            else
                best = "MathNet";

            Console.WriteLine($"{m}×{n,-6} {svdAvg,10:F2} {tikAvg,10:F2} {mathNetAvg,10:F2}   {best}");
        }

        Console.WriteLine();
        Console.WriteLine("Note: ULA Tikhonov uses Cholesky O(n³), ULA SVD and MathNet use SVD O(mn²).");
        Console.WriteLine("      All ULA operations use faer's optimized BLAS routines.");
    }

    static void RunIllConditionedTest()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Test 3: Ill-Conditioned Matrix (High Noise)");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        // Create a very ill-conditioned matrix (nearly collinear columns)
        int m = 100;
        int n = 5;
        var A = new double[m, n];
        var rand = new Random(42);

        for (int i = 0; i < m; i++)
        {
            double t = (double)i / m;
            A[i, 0] = 1.0;
            A[i, 1] = t;
            A[i, 2] = t + 0.001 * rand.NextDouble();      // Nearly collinear with column 1
            A[i, 3] = t * t;
            A[i, 4] = t * t + 0.001 * rand.NextDouble();  // Nearly collinear with column 3
        }

        // True coefficients
        var x_true = new double[] { 1.0, 2.0, 0.5, -1.0, 0.3 };

        // Generate b = A * x_true + noise
        var b = new double[m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
                b[i] += A[i, j] * x_true[j];
            b[i] += (rand.NextDouble() - 0.5) * 0.1;
        }

        Console.WriteLine($"Matrix: {m}×{n} (ill-conditioned with nearly collinear columns)");
        Console.WriteLine($"True x: [{string.Join(", ", x_true.Select(v => v.ToString("F2")))}]");
        Console.WriteLine();

        // SVD
        Ula.SetPinvMethod(PinvMethod.SVD);
        double[] x_svd;
        try
        {
            x_svd = Ula.LeastSquares(A, b);
            Console.WriteLine("SVD Result:");
            Console.WriteLine($"  x = [{string.Join(", ", x_svd.Select(v => v.ToString("F4")))}]");
            Console.WriteLine($"  ||x|| = {ComputeNorm(x_svd):F4}");
            Console.WriteLine($"  Error = {ComputeError(x_true, x_svd):F6}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"SVD failed: {ex.Message}");
        }

        Console.WriteLine();

        // Tikhonov with different lambda values
        Console.WriteLine("Tikhonov Results:");
        Console.WriteLine($"{"Lambda",-10} {"||x||",-12} {"Error",-12} {"Reconstruction Error",-20}");
        Console.WriteLine("-".PadRight(55, '-'));

        foreach (var lambda in new[] { 0.0001, 0.001, 0.01, 0.1, 1.0 })
        {
            var x_tik = Ula.LeastSquaresTikhonov(A, b, lambda);
            var error = ComputeError(x_true, x_tik);
            var norm = ComputeNorm(x_tik);
            var reconError = ComputeReconstructionError(A, x_tik, b);

            Console.WriteLine($"{lambda,-10:G4} {norm,-12:F4} {error,-12:F6} {reconError,-20:F6}");
        }

        Console.WriteLine();
        Console.WriteLine("Observation: For ill-conditioned matrices, moderate λ balances");
        Console.WriteLine("             solution stability and reconstruction accuracy.");
    }

    static void PrintMatrix(double[,] A)
    {
        int m = A.GetLength(0);
        int n = A.GetLength(1);
        for (int i = 0; i < m; i++)
        {
            Console.Write("  [");
            for (int j = 0; j < n; j++)
            {
                Console.Write($"{A[i, j],8:F4}");
                if (j < n - 1) Console.Write(", ");
            }
            Console.WriteLine("]");
        }
    }

    static double ComputeError(double[] truth, double[] solution)
    {
        double sum = 0;
        for (int i = 0; i < truth.Length; i++)
            sum += (truth[i] - solution[i]) * (truth[i] - solution[i]);
        return Math.Sqrt(sum);
    }

    static double ComputeNorm(double[] x)
    {
        double sum = 0;
        foreach (var v in x)
            sum += v * v;
        return Math.Sqrt(sum);
    }

    static double ComputeReconstructionError(double[,] A, double[] x, double[] b)
    {
        int m = A.GetLength(0);
        int n = A.GetLength(1);
        double sum = 0;

        for (int i = 0; i < m; i++)
        {
            double ax = 0;
            for (int j = 0; j < n; j++)
                ax += A[i, j] * x[j];
            sum += (ax - b[i]) * (ax - b[i]);
        }

        return Math.Sqrt(sum);
    }
}
