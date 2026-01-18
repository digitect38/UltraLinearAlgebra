#nullable enable

using System;
using System.Diagnostics;
using System.Linq;
using MathNet.Numerics.LinearRegression;
using ULA;

// ============================================================================
// Benchmark Program - Uses installed ULA library from C:\Program Files\ULA
// ============================================================================

class Program
{
    const int WARMUP = 3;
    const int RUNS = 10;

    static void Main(string[] args)
    {
        // Check for test mode
        if (args.Length > 0 && args[0] == "--test")
        {
            UlaTests.RunAllTests();
            return;
        }

        // Check for pinv benchmark mode
        if (args.Length > 0 && args[0] == "--pinv")
        {
            PinvBenchmark.Run();
            return;
        }

        // Check for DMD benchmark mode
        if (args.Length > 0 && args[0] == "--dmd")
        {
            DmdBenchmark.Run();
            return;
        }

        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine("ULA Library - Multi-Backend Benchmark");
        Console.WriteLine("(Using installed ULA from Program Files)");
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine();

        // Initialize ULA
        if (!Ula.Initialize(UlaBackend.Auto))
        {
            Console.WriteLine("ERROR: Failed to initialize ULA library.");
            Console.WriteLine("Make sure you have run setup.exe first.");
            return;
        }

        // Show available backends
        Console.WriteLine("Available Backends:");
        var backends = Ula.AvailableBackends;
        foreach (var backend in backends)
        {
            Console.WriteLine($"  - {backend}");
        }
        Console.WriteLine($"\nCurrent Backend: {Ula.CurrentBackend}");
        Console.WriteLine($"CUDA Available: {Ula.IsAvailable(UlaBackend.Cuda)}");
        Console.WriteLine();

        // Run matrix multiplication benchmark across backends
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine("Matrix Multiplication Benchmark");
        Console.WriteLine("=".PadRight(80, '='));

        var matmulSizes = new[] { 500, 1000, 2000 };
        foreach (var size in matmulSizes)
        {
            RunMatmulBenchmark(size);
        }

        Console.WriteLine();
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine("Linear Regression Benchmark: ULA (Rust) vs MathNet.Numerics");
        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine();

        // Test configurations: (observations, features)
        var configs = new[] {
            (1000, 10),
            (10000, 10),
            (10000, 50),
            (100000, 10),
            (100000, 50),
            (100000, 100),/*
            (1000000, 10),
            (1000000, 50),*/
        };

        foreach (var (n, p) in configs)
        {
            RunLinearRegressionBenchmark(n, p);
        }

        Console.WriteLine("=".PadRight(80, '='));
        Console.WriteLine("\nSimple Linear Regression Benchmark (single predictor)");
        Console.WriteLine("=".PadRight(80, '='));

        var simpleSizes = new[] { 10000, 100000, 1000000};//, 10000000 };
        foreach (var n in simpleSizes)
        {
            RunSimpleLinearRegressionBenchmark(n);
        }

        Console.WriteLine("\n" + "=".PadRight(80, '='));
    }

    static void RunMatmulBenchmark(int size)
    {
        Console.WriteLine($"\nMatrix size: {size}x{size}");
        Console.WriteLine("-".PadRight(60, '-'));

        var rand = new Random(42);
        var a = new double[size, size];
        var b = new double[size, size];
        var c = new double[size, size];

        for (int i = 0; i < size; i++)
        {
            for (int j = 0; j < size; j++)
            {
                a[i, j] = rand.NextDouble();
                b[i, j] = rand.NextDouble();
            }
        }

        Console.WriteLine($"{"Backend",-20} {"Avg Time",12} {"GFLOPS",10}");
        Console.WriteLine("-".PadRight(45, '-'));

        // Warmup
        for (int i = 0; i < WARMUP; i++)
        {
            Ula.Gemm(a, b, c);
        }

        // Benchmark
        var times = new double[RUNS];
        for (int i = 0; i < RUNS; i++)
        {
            var sw = Stopwatch.StartNew();
            Ula.Gemm(a, b, c);
            sw.Stop();
            times[i] = sw.Elapsed.TotalMilliseconds;
        }

        double avgMs = times.Average();
        double flops = 2.0 * Math.Pow(size, 3);
        double gflops = flops / (avgMs / 1000.0) / 1e9;

        Console.WriteLine($"{Ula.CurrentBackend,-20} {avgMs,10:F2} ms {gflops,8:F2}");
    }

    static void RunLinearRegressionBenchmark(int n, int p)
    {
        Console.WriteLine($"\nMultiple Linear Regression: {n:N0} observations, {p} features");
        Console.WriteLine("-".PadRight(60, '-'));

        // Generate synthetic data: y = 1 + 2*x1 + 3*x2 + ... + noise
        var rand = new Random(42);
        var x = new double[n, p];
        var y = new double[n];
        var trueCoef = new double[p + 1];
        trueCoef[0] = 1.0; // intercept
        for (int j = 0; j < p; j++)
            trueCoef[j + 1] = (j + 1) * 0.5;

        for (int i = 0; i < n; i++)
        {
            y[i] = trueCoef[0]; // intercept
            for (int j = 0; j < p; j++)
            {
                x[i, j] = rand.NextDouble() * 10;
                y[i] += trueCoef[j + 1] * x[i, j];
            }
            y[i] += (rand.NextDouble() - 0.5) * 0.1; // noise
        }

        double ulaQrAvg = 0, ulaCholAvg = 0, mathnetAvg = 0;
        double ulaQrR2 = 0, ulaCholR2 = 0, mathnetR2 = 0;

        // ========== ULA QR ==========
        {
            // Warmup
            for (int i = 0; i < WARMUP; i++)
            {
                using var model = LinearRegression.Fit(x, y, SolveMethod.QR);
            }

            var times = new double[RUNS];
            LinearRegression? result = null;

            for (int i = 0; i < RUNS; i++)
            {
                result?.Dispose();
                var sw = Stopwatch.StartNew();
                result = LinearRegression.Fit(x, y, SolveMethod.QR);
                sw.Stop();
                times[i] = sw.Elapsed.TotalMilliseconds;
            }

            ulaQrAvg = times.Average();
            ulaQrR2 = result!.RSquared;
            result.Dispose();
        }

        // ========== ULA Cholesky ==========
        {
            // Warmup
            for (int i = 0; i < WARMUP; i++)
            {
                using var model = LinearRegression.Fit(x, y, SolveMethod.Cholesky);
            }

            var times = new double[RUNS];
            LinearRegression? result = null;

            for (int i = 0; i < RUNS; i++)
            {
                result?.Dispose();
                var sw = Stopwatch.StartNew();
                result = LinearRegression.Fit(x, y, SolveMethod.Cholesky);
                sw.Stop();
                times[i] = sw.Elapsed.TotalMilliseconds;
            }

            ulaCholAvg = times.Average();
            ulaCholR2 = result!.RSquared;
            result.Dispose();
        }

        // ========== MathNet ==========
        {
            // Convert to jagged array format for MathNet
            var xJagged = new double[n][];
            for (int i = 0; i < n; i++)
            {
                xJagged[i] = new double[p];
                for (int j = 0; j < p; j++)
                    xJagged[i][j] = x[i, j];
            }

            // Warmup
            for (int i = 0; i < WARMUP; i++)
            {
                _ = MultipleRegression.QR(xJagged, y, true);
            }

            var times = new double[RUNS];
            double[]? result = null;

            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                result = MultipleRegression.QR(xJagged, y, true);
                sw.Stop();
                times[i] = sw.Elapsed.TotalMilliseconds;
            }

            mathnetAvg = times.Average();

            // Calculate R² for MathNet
            var yMean = y.Average();
            double ssRes = 0, ssTot = 0;
            for (int i = 0; i < n; i++)
            {
                double pred = result![0]; // intercept
                for (int j = 0; j < p; j++)
                    pred += result[j + 1] * x[i, j];
                ssRes += Math.Pow(y[i] - pred, 2);
                ssTot += Math.Pow(y[i] - yMean, 2);
            }
            mathnetR2 = 1 - ssRes / ssTot;
        }

        // Results
        Console.WriteLine($"{"Library",-20} {"Avg Time",12} {"Speedup",10} {"R-squared",12}");
        Console.WriteLine("-".PadRight(58, '-'));
        Console.WriteLine($"{"MathNet",-20} {mathnetAvg,10:F2} ms {"1.00x",10} {mathnetR2,12:F8}");
        Console.WriteLine($"{"ULA QR",-20} {ulaQrAvg,10:F2} ms {mathnetAvg / ulaQrAvg,9:F2}x {ulaQrR2,12:F8}");
        Console.WriteLine($"{"ULA Cholesky",-20} {ulaCholAvg,10:F2} ms {mathnetAvg / ulaCholAvg,9:F2}x {ulaCholR2,12:F8}");

        // Show Cholesky speedup over QR
        if (ulaCholAvg < ulaQrAvg)
            Console.WriteLine($"  -> Cholesky is {ulaQrAvg / ulaCholAvg:F2}x faster than QR");
        else
            Console.WriteLine($"  -> QR is {ulaCholAvg / ulaQrAvg:F2}x faster than Cholesky");
    }

    static void RunSimpleLinearRegressionBenchmark(int n)
    {
        Console.WriteLine($"\nSimple Linear Regression: {n:N0} observations");
        Console.WriteLine("-".PadRight(60, '-'));

        // Generate data: y = 2 + 3*x + noise
        var rand = new Random(42);
        var x = new double[n];
        var y = new double[n];

        for (int i = 0; i < n; i++)
        {
            x[i] = rand.NextDouble() * 10;
            y[i] = 2.0 + 3.0 * x[i] + (rand.NextDouble() - 0.5) * 0.1;
        }

        double ulaAvg = 0, mathnetAvg = 0;
        double ulaR2 = 0, mathnetR2 = 0;
        double ulaIntercept = 0, ulaSlope = 0;
        double mathnetIntercept = 0, mathnetSlope = 0;

        // ========== ULA ==========
        {
            // Warmup
            for (int i = 0; i < WARMUP; i++)
            {
                Ula.SimpleRegression(x, y);
            }

            var times = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                (ulaIntercept, ulaSlope, ulaR2) = Ula.SimpleRegression(x, y);
                sw.Stop();
                times[i] = sw.Elapsed.TotalMilliseconds;
            }
            ulaAvg = times.Average();
        }

        // ========== MathNet ==========
        {
            var xArr = x.Select((v, i) => (v, y[i])).ToArray();

            // Warmup
            for (int i = 0; i < WARMUP; i++)
            {
                _ = SimpleRegression.Fit(xArr);
            }

            var times = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                var result = SimpleRegression.Fit(xArr);
                sw.Stop();
                times[i] = sw.Elapsed.TotalMilliseconds;
                mathnetIntercept = result.Item1;
                mathnetSlope = result.Item2;
            }
            mathnetAvg = times.Average();

            // Calculate R²
            var yMean = y.Average();
            var ssRes = x.Select((xi, i) => Math.Pow(y[i] - (mathnetIntercept + mathnetSlope * xi), 2)).Sum();
            var ssTot = y.Select(yi => Math.Pow(yi - yMean, 2)).Sum();
            mathnetR2 = 1 - ssRes / ssTot;
        }

        // Results
        Console.WriteLine($"{"Library",-20} {"Avg Time",12} {"Speedup",10} {"R-squared",12}");
        Console.WriteLine("-".PadRight(55, '-'));
        Console.WriteLine($"{"MathNet",-20} {mathnetAvg,10:F2} ms {"1.00x",10} {mathnetR2,12:F8}");
        Console.WriteLine($"{"ULA (Rust)",-20} {ulaAvg,10:F2} ms {mathnetAvg / ulaAvg,9:F2}x {ulaR2,12:F8}");
        Console.WriteLine($"\nCoefficients: ULA(intercept={ulaIntercept:F4}, slope={ulaSlope:F4})");
        Console.WriteLine($"             MathNet(intercept={mathnetIntercept:F4}, slope={mathnetSlope:F4})");
    }
}
