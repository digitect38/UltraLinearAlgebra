using System;
using System.Diagnostics;
using System.Linq;
using ULA;

/// <summary>
/// DMD (Dynamic Mode Decomposition) benchmark and demonstration
/// </summary>
class DmdBenchmark
{
    const int WARMUP = 2;
    const int RUNS = 5;

    public static void Run()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Dynamic Mode Decomposition (DMD) Benchmark");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        // Initialize ULA
        if (!Ula.Initialize(UlaBackend.Auto))
        {
            Console.WriteLine("ERROR: Failed to initialize ULA library.");
            return;
        }

        Console.WriteLine($"Backend: {Ula.CurrentBackend}");
        Console.WriteLine($"Tikhonov Lambda: {Ula.TikhonovLambda}");
        Console.WriteLine();

        // Test 1: Simple oscillating system
        RunOscillatorTest();

        Console.WriteLine();

        // Test 2: Multi-mode system
        RunMultiModeTest();

        Console.WriteLine();

        // Test 3: Performance benchmark
        RunPerformanceBenchmark();
    }

    static void RunOscillatorTest()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Test 1: Simple Damped Oscillator");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        // Create a simple damped oscillator: x(t) = e^(-0.1t) * cos(2*pi*0.1*t)
        int n = 10;    // State dimension (spatial points)
        int m = 100;   // Number of time snapshots
        double dt = 0.1;

        var snapshots = new double[n, m];
        double decay = 0.1;
        double freq = 0.1;  // cycles per time unit

        for (int t = 0; t < m; t++)
        {
            double time = t * dt;
            double amplitude = Math.Exp(-decay * time);
            double phase = 2 * Math.PI * freq * time;

            for (int i = 0; i < n; i++)
            {
                // Spatial mode: sin wave
                double spatial = Math.Sin(Math.PI * (i + 1) / (n + 1));
                snapshots[i, t] = amplitude * Math.Cos(phase) * spatial;
            }
        }

        Console.WriteLine($"Data: {n} spatial points x {m} time snapshots");
        Console.WriteLine($"True dynamics: decay rate = {decay}, frequency = {freq} Hz");
        Console.WriteLine();

        // Compute DMD
        using var dmdResult = Ula.DMD(snapshots, lambda: 0.01);

        Console.WriteLine("DMD Results:");
        Console.WriteLine("-".PadRight(60, '-'));

        var mags = dmdResult.EigenvalueMagnitudes;
        var rates = dmdResult.GrowthRates;
        var freqs = dmdResult.Frequencies;

        // Show top 3 modes
        Console.WriteLine($"{"Mode",-6} {"Magnitude",-12} {"Growth Rate",-14} {"Frequency",-12}");
        Console.WriteLine("-".PadRight(60, '-'));

        for (int i = 0; i < Math.Min(3, dmdResult.NumModes); i++)
        {
            Console.WriteLine($"{i + 1,-6} {mags[i],-12:F6} {rates[i] / dt,-14:F6} {Math.Abs(freqs[i]) / dt,-12:F6}");
        }

        Console.WriteLine();
        Console.WriteLine($"Expected: Growth rate ~ -{decay}, Frequency ~ {freq}");

        // Check accuracy
        double estimatedDecay = -rates[0] / dt;
        double estimatedFreq = Math.Abs(freqs[0]) / dt;
        Console.WriteLine($"Estimated: Growth rate ~ {-estimatedDecay:F4}, Frequency ~ {estimatedFreq:F4}");
    }

    static void RunMultiModeTest()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Test 2: Multi-Mode System (3 frequencies)");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        int n = 20;
        int m = 200;
        double dt = 0.05;

        // Three modes with different frequencies and decay rates
        var modes = new (double freq, double decay, double amplitude)[]
        {
            (0.5, 0.02, 1.0),   // Mode 1: 0.5 Hz, slow decay
            (1.2, 0.05, 0.5),   // Mode 2: 1.2 Hz, medium decay
            (2.0, 0.1, 0.3),    // Mode 3: 2.0 Hz, fast decay
        };

        var snapshots = new double[n, m];
        var rand = new Random(42);

        for (int t = 0; t < m; t++)
        {
            double time = t * dt;

            for (int i = 0; i < n; i++)
            {
                double value = 0;

                for (int mode = 0; mode < modes.Length; mode++)
                {
                    var (freq, decay, amp) = modes[mode];
                    double spatial = Math.Sin(Math.PI * (mode + 1) * (i + 1) / (n + 1));
                    double temporal = Math.Exp(-decay * time) * Math.Cos(2 * Math.PI * freq * time);
                    value += amp * spatial * temporal;
                }

                // Add small noise
                value += (rand.NextDouble() - 0.5) * 0.01;
                snapshots[i, t] = value;
            }
        }

        Console.WriteLine($"Data: {n} spatial points x {m} time snapshots");
        Console.WriteLine("True modes:");
        foreach (var (freq, decay, amp) in modes)
            Console.WriteLine($"  Freq={freq} Hz, Decay={decay}, Amplitude={amp}");
        Console.WriteLine();

        // DMD with standard method
        var sw = Stopwatch.StartNew();
        using var dmdResult = Ula.DMD(snapshots, lambda: 0.001);
        sw.Stop();

        Console.WriteLine($"DMD computed in {sw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        dmdResult.PrintSummary(6);

        Console.WriteLine();

        // DMD with SVD method
        sw.Restart();
        using var dmdSvd = Ula.DMD_SVD(snapshots, rank: 6, lambda: 0.001);
        sw.Stop();

        Console.WriteLine($"\nDMD_SVD (rank=6) computed in {sw.ElapsedMilliseconds} ms");
        dmdSvd.PrintSummary(6);
    }

    static void RunPerformanceBenchmark()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Test 3: Performance Benchmark");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        var sizes = new (int n, int m)[]
        {
            (10, 50),
            (50, 100),
            (100, 200),
            (200, 500),
            (500, 1000),
        };

        Console.WriteLine($"{"Size",-14} {"DMD (ms)",-12} {"DMD_SVD (ms)",-14} {"Speedup",-10}");
        Console.WriteLine("-".PadRight(55, '-'));

        foreach (var (n, m) in sizes)
        {
            // Generate random data
            var rand = new Random(42);
            var snapshots = new double[n, m];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    snapshots[i, j] = rand.NextDouble();

            // Warmup
            for (int i = 0; i < WARMUP; i++)
            {
                using var _ = Ula.DMD(snapshots, lambda: 0.01);
            }

            // DMD benchmark
            var dmdTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                using var _ = Ula.DMD(snapshots, lambda: 0.01);
                sw.Stop();
                dmdTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            double dmdAvg = dmdTimes.Average();

            // Warmup DMD_SVD
            for (int i = 0; i < WARMUP; i++)
            {
                using var _ = Ula.DMD_SVD(snapshots, rank: Math.Min(n, m - 1), lambda: 0.01);
            }

            // DMD_SVD benchmark
            var svdTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                using var _ = Ula.DMD_SVD(snapshots, rank: Math.Min(n, m - 1), lambda: 0.01);
                sw.Stop();
                svdTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            double svdAvg = svdTimes.Average();

            string speedup = svdAvg < dmdAvg
                ? $"{dmdAvg / svdAvg:F2}x (SVD)"
                : $"{svdAvg / dmdAvg:F2}x (DMD)";

            Console.WriteLine($"{n}×{m,-8} {dmdAvg,10:F2} {svdAvg,12:F2}   {speedup}");
        }

        Console.WriteLine();
        Console.WriteLine("Note: DMD uses direct eigendecomposition of A (n×n).");
        Console.WriteLine("      DMD_SVD uses SVD-based projection (more efficient for n >> m).");
    }
}
