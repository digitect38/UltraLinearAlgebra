using System;
using System.Diagnostics;
using ULA;

/// <summary>
/// Pseudo-inverse and least squares benchmark
/// Uses installed ULA library from C:\Program Files\ULA
/// </summary>
class PinvBenchmark
{
    const int WARMUP = 3;
    const int RUNS = 10;

    public static void Run()
    {
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Pseudo-Inverse Benchmark: Faer vs CUDA");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        var sizes = new[] { 100, 200, 500, 1000, 2000 };

        Console.WriteLine($"{"Size",-12} {"Faer (ms)",-14} {"CUDA (ms)",-14} {"Speedup",-10}");
        Console.WriteLine("-".PadRight(55, '-'));

        foreach (var size in sizes)
        {
            RunPinvBenchmark(size);
        }

        Console.WriteLine();
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine("Least Squares Benchmark: Faer vs CUDA");
        Console.WriteLine("=".PadRight(70, '='));
        Console.WriteLine();

        var lsSizes = new (int m, int n)[] { 
            (500, 100), 
            (1000, 200), 
            (2000, 500), 
            (5000, 1000),
            (10000, 500)
        };

        Console.WriteLine($"{"Size (m×n)",-14} {"Faer (ms)",-14} {"CUDA (ms)",-14} {"Speedup",-10}");
        Console.WriteLine("-".PadRight(55, '-'));

        foreach (var (m, n) in lsSizes)
        {
            RunLeastSquaresBenchmark(m, n);
        }
    }

    static void RunPinvBenchmark(int size)
    {
        var rand = new Random(42);
        var a = new double[size, size];
        
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                a[i, j] = rand.NextDouble();

        // Faer benchmark
        Ula.Initialize(UlaBackend.Faer);
        
        // Warmup
        for (int i = 0; i < WARMUP; i++)
            Ula.PseudoInverse(a);

        var faerTimes = new double[RUNS];
        for (int i = 0; i < RUNS; i++)
        {
            var sw = Stopwatch.StartNew();
            Ula.PseudoInverse(a);
            sw.Stop();
            faerTimes[i] = sw.Elapsed.TotalMilliseconds;
        }
        double faerAvg = Average(faerTimes);

        // CUDA benchmark
        double cudaAvg = 0;
        if (Ula.IsAvailable(UlaBackend.Cuda))
        {
            Ula.Initialize(UlaBackend.Cuda);
            
            // Warmup
            for (int i = 0; i < WARMUP; i++)
                Ula.PseudoInverse(a);

            var cudaTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                Ula.PseudoInverse(a);
                sw.Stop();
                cudaTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            cudaAvg = Average(cudaTimes);
        }

        string speedup = cudaAvg > 0 ? $"{faerAvg / cudaAvg:F2}x" : "N/A";
        Console.WriteLine($"{size}×{size,-7} {faerAvg,12:F2} {cudaAvg,12:F2} {speedup,10}");
    }

    static void RunLeastSquaresBenchmark(int m, int n)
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

        // Faer benchmark
        Ula.Initialize(UlaBackend.Faer);
        
        // Warmup
        for (int i = 0; i < WARMUP; i++)
            Ula.LeastSquares(a, b);

        var faerTimes = new double[RUNS];
        for (int i = 0; i < RUNS; i++)
        {
            var sw = Stopwatch.StartNew();
            Ula.LeastSquares(a, b);
            sw.Stop();
            faerTimes[i] = sw.Elapsed.TotalMilliseconds;
        }
        double faerAvg = Average(faerTimes);

        // CUDA benchmark
        double cudaAvg = 0;
        if (Ula.IsAvailable(UlaBackend.Cuda))
        {
            Ula.Initialize(UlaBackend.Cuda);
            
            // Warmup
            for (int i = 0; i < WARMUP; i++)
                Ula.LeastSquares(a, b);

            var cudaTimes = new double[RUNS];
            for (int i = 0; i < RUNS; i++)
            {
                var sw = Stopwatch.StartNew();
                Ula.LeastSquares(a, b);
                sw.Stop();
                cudaTimes[i] = sw.Elapsed.TotalMilliseconds;
            }
            cudaAvg = Average(cudaTimes);
        }

        string speedup = cudaAvg > 0 ? $"{faerAvg / cudaAvg:F2}x" : "N/A";
        Console.WriteLine($"{m}×{n,-8} {faerAvg,12:F2} {cudaAvg,12:F2} {speedup,10}");
    }

    static double Average(double[] arr)
    {
        double sum = 0;
        foreach (var v in arr) sum += v;
        return sum / arr.Length;
    }
}
