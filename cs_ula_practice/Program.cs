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