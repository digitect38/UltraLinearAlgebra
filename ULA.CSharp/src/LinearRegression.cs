using System.Runtime.InteropServices;

namespace ULA;

/// <summary>
/// Multiple linear regression model with full statistics
/// </summary>
public class LinearRegression : IDisposable
{
    private LinearRegressionResult _result;
    private bool _disposed;

    /// <summary>Regression coefficients [intercept, β₁, β₂, ...]</summary>
    public double[] Coefficients { get; private set; } = Array.Empty<double>();

    /// <summary>R-squared (coefficient of determination)</summary>
    public double RSquared => _result.RSquared;

    /// <summary>Adjusted R-squared</summary>
    public double AdjustedRSquared => _result.AdjRSquared;

    /// <summary>Standard error of the regression</summary>
    public double StandardError => _result.StdError;

    /// <summary>F-statistic for overall significance</summary>
    public double FStatistic => _result.FStatistic;

    /// <summary>Standard errors for each coefficient</summary>
    public double[] CoefficientStdErrors { get; private set; } = Array.Empty<double>();

    /// <summary>T-statistics for each coefficient</summary>
    public double[] TStatistics { get; private set; } = Array.Empty<double>();

    /// <summary>Number of observations used in fitting</summary>
    public int Observations => (int)_result.NObservations;

    /// <summary>Fit using QR decomposition (default, more stable)</summary>
    public static LinearRegression Fit(double[,] x, double[] y)
        => Fit(x, y, SolveMethod.QR);

    /// <summary>Fit using specified solver method</summary>
    public static LinearRegression Fit(double[,] x, double[] y, SolveMethod method)
        => Fit(x, y, method, UlaBackend.Faer);

    /// <summary>Fit using specified solver method and backend</summary>
    public static LinearRegression Fit(double[,] x, double[] y, SolveMethod method, UlaBackend backend)
    {
        int nRows = x.GetLength(0);
        int nCols = x.GetLength(1);

        if (y.Length != nRows)
            throw new ArgumentException("X and y must have the same number of rows");

        // Convert to column-major format for Rust
        var xColMajor = new double[nRows * nCols];
        for (int i = 0; i < nRows; i++)
            for (int j = 0; j < nCols; j++)
                xColMajor[i + j * nRows] = x[i, j];

        var model = new LinearRegression();
        var xHandle = GCHandle.Alloc(xColMajor, GCHandleType.Pinned);
        var yHandle = GCHandle.Alloc(y, GCHandleType.Pinned);

        try
        {
            int err;
            if (backend == UlaBackend.Faer)
            {
                err = NativeLib.ula_linear_regression_fit(
                    xHandle.AddrOfPinnedObject(),
                    yHandle.AddrOfPinnedObject(),
                    (nuint)nRows, (nuint)nCols,
                    (int)method,
                    ref model._result);
            }
            else
            {
                err = NativeLib.ula_linear_regression_fit_ex(
                    xHandle.AddrOfPinnedObject(),
                    yHandle.AddrOfPinnedObject(),
                    (nuint)nRows, (nuint)nCols,
                    (int)method, (int)backend,
                    ref model._result);
            }

            if (err != 0)
                throw new UlaException($"Linear regression failed with error code {err}", err);

            // Copy coefficients from native memory
            int k = (int)model._result.NumCoefficients;
            model.Coefficients = new double[k];
            model.CoefficientStdErrors = new double[k];
            model.TStatistics = new double[k];

            Marshal.Copy(model._result.Coefficients, model.Coefficients, 0, k);
            Marshal.Copy(model._result.CoefStdErrors, model.CoefficientStdErrors, 0, k);
            Marshal.Copy(model._result.TStatistics, model.TStatistics, 0, k);

            return model;
        }
        finally
        {
            xHandle.Free();
            yHandle.Free();
        }
    }

    /// <summary>Make predictions for new data</summary>
    public double[] Predict(double[,] x)
    {
        int nRows = x.GetLength(0);
        int nCols = x.GetLength(1);

        var xColMajor = new double[nRows * nCols];
        for (int i = 0; i < nRows; i++)
            for (int j = 0; j < nCols; j++)
                xColMajor[i + j * nRows] = x[i, j];

        var predictions = new double[nRows];
        var xHandle = GCHandle.Alloc(xColMajor, GCHandleType.Pinned);
        var coefHandle = GCHandle.Alloc(Coefficients, GCHandleType.Pinned);
        var predHandle = GCHandle.Alloc(predictions, GCHandleType.Pinned);

        try
        {
            NativeLib.ula_linear_regression_predict(
                coefHandle.AddrOfPinnedObject(),
                (nuint)Coefficients.Length,
                xHandle.AddrOfPinnedObject(),
                (nuint)nRows, (nuint)nCols,
                predHandle.AddrOfPinnedObject());

            return predictions;
        }
        finally
        {
            xHandle.Free();
            coefHandle.Free();
            predHandle.Free();
        }
    }

    /// <summary>Print model summary</summary>
    public void PrintSummary()
    {
        Console.WriteLine("Linear Regression Summary");
        Console.WriteLine(new string('=', 50));
        Console.WriteLine($"Observations: {Observations}");
        Console.WriteLine($"R-squared: {RSquared:F6}");
        Console.WriteLine($"Adjusted R-squared: {AdjustedRSquared:F6}");
        Console.WriteLine($"Standard Error: {StandardError:F6}");
        Console.WriteLine($"F-statistic: {FStatistic:F4}");
        Console.WriteLine();
        Console.WriteLine("Coefficients:");
        Console.WriteLine($"{"Name",-12} {"Estimate",12} {"Std.Error",12} {"t-value",10}");
        Console.WriteLine(new string('-', 50));

        for (int i = 0; i < Coefficients.Length; i++)
        {
            string name = i == 0 ? "(Intercept)" : $"X{i}";
            Console.WriteLine($"{name,-12} {Coefficients[i],12:F6} {CoefficientStdErrors[i],12:F6} {TStatistics[i],10:F4}");
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            NativeLib.ula_linear_regression_free(ref _result);
            _disposed = true;
        }
        GC.SuppressFinalize(this);
    }

    ~LinearRegression()
    {
        Dispose();
    }
}
