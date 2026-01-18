using System.Runtime.InteropServices;

namespace ULA;

/// <summary>
/// FFI structure for matrix data
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct MatrixFFI
{
    public IntPtr Data;
    public nuint Rows;
    public nuint Cols;
}

/// <summary>
/// FFI structure for linear regression results
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct LinearRegressionResult
{
    public IntPtr Coefficients;
    public nuint NumCoefficients;
    public double RSquared;
    public double AdjRSquared;
    public double StdError;
    public double FStatistic;
    public IntPtr CoefStdErrors;
    public IntPtr TStatistics;
    public nuint NObservations;
    public int ErrorCode;
}

/// <summary>
/// Native library P/Invoke bindings for ULA
/// </summary>
internal static class NativeLib
{
    private const string LibName = "ula";

    // ========== Unified API (Uses Global Backend) ==========

    [DllImport(LibName)]
    public static extern int ula_initialize(int backend);

    [DllImport(LibName)]
    public static extern int ula_get_backend();

    [DllImport(LibName)]
    public static extern uint ula_get_available_backends();

    [DllImport(LibName)]
    public static extern int ula_gemm(
        IntPtr aData, IntPtr bData, IntPtr cData,
        nuint m, nuint n, nuint k);

    [DllImport(LibName)]
    public static extern int ula_qr(
        IntPtr aData, nuint m, nuint n,
        IntPtr qResult, IntPtr rResult);

    [DllImport(LibName)]
    public static extern int ula_cholesky(
        IntPtr aData, nuint n, IntPtr lResult);

    [DllImport(LibName)]
    public static extern int ula_svd(
        IntPtr aData, nuint m, nuint n,
        IntPtr uResult, IntPtr sResult, IntPtr vtResult);

    [DllImport(LibName)]
    public static extern int ula_solve_qr(
        IntPtr aData, IntPtr bData, nuint m, nuint n, IntPtr xResult);

    [DllImport(LibName)]
    public static extern int ula_solve_cholesky(
        IntPtr aData, IntPtr bData, nuint n, IntPtr xResult);

    [DllImport(LibName)]
    public static extern int ula_pinv_unified(
        IntPtr aData, nuint m, nuint n, double tolerance, IntPtr result);

    [DllImport(LibName)]
    public static extern int ula_lstsq_unified(
        IntPtr aData, IntPtr bData, nuint m, nuint n, IntPtr xResult);

    // ========== Tikhonov Regularization / Pseudo-Inverse Settings ==========

    [DllImport(LibName)]
    public static extern int ula_set_pinv_method(int method);

    [DllImport(LibName)]
    public static extern int ula_get_pinv_method();

    [DllImport(LibName)]
    public static extern int ula_set_tikhonov_lambda(double lambda);

    [DllImport(LibName)]
    public static extern double ula_get_tikhonov_lambda();

    [DllImport(LibName)]
    public static extern int ula_pinv_tikhonov(
        IntPtr aData, nuint m, nuint n, double lambda, IntPtr result);

    [DllImport(LibName)]
    public static extern int ula_lstsq_tikhonov(
        IntPtr aData, IntPtr bData, nuint m, nuint n, double lambda, IntPtr xResult);

    [DllImport(LibName)]
    public static extern int ula_simple_regression(
        IntPtr xData, IntPtr yData, nuint n,
        out double intercept, out double slope, out double rSquared);

    // ========== Legacy Functions ==========

    [DllImport(LibName)]
    public static extern void ula_matmul(ref MatrixFFI a, ref MatrixFFI b, ref MatrixFFI c);

    [DllImport(LibName)]
    public static extern int ula_linear_regression_fit(
        IntPtr xData, IntPtr yData, nuint nRows, nuint nCols,
        int method, ref LinearRegressionResult result);

    [DllImport(LibName)]
    public static extern void ula_linear_regression_free(ref LinearRegressionResult result);

    [DllImport(LibName)]
    public static extern int ula_linear_regression_predict(
        IntPtr coefficients, nuint numCoefficients,
        IntPtr xData, nuint nRows, nuint nCols,
        IntPtr predictions);

    [DllImport(LibName)]
    public static extern int ula_pinv(
        IntPtr aData, nuint m, nuint n,
        double tolerance, IntPtr result);

    [DllImport(LibName)]
    public static extern int ula_lstsq(
        IntPtr aData, IntPtr bData,
        nuint m, nuint n, IntPtr xResult);

    // ========== Explicit Backend Selection ==========

    [DllImport(LibName)]
    public static extern int ula_matmul_ex(
        ref MatrixFFI a, ref MatrixFFI b, ref MatrixFFI c, int backend);

    [DllImport(LibName)]
    public static extern int ula_qr_ex(
        IntPtr aData, nuint m, nuint n,
        IntPtr qResult, IntPtr rResult, int backend);

    [DllImport(LibName)]
    public static extern int ula_cholesky_ex(
        IntPtr aData, nuint n, IntPtr lResult, int backend);

    [DllImport(LibName)]
    public static extern int ula_svd_ex(
        IntPtr aData, nuint m, nuint n,
        IntPtr uResult, IntPtr sResult, IntPtr vtResult, int backend);

    [DllImport(LibName)]
    public static extern int ula_linear_regression_fit_ex(
        IntPtr xData, IntPtr yData, nuint nRows, nuint nCols,
        int method, int backend, ref LinearRegressionResult result);

    // ========== CUDA Lifecycle ==========

    [DllImport(LibName)]
    public static extern int ula_cuda_init();

    [DllImport(LibName)]
    public static extern int ula_cuda_cleanup();

    [DllImport(LibName)]
    public static extern int ula_cuda_available();

    // ========== DMD (Dynamic Mode Decomposition) ==========

    [DllImport(LibName)]
    public static extern int ula_dmd(
        IntPtr snapshots, nuint n, nuint m,
        double lambda, nuint rank,
        ref DmdResultFFI result);

    [DllImport(LibName)]
    public static extern int ula_dmd_svd(
        IntPtr snapshots, nuint n, nuint m,
        nuint rank, double lambda,
        ref DmdResultFFI result);

    [DllImport(LibName)]
    public static extern void ula_dmd_free(ref DmdResultFFI result);
}

/// <summary>
/// FFI structure for DMD results
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct DmdResultFFI
{
    public IntPtr EigenvaluesReal;
    public IntPtr EigenvaluesImag;
    public IntPtr Modes;
    public IntPtr AMatrix;
    public nuint NumModes;
    public nuint NumState;
    public int ErrorCode;
}
