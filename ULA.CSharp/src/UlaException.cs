namespace ULA;

/// <summary>
/// Exception thrown by ULA operations
/// </summary>
public class UlaException : Exception
{
    /// <summary>Error code from native library</summary>
    public int ErrorCode { get; }

    public UlaException(string message) : base(message)
    {
    }

    public UlaException(string message, int errorCode) : base(message)
    {
        ErrorCode = errorCode;
    }

    public UlaException(string message, Exception innerException) : base(message, innerException)
    {
    }
}
