@echo off
setlocal enabledelayedexpansion

:: ULA Project Creator
:: Creates a new C# console project configured with ULA (source-file approach)

echo.
echo ============================================
echo   ULA Project Creator
echo   Creates a new C# project with ULA support
echo ============================================
echo.

:: Get script directory (ULA installation folder)
set "ULA_DIR=%~dp0"
set "ULA_DIR=%ULA_DIR:~0,-1%"

:: Check if source files exist
if not exist "%ULA_DIR%\src\Ula.cs" (
    echo ERROR: ULA source files not found in %ULA_DIR%\src\
    echo Please ensure ULA is properly installed.
    pause
    exit /b 1
)

:: Check if ula.dll exists in native folder
if not exist "%ULA_DIR%\native\ula.dll" (
    echo ERROR: ula.dll not found in %ULA_DIR%\native\
    echo Please ensure ULA is properly installed.
    pause
    exit /b 1
)

:: Get project name from user
set /p "PROJECT_NAME=Enter project name: "

if "%PROJECT_NAME%"=="" (
    echo ERROR: Project name cannot be empty.
    pause
    exit /b 1
)

:: Get target directory
set "DEFAULT_DIR=%CD%"
echo.
echo Where would you like to create the project?
echo   [1] Current directory: %DEFAULT_DIR%
echo   [2] Specify custom path
echo.
set /p "DIR_CHOICE=Enter choice (1 or 2): "

if "%DIR_CHOICE%"=="2" (
    set /p "TARGET_DIR=Enter full path: "
) else (
    set "TARGET_DIR=%DEFAULT_DIR%"
)

:: Create project directory
set "PROJECT_DIR=%TARGET_DIR%\%PROJECT_NAME%"

if exist "%PROJECT_DIR%" (
    echo.
    echo WARNING: Directory %PROJECT_DIR% already exists.
    set /p "OVERWRITE=Overwrite? (y/n): "
    if /i not "!OVERWRITE!"=="y" (
        echo Cancelled.
        pause
        exit /b 0
    )
    rd /s /q "%PROJECT_DIR%" 2>nul
)

echo.
echo Creating project: %PROJECT_NAME%
echo Location: %PROJECT_DIR%
echo.

:: Create directory
mkdir "%PROJECT_DIR%" 2>nul
if errorlevel 1 (
    echo ERROR: Failed to create directory.
    pause
    exit /b 1
)

:: Create .csproj file
echo Creating project file...
(
echo ^<Project Sdk="Microsoft.NET.Sdk"^>
echo.
echo   ^<PropertyGroup^>
echo     ^<OutputType^>Exe^</OutputType^>
echo     ^<TargetFramework^>net8.0^</TargetFramework^>
echo     ^<ImplicitUsings^>enable^</ImplicitUsings^>
echo     ^<Nullable^>enable^</Nullable^>
echo     ^<AllowUnsafeBlocks^>true^</AllowUnsafeBlocks^>
echo   ^</PropertyGroup^>
echo.
echo   ^<ItemGroup^>
echo     ^<None Include="ula.dll"^>
echo       ^<CopyToOutputDirectory^>PreserveNewest^</CopyToOutputDirectory^>
echo     ^</None^>
echo   ^</ItemGroup^>
echo.
echo ^</Project^>
) > "%PROJECT_DIR%\%PROJECT_NAME%.csproj"

:: Copy all ULA source files
echo Copying ULA source files...
for %%f in ("%ULA_DIR%\src\*.cs") do (
    copy "%%f" "%PROJECT_DIR%\" >nul
    if errorlevel 1 (
        echo ERROR: Failed to copy %%~nxf
        pause
        exit /b 1
    )
)

:: Copy ula.dll
echo Copying native library...
copy "%ULA_DIR%\native\ula.dll" "%PROJECT_DIR%\ula.dll" >nul
if errorlevel 1 (
    echo ERROR: Failed to copy ula.dll
    pause
    exit /b 1
)

:: Create Program.cs
echo Creating Program.cs...
(
echo using ULA;
echo.
echo // Initialize ULA with auto-detected backend
echo if ^(!Ula.Initialize^(UlaBackend.Auto^)^)
echo {
echo     Console.WriteLine^("Failed to initialize ULA!"^);
echo     return;
echo }
echo.
echo Console.WriteLine^($"ULA initialized with backend: {Ula.CurrentBackend}"^);
echo Console.WriteLine^($"Available backends: {string.Join^(", ", Ula.AvailableBackends^)}"^);
echo.
echo // Matrix multiplication example
echo Console.WriteLine^("\n=== Matrix Multiplication ==="^);
echo var a = new double[,] { { 1, 2 }, { 3, 4 } };
echo var b = new double[,] { { 5, 6 }, { 7, 8 } };
echo var c = new double[2, 2];
echo.
echo Ula.Gemm^(a, b, c^);
echo.
echo Console.WriteLine^("A * B ="^);
echo Console.WriteLine^($"  [{c[0,0]}, {c[0,1]}]"^);
echo Console.WriteLine^($"  [{c[1,0]}, {c[1,1]}]"^);
echo // Expected: [19, 22], [43, 50]
echo.
echo // QR decomposition example
echo Console.WriteLine^("\n=== QR Decomposition ==="^);
echo var ^(Q, R^) = Ula.QR^(a^);
echo Console.WriteLine^($"Q dimensions: {Q.GetLength^(0^)}x{Q.GetLength^(1^)}"^);
echo Console.WriteLine^($"R dimensions: {R.GetLength^(0^)}x{R.GetLength^(1^)}"^);
echo.
echo // SVD example
echo Console.WriteLine^("\n=== SVD Decomposition ==="^);
echo var ^(U, S, Vt^) = Ula.SVD^(a^);
echo Console.WriteLine^($"Singular values: [{string.Join^(", ", S.Select^(x =^> x.ToString^("F4"^)^)^)}]"^);
echo.
echo // Linear regression example
echo Console.WriteLine^("\n=== Simple Linear Regression ==="^);
echo var xData = new double[] { 1, 2, 3, 4, 5 };
echo var yData = new double[] { 2.1, 4.0, 5.9, 8.1, 9.8 };
echo var ^(intercept, slope, r2^) = Ula.SimpleRegression^(xData, yData^);
echo Console.WriteLine^($"y = {intercept:F4} + {slope:F4} * x"^);
echo Console.WriteLine^($"R-squared: {r2:F4}"^);
) > "%PROJECT_DIR%\Program.cs"

:: Count copied files
set "FILE_COUNT=0"
for %%f in ("%PROJECT_DIR%\*.cs") do set /a FILE_COUNT+=1

:: Success message
echo.
echo ============================================
echo   Project created successfully!
echo ============================================
echo.
echo Project location: %PROJECT_DIR%
echo.
echo Files created:
echo   - %PROJECT_NAME%.csproj  (project file)
echo   - Program.cs             (sample code)
echo   - %FILE_COUNT% ULA source files:
for %%f in ("%PROJECT_DIR%\*.cs") do (
    if not "%%~nxf"=="Program.cs" echo     - %%~nxf
)
echo   - ula.dll                (native library)
echo.
echo To build and run:
echo   cd "%PROJECT_DIR%"
echo   dotnet build
echo   dotnet run
echo.
echo Or open the project in Visual Studio / VS Code.
echo.

:: Ask to open in explorer
set /p "OPEN_FOLDER=Open project folder in Explorer? (y/n): "
if /i "%OPEN_FOLDER%"=="y" (
    explorer "%PROJECT_DIR%"
)

echo.
pause
