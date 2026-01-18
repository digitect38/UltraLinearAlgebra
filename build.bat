@echo off
echo ========================================
echo ULA Build Script
echo ========================================
echo.

:: Build Rust library
echo [1/4] Building Rust library (ula_impl)...
cd ula_impl
cargo build --release
if errorlevel 1 (
    echo ERROR: Rust build failed!
    pause
    exit /b 1
)
cd ..

:: Copy DLL to ULA.CSharp native folder
echo [2/4] Building ULA.CSharp...
copy /Y ula_impl\target\release\ula.dll ULA.CSharp\native\
cd ULA.CSharp
dotnet build -c Release
if errorlevel 1 (
    echo ERROR: ULA.CSharp build failed!
    pause
    exit /b 1
)
cd ..

:: Build ULA.Setup
echo [3/4] Building ULA.Setup...
copy /Y ULA.CSharp\bin\Release\net8.0\ULA.CSharp.dll ULA.Setup\Resources\lib\
copy /Y ULA.CSharp\bin\Release\net8.0\ula.dll ULA.Setup\Resources\native\
cd ULA.Setup
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:EnableCompressionInSingleFile=true -o ..\publish
if errorlevel 1 (
    echo ERROR: ULA.Setup build failed!
    pause
    exit /b 1
)
cd ..

:: Build csharp_app (requires ULA to be installed first)
echo [4/4] Building csharp_app...
cd csharp_app
dotnet build -c Release
if errorlevel 1 (
    echo WARNING: csharp_app build failed - run setup.exe first to install ULA
)
cd ..

echo.
echo ========================================
echo Build Complete!
echo ========================================
echo.
echo Output:
echo   - ula_impl\target\release\ula.dll (Native library)
echo   - ULA.CSharp\bin\Release\net8.0\ULA.CSharp.dll (C# wrapper)
echo   - publish\ULA.Setup.exe (Installer)
echo.
echo Run publish\ULA.Setup.exe to install ULA to Program Files
echo.
pause
