using System.Reflection;
using System.IO.Compression;
using Microsoft.Win32;

namespace ULA.Setup;

public class InstallerForm : Form
{
    private Label _titleLabel = null!;
    private Label _descLabel = null!;
    private Label _pathLabel = null!;
    private TextBox _pathTextBox = null!;
    private Button _browseButton = null!;
    private CheckBox _addToPathCheckBox = null!;
    private CheckBox _createTemplateCheckBox = null!;
    private ProgressBar _progressBar = null!;
    private Label _statusLabel = null!;
    private Button _installButton = null!;
    private Button _cancelButton = null!;
    private Panel _headerPanel = null!;

    private string _defaultPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
        "ULA");

    public InstallerForm()
    {
        InitializeComponent();
    }

    private void InitializeComponent()
    {
        this.Text = "ULA Setup";
        this.Size = new Size(550, 400);
        this.StartPosition = FormStartPosition.CenterScreen;
        this.FormBorderStyle = FormBorderStyle.FixedDialog;
        this.MaximizeBox = false;
        this.MinimizeBox = false;
        this.BackColor = Color.White;

        // Header panel
        _headerPanel = new Panel
        {
            Dock = DockStyle.Top,
            Height = 70,
            BackColor = Color.FromArgb(45, 45, 48)
        };
        this.Controls.Add(_headerPanel);

        // Title
        _titleLabel = new Label
        {
            Text = "ULA - Ultra Linear Algebra",
            Font = new Font("Segoe UI", 16, FontStyle.Bold),
            ForeColor = Color.White,
            Location = new Point(20, 12),
            AutoSize = true
        };
        _headerPanel.Controls.Add(_titleLabel);

        // Subtitle
        _descLabel = new Label
        {
            Text = "High-performance linear algebra library for C# with Rust backend",
            Font = new Font("Segoe UI", 9),
            ForeColor = Color.LightGray,
            Location = new Point(22, 42),
            AutoSize = true
        };
        _headerPanel.Controls.Add(_descLabel);

        // Path label
        _pathLabel = new Label
        {
            Text = "Installation folder:",
            Font = new Font("Segoe UI", 10),
            Location = new Point(20, 90),
            AutoSize = true
        };
        this.Controls.Add(_pathLabel);

        // Path textbox
        _pathTextBox = new TextBox
        {
            Text = _defaultPath,
            Font = new Font("Segoe UI", 10),
            Location = new Point(20, 115),
            Size = new Size(410, 25)
        };
        this.Controls.Add(_pathTextBox);

        // Browse button
        _browseButton = new Button
        {
            Text = "Browse...",
            Font = new Font("Segoe UI", 9),
            Location = new Point(440, 114),
            Size = new Size(80, 27)
        };
        _browseButton.Click += BrowseButton_Click;
        this.Controls.Add(_browseButton);

        // Options
        _addToPathCheckBox = new CheckBox
        {
            Text = "Add native library folder to system PATH",
            Font = new Font("Segoe UI", 10),
            Location = new Point(20, 160),
            AutoSize = true,
            Checked = true
        };
        this.Controls.Add(_addToPathCheckBox);

        _createTemplateCheckBox = new CheckBox
        {
            Text = "Create sample project",
            Font = new Font("Segoe UI", 10),
            Location = new Point(20, 190),
            AutoSize = true,
            Checked = true
        };
        this.Controls.Add(_createTemplateCheckBox);

        // Progress bar
        _progressBar = new ProgressBar
        {
            Location = new Point(20, 250),
            Size = new Size(500, 25),
            Style = ProgressBarStyle.Continuous
        };
        this.Controls.Add(_progressBar);

        // Status label
        _statusLabel = new Label
        {
            Text = "Ready to install",
            Font = new Font("Segoe UI", 9),
            ForeColor = Color.Gray,
            Location = new Point(20, 280),
            Size = new Size(500, 20)
        };
        this.Controls.Add(_statusLabel);

        // Install button
        _installButton = new Button
        {
            Text = "Install",
            Font = new Font("Segoe UI", 10, FontStyle.Bold),
            Location = new Point(320, 320),
            Size = new Size(100, 35),
            BackColor = Color.FromArgb(0, 122, 204),
            ForeColor = Color.White,
            FlatStyle = FlatStyle.Flat
        };
        _installButton.FlatAppearance.BorderSize = 0;
        _installButton.Click += InstallButton_Click;
        this.Controls.Add(_installButton);

        // Cancel button
        _cancelButton = new Button
        {
            Text = "Cancel",
            Font = new Font("Segoe UI", 10),
            Location = new Point(430, 320),
            Size = new Size(90, 35),
            FlatStyle = FlatStyle.Flat
        };
        _cancelButton.Click += (s, e) => this.Close();
        this.Controls.Add(_cancelButton);
    }

    private void BrowseButton_Click(object? sender, EventArgs e)
    {
        using var dialog = new FolderBrowserDialog
        {
            Description = "Select installation folder",
            SelectedPath = _pathTextBox.Text,
            ShowNewFolderButton = true
        };

        if (dialog.ShowDialog() == DialogResult.OK)
        {
            _pathTextBox.Text = dialog.SelectedPath;
        }
    }

    private async void InstallButton_Click(object? sender, EventArgs e)
    {
        _installButton.Enabled = false;
        _browseButton.Enabled = false;
        _pathTextBox.Enabled = false;
        _addToPathCheckBox.Enabled = false;
        _createTemplateCheckBox.Enabled = false;

        try
        {
            await Task.Run(() => DoInstall());

            _statusLabel.Text = "Installation completed successfully!";
            _statusLabel.ForeColor = Color.Green;
            _installButton.Text = "Done";
            _installButton.BackColor = Color.Green;
            _installButton.Click -= InstallButton_Click;
            _installButton.Click += (s, e) => this.Close();
            _installButton.Enabled = true;
            _cancelButton.Visible = false;

            MessageBox.Show(
                "ULA has been installed successfully to:\n" + _pathTextBox.Text + "\n\n" +
                "You can now reference ULA.CSharp.dll in your projects.",
                "Installation Complete",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            _statusLabel.Text = "Error: " + ex.Message;
            _statusLabel.ForeColor = Color.Red;
            _installButton.Enabled = true;
            _browseButton.Enabled = true;
            _pathTextBox.Enabled = true;
            _addToPathCheckBox.Enabled = true;
            _createTemplateCheckBox.Enabled = true;

            MessageBox.Show(
                "Installation failed:\n" + ex.Message,
                "Error",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
        }
    }

    private void DoInstall()
    {
        string installPath = _pathTextBox.Text;
        bool addToPath = _addToPathCheckBox.Checked;
        bool createTemplate = _createTemplateCheckBox.Checked;

        // Create directories
        UpdateStatus("Creating directories...", 5);
        Directory.CreateDirectory(installPath);
        Directory.CreateDirectory(Path.Combine(installPath, "lib"));
        Directory.CreateDirectory(Path.Combine(installPath, "native"));
        Directory.CreateDirectory(Path.Combine(installPath, "src"));

        // Extract embedded resources
        var assembly = Assembly.GetExecutingAssembly();

        UpdateStatus("Extracting files...", 15);
        ExtractResources(assembly, installPath);

        // Add to PATH if requested
        if (addToPath)
        {
            UpdateStatus("Adding to system PATH...", 70);
            AddToPath(Path.Combine(installPath, "native"));
        }

        // Create sample project if requested
        if (createTemplate)
        {
            UpdateStatus("Creating sample project...", 85);
            CreateSampleProject(installPath);
        }

        // Create uninstaller info
        UpdateStatus("Finalizing installation...", 95);
        CreateUninstallInfo(installPath);

        UpdateStatus("Installation completed!", 100);
    }

    private void UpdateStatus(string message, int progress)
    {
        this.Invoke(() =>
        {
            _statusLabel.Text = message;
            _progressBar.Value = progress;
        });
    }

    private void ExtractResources(Assembly assembly, string installPath)
    {
        // Extract embedded ZIP archive first if it exists
        string? zipResourceName = assembly.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith("ula_package.zip"));

        if (!string.IsNullOrEmpty(zipResourceName))
        {
            using var stream = assembly.GetManifestResourceStream(zipResourceName);
            if (stream != null)
            {
                string tempZip = Path.GetTempFileName();
                using (var fileStream = File.Create(tempZip))
                {
                    stream.CopyTo(fileStream);
                }
                ZipFile.ExtractToDirectory(tempZip, installPath, true);
                File.Delete(tempZip);
                UpdateStatus("Extracting files...", 50);
                return;
            }
        }

        // Extract individual embedded resources
        foreach (var resourceName in assembly.GetManifestResourceNames())
        {
            if (resourceName.Contains("Resources."))
            {
                ExtractResource(assembly, resourceName, installPath);
            }
        }

        UpdateStatus("Extracting files...", 50);
    }

    private void ExtractResource(Assembly assembly, string resourceName, string installPath)
    {
        // Parse resource path: ULA.Setup.Resources.subdir.filename.ext
        string[] parts = resourceName.Split('.');
        int resourcesIndex = Array.IndexOf(parts, "Resources");
        if (resourcesIndex < 0 || resourcesIndex >= parts.Length - 1) return;

        // Reconstruct filename (handle files with dots in name)
        string fileName;
        string subDir = "";

        if (parts.Length - resourcesIndex == 3)
        {
            // No subdirectory: Resources.filename.ext
            fileName = parts[resourcesIndex + 1] + "." + parts[resourcesIndex + 2];
        }
        else if (parts.Length - resourcesIndex >= 4)
        {
            // Has subdirectory: Resources.subdir.filename.ext
            subDir = parts[resourcesIndex + 1];
            fileName = string.Join(".", parts.Skip(resourcesIndex + 2));
        }
        else
        {
            return;
        }

        string targetDir = string.IsNullOrEmpty(subDir)
            ? installPath
            : Path.Combine(installPath, subDir);
        Directory.CreateDirectory(targetDir);

        string targetPath = Path.Combine(targetDir, fileName);

        using var stream = assembly.GetManifestResourceStream(resourceName);
        if (stream != null)
        {
            using var fileStream = File.Create(targetPath);
            stream.CopyTo(fileStream);
        }
    }

    private void AddToPath(string nativePath)
    {
        try
        {
            using var key = Registry.CurrentUser.OpenSubKey(@"Environment", true);

            if (key != null)
            {
                string? currentPath = key.GetValue("Path") as string ?? "";

                if (!currentPath.Contains(nativePath, StringComparison.OrdinalIgnoreCase))
                {
                    string newPath = string.IsNullOrEmpty(currentPath)
                        ? nativePath
                        : currentPath + ";" + nativePath;

                    key.SetValue("Path", newPath, RegistryValueKind.ExpandString);

                    // Notify system of environment change
                    NativeMethods.BroadcastEnvironmentChange();
                }
            }
        }
        catch (Exception)
        {
            // Non-critical, continue installation
        }
    }

    private void CreateSampleProject(string installPath)
    {
        // Create sample project directory
        string sampleDir = Path.Combine(installPath, "samples", "ULA.Sample");
        Directory.CreateDirectory(sampleDir);

        // Build paths
        string libPath = Path.Combine(installPath, "lib", "ULA.CSharp.dll");
        string nativePath = Path.Combine(installPath, "native", "ula.dll");

        // Sample project file
        var csproj = new System.Text.StringBuilder();
        csproj.AppendLine("<Project Sdk=\"Microsoft.NET.Sdk\">");
        csproj.AppendLine();
        csproj.AppendLine("  <PropertyGroup>");
        csproj.AppendLine("    <OutputType>Exe</OutputType>");
        csproj.AppendLine("    <TargetFramework>net8.0</TargetFramework>");
        csproj.AppendLine("    <ImplicitUsings>enable</ImplicitUsings>");
        csproj.AppendLine("    <Nullable>enable</Nullable>");
        csproj.AppendLine("  </PropertyGroup>");
        csproj.AppendLine();
        csproj.AppendLine("  <ItemGroup>");
        csproj.AppendLine("    <Reference Include=\"ULA.CSharp\">");
        csproj.AppendLine("      <HintPath>" + libPath + "</HintPath>");
        csproj.AppendLine("    </Reference>");
        csproj.AppendLine("  </ItemGroup>");
        csproj.AppendLine();
        csproj.AppendLine("  <ItemGroup>");
        csproj.AppendLine("    <ContentWithTargetPath Include=\"" + nativePath + "\"");
        csproj.AppendLine("                           TargetPath=\"ula.dll\"");
        csproj.AppendLine("                           CopyToOutputDirectory=\"PreserveNewest\" />");
        csproj.AppendLine("  </ItemGroup>");
        csproj.AppendLine();
        csproj.AppendLine("</Project>");
        File.WriteAllText(Path.Combine(sampleDir, "ULA.Sample.csproj"), csproj.ToString());

        // Sample program
        var program = new System.Text.StringBuilder();
        program.AppendLine("using ULA;");
        program.AppendLine();
        program.AppendLine("// Initialize ULA with auto-detected backend");
        program.AppendLine("Ula.Initialize(UlaBackend.Auto);");
        program.AppendLine();
        program.AppendLine("Console.WriteLine($\"ULA initialized with backend: {Ula.CurrentBackend}\");");
        program.AppendLine("Console.WriteLine($\"Available backends: {string.Join(\", \", Ula.AvailableBackends)}\");");
        program.AppendLine();
        program.AppendLine("// Matrix multiplication example");
        program.AppendLine("Console.WriteLine(\"\\n=== Matrix Multiplication ===\");");
        program.AppendLine("var a = new double[,] { { 1, 2 }, { 3, 4 } };");
        program.AppendLine("var b = new double[,] { { 5, 6 }, { 7, 8 } };");
        program.AppendLine("var c = new double[2, 2];");
        program.AppendLine();
        program.AppendLine("Ula.Gemm(a, b, c);");
        program.AppendLine();
        program.AppendLine("Console.WriteLine(\"A * B =\");");
        program.AppendLine("for (int i = 0; i < 2; i++)");
        program.AppendLine("    Console.WriteLine($\"  [{c[i, 0]:F1}, {c[i, 1]:F1}]\");");
        program.AppendLine();
        program.AppendLine("// QR decomposition example");
        program.AppendLine("Console.WriteLine(\"\\n=== QR Decomposition ===\");");
        program.AppendLine("var (Q, R) = Ula.QR(a);");
        program.AppendLine("Console.WriteLine($\"Q dimensions: {Q.GetLength(0)}x{Q.GetLength(1)}\");");
        program.AppendLine("Console.WriteLine($\"R dimensions: {R.GetLength(0)}x{R.GetLength(1)}\");");
        program.AppendLine();
        program.AppendLine("// SVD example");
        program.AppendLine("Console.WriteLine(\"\\n=== SVD Decomposition ===\");");
        program.AppendLine("var (U, S, Vt) = Ula.SVD(a);");
        program.AppendLine("Console.WriteLine($\"Singular values: [{string.Join(\", \", S.Select(x => x.ToString(\"F4\")))}]\");");
        program.AppendLine();
        program.AppendLine("// Linear regression example");
        program.AppendLine("Console.WriteLine(\"\\n=== Linear Regression ===\");");
        program.AppendLine("var X = new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } };");
        program.AppendLine("var y = new double[] { 2.1, 4.0, 5.9, 8.1, 9.8 };");
        program.AppendLine();
        program.AppendLine("using var model = LinearRegression.Fit(X, y, SolveMethod.QR);");
        program.AppendLine("model.PrintSummary();");
        program.AppendLine();
        program.AppendLine("Console.WriteLine(\"\\nPress any key to exit...\");");
        program.AppendLine("Console.ReadKey();");
        File.WriteAllText(Path.Combine(sampleDir, "Program.cs"), program.ToString());
    }

    private void CreateUninstallInfo(string installPath)
    {
        // Create uninstall script
        var uninstallScript = new System.Text.StringBuilder();
        uninstallScript.AppendLine("@echo off");
        uninstallScript.AppendLine("echo Uninstalling ULA...");
        uninstallScript.AppendLine();
        uninstallScript.AppendLine(":: Remove installation directory");
        uninstallScript.AppendLine("rd /s /q \"" + installPath + "\" 2>nul");
        uninstallScript.AppendLine();
        uninstallScript.AppendLine("echo ULA has been uninstalled.");
        uninstallScript.AppendLine("pause");
        File.WriteAllText(Path.Combine(installPath, "uninstall.bat"), uninstallScript.ToString());

        // Create install info file
        var installInfo = new System.Text.StringBuilder();
        installInfo.AppendLine("ULA Installation");
        installInfo.AppendLine("================");
        installInfo.AppendLine("Version: 1.0.0");
        installInfo.AppendLine("Install Date: " + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"));
        installInfo.AppendLine("Install Path: " + installPath);
        installInfo.AppendLine();
        installInfo.AppendLine("Files:");
        installInfo.AppendLine("  lib/ULA.CSharp.dll - C# wrapper library");
        installInfo.AppendLine("  native/ula.dll - Native Rust library");
        installInfo.AppendLine("  src/ - Source files (optional reference)");
        installInfo.AppendLine("  samples/ - Sample project");
        installInfo.AppendLine();
        installInfo.AppendLine("To uninstall, run uninstall.bat or delete this folder.");
        File.WriteAllText(Path.Combine(installPath, "install.info"), installInfo.ToString());
    }
}

internal static class NativeMethods
{
    [System.Runtime.InteropServices.DllImport("user32.dll", SetLastError = true)]
    private static extern IntPtr SendMessageTimeout(
        IntPtr hWnd, int Msg, IntPtr wParam, string lParam,
        uint fuFlags, uint uTimeout, out IntPtr lpdwResult);

    private const int HWND_BROADCAST = 0xffff;
    private const int WM_SETTINGCHANGE = 0x001A;
    private const int SMTO_ABORTIFHUNG = 0x0002;

    public static void BroadcastEnvironmentChange()
    {
        SendMessageTimeout(
            (IntPtr)HWND_BROADCAST,
            WM_SETTINGCHANGE,
            IntPtr.Zero,
            "Environment",
            SMTO_ABORTIFHUNG,
            5000,
            out _);
    }
}
