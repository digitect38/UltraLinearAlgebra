# DMD (Dynamic Mode Decomposition) Application Guide

## 1. Introduction

Dynamic Mode Decomposition (DMD) is a data-driven method for analyzing time-series data to extract spatiotemporal patterns. This guide provides practical guidelines for applying DMD to CMP (Chemical Mechanical Planarization) and EPD (Endpoint Detection) sensor data analysis.

## 2. Mathematical Foundation

### 2.1 Basic DMD Algorithm

Given a sequence of snapshots $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_m]$, DMD finds the best-fit linear operator $\mathbf{A}$ such that:

$$\mathbf{x}_{k+1} \approx \mathbf{A} \cdot \mathbf{x}_k$$

The algorithm:
1. Split data: $\mathbf{X}_1 = [\mathbf{x}_1, \ldots, \mathbf{x}_{m-1}]$, $\mathbf{X}_2 = [\mathbf{x}_2, \ldots, \mathbf{x}_m]$
2. Compute $\mathbf{A} = \mathbf{X}_2 \cdot \mathbf{X}_1^+$ (pseudo-inverse)
3. Eigendecompose $\mathbf{A}$ to get modes and frequencies

### 2.2 Connection to Tikhonov Regularization

The pseudo-inverse $\mathbf{X}_1^+$ can be ill-conditioned with noisy data. Tikhonov regularization stabilizes this:

$$\mathbf{X}_{1,\lambda}^+ = (\mathbf{X}_1^\top \mathbf{X}_1 + \lambda \mathbf{I})^{-1} \mathbf{X}_1^\top$$

For SVD-based DMD, this becomes a filter on singular values:

$$\sigma^+ = \frac{\sigma}{\sigma^2 + \lambda}$$

**Why Tikhonov helps:**
- Suppresses noise amplification from small singular values
- Provides smooth, physically meaningful modes
- Prevents overfitting to measurement noise

### 2.3 Eigenvalue Interpretation

For each eigenvalue $\lambda_i = |\lambda_i| \cdot e^{i\theta_i}$:

| Property | Formula | Physical Meaning |
|----------|---------|------------------|
| Magnitude | $\|\lambda_i\|$ | Stability ($< 1$: decay, $> 1$: growth) |
| Growth Rate | $\frac{\ln|\lambda_i|}{\Delta t}$ | Exponential decay/growth rate |
| Frequency | $\frac{\theta_i}{2\pi \cdot \Delta t}$ | Oscillation frequency (Hz) |

## 3. CMP/EPD Application Guidelines

### 3.1 Data Preparation

#### Snapshot Matrix Structure

```
Snapshots[n, m] where:
- n = number of spatial points (sensors, wafer positions)
- m = number of time samples
```

For EPD sensor data:
```csharp
// EPD signal from multiple sensors over time
double[,] snapshots = new double[numSensors, numTimeSteps];

// Single sensor with spatial decomposition (e.g., wavelength channels)
double[,] snapshots = new double[numChannels, numTimeSteps];
```

#### Sampling Considerations

| Parameter | Recommendation |
|-----------|----------------|
| Sampling rate | ≥ 2× highest frequency of interest (Nyquist) |
| Number of snapshots | ≥ 2× number of expected modes |
| Signal preprocessing | Remove DC offset, normalize if needed |

### 3.2 Wafer Type Conditions

| Wafer Type | Characteristics | λ Range | Notes |
|------------|-----------------|---------|-------|
| Blanket wafer | Uniform removal | 0.001 - 0.01 | Clean signal, low λ |
| Patterned wafer | Variable pattern density | 0.01 - 0.1 | Higher λ for pattern noise |
| STI wafer | Step height variation | 0.01 - 0.05 | Medium regularization |
| Metal CMP | Dishing/erosion effects | 0.01 - 0.1 | Pattern-dependent |
| Oxide CMP | Relatively uniform | 0.001 - 0.01 | Clean dynamics |

**Code Example:**
```csharp
// Blanket wafer - clean signal
using var dmd = Ula.DMD(snapshots, lambda: 0.005);

// Patterned wafer - more regularization
using var dmd = Ula.DMD(snapshots, lambda: 0.05);
```

### 3.3 Slurry Type Conditions

| Slurry Type | Signal Characteristics | λ Range | Frequency Focus |
|-------------|----------------------|---------|-----------------|
| Silica-based | Moderate noise | 0.01 - 0.05 | Low-mid frequencies |
| Ceria-based | Higher reactivity, noise | 0.05 - 0.1 | Broader spectrum |
| Alumina-based | Mechanical-dominant | 0.01 - 0.03 | Mechanical frequencies |
| Colloidal | Stable signal | 0.005 - 0.02 | Process frequencies |
| Fumed | More variability | 0.02 - 0.05 | Filter high-freq noise |

**Slurry-specific analysis:**
```csharp
// Ceria slurry - higher regularization for chemical noise
using var dmd = Ula.DMD(epdSignal, lambda: 0.08);

// Analyze dominant removal mechanism
var freqs = dmd.Frequencies;
var rates = dmd.GrowthRates;

// Identify chemical vs mechanical modes
for (int i = 0; i < Math.Min(5, dmd.NumModes); i++)
{
    double f = Math.Abs(freqs[i]);
    double r = rates[i];

    if (f < 1.0)  // Low frequency - likely chemical mechanism
        Console.WriteLine($"Mode {i}: Chemical (f={f:F3} Hz, decay={-r:F4})");
    else if (f > 10.0)  // High frequency - mechanical/vibration
        Console.WriteLine($"Mode {i}: Mechanical (f={f:F3} Hz, decay={-r:F4})");
}
```

### 3.4 Slurry Aging (Time-dependent Changes)

Slurry properties change over time, affecting DMD analysis:

| Aging Stage | Time | Characteristics | λ Adjustment |
|-------------|------|-----------------|--------------|
| Fresh | 0-24h | Stable, consistent | Use baseline λ |
| Normal | 1-7 days | Optimal performance | Use baseline λ |
| Aging | 1-2 weeks | Increasing variability | Increase λ by 50-100% |
| Degraded | >2 weeks | High noise, inconsistent | Increase λ by 100-200% |

**Adaptive λ based on slurry age:**
```csharp
double GetAdaptiveLambda(double baseLambda, int slurryAgeDays)
{
    if (slurryAgeDays <= 7)
        return baseLambda;  // Fresh/normal
    else if (slurryAgeDays <= 14)
        return baseLambda * 1.5;  // Aging
    else
        return baseLambda * 2.5;  // Degraded
}

// Usage
double lambda = GetAdaptiveLambda(0.01, slurryAgeDays: 10);
using var dmd = Ula.DMD(snapshots, lambda: lambda);
```

**Monitoring slurry degradation with DMD:**
```csharp
// Compare mode stability over time
void MonitorSlurryHealth(double[,] currentSnapshots, DmdResult baselineDmd)
{
    using var currentDmd = Ula.DMD(currentSnapshots, lambda: 0.01);

    // Compare dominant frequencies
    double baselineFreq = Math.Abs(baselineDmd.Frequencies[0]);
    double currentFreq = Math.Abs(currentDmd.Frequencies[0]);
    double freqDrift = Math.Abs(currentFreq - baselineFreq) / baselineFreq;

    // Compare growth rates (stability)
    double baselineRate = baselineDmd.GrowthRates[0];
    double currentRate = currentDmd.GrowthRates[0];
    double rateDrift = Math.Abs(currentRate - baselineRate);

    if (freqDrift > 0.2 || rateDrift > 0.1)
        Console.WriteLine("Warning: Slurry degradation detected");
}
```

### 3.5 Polishing Head Aging

Head condition affects pressure distribution and removal uniformity:

| Head Condition | Pressure Uniformity | Signal Characteristics | λ Range |
|----------------|---------------------|----------------------|---------|
| New | High | Clean, uniform modes | 0.005 - 0.01 |
| Break-in | Stabilizing | Slight variation | 0.01 - 0.02 |
| Optimal | Best | Stable modes | 0.01 - 0.02 |
| Worn | Decreasing | Mode splitting | 0.02 - 0.05 |
| End-of-life | Poor | Multiple unstable modes | 0.05 - 0.1 |

**Head wear detection:**
```csharp
// Detect head wear through mode analysis
void AnalyzeHeadCondition(double[,] snapshots)
{
    using var dmd = Ula.DMD(snapshots, lambda: 0.01);

    // Count significant modes (magnitude > threshold)
    int significantModes = 0;
    double threshold = dmd.EigenvalueMagnitudes[0] * 0.1;

    foreach (var mag in dmd.EigenvalueMagnitudes)
    {
        if (mag > threshold) significantModes++;
    }

    // Check for mode splitting (sign of non-uniform wear)
    var freqs = dmd.Frequencies.Take(5).Select(Math.Abs).ToArray();
    bool modeSplitting = false;
    for (int i = 1; i < freqs.Length; i++)
    {
        if (Math.Abs(freqs[i] - freqs[0]) < 0.5 && freqs[i] > 0.1)
        {
            modeSplitting = true;
            break;
        }
    }

    if (significantModes > 5 || modeSplitting)
        Console.WriteLine("Warning: Possible head wear detected");
}
```

### 3.6 Slurry + DI Water Ratio Changes

Dilution ratio affects chemical activity and signal quality:

| Dilution Ratio | Chemical Activity | SNR | λ Range |
|----------------|-------------------|-----|---------|
| Concentrated (1:0) | High | High | 0.005 - 0.01 |
| Normal (1:1 - 1:3) | Optimal | Good | 0.01 - 0.02 |
| Dilute (1:5 - 1:10) | Reduced | Medium | 0.02 - 0.05 |
| Very dilute (>1:10) | Low | Low | 0.05 - 0.1 |

**Ratio-dependent analysis:**
```csharp
double GetLambdaForDilution(double slurryRatio)
{
    // slurryRatio: 1.0 = pure slurry, 0.1 = 1:10 dilution
    if (slurryRatio >= 0.5) return 0.01;      // Concentrated
    if (slurryRatio >= 0.25) return 0.02;     // Normal
    if (slurryRatio >= 0.1) return 0.04;      // Dilute
    return 0.08;                               // Very dilute
}

// Combined factor adjustment
double GetCombinedLambda(
    double baseLambda,
    string waferType,
    string slurryType,
    int slurryAgeDays,
    double headWearFactor,  // 0-1, where 1 = new
    double dilutionRatio)
{
    double lambda = baseLambda;

    // Wafer type adjustment
    if (waferType == "patterned") lambda *= 1.5;

    // Slurry type adjustment
    if (slurryType == "ceria") lambda *= 1.5;

    // Slurry aging adjustment
    if (slurryAgeDays > 7) lambda *= 1.0 + (slurryAgeDays - 7) * 0.1;

    // Head wear adjustment
    lambda *= 1.0 + (1.0 - headWearFactor) * 0.5;

    // Dilution adjustment
    lambda *= 1.0 / dilutionRatio;

    return Math.Min(lambda, 0.5);  // Cap at reasonable maximum
}
```

### 3.7 Eddy Current Sensor Drift Compensation

Eddy current sensors are widely used in CMP for metal thickness measurement and endpoint detection. However, they exhibit drift over time and environmental changes.

#### 3.7.1 Drift Sources

| Drift Source | Time Scale | Magnitude | Characteristics |
|--------------|------------|-----------|-----------------|
| **Thermal drift** | Minutes to hours | 0.1-1% | Temperature-dependent coil impedance |
| **Electronics aging** | Days to weeks | 0.5-2% | Gradual amplifier drift |
| **Coil degradation** | Weeks to months | 1-5% | Mechanical wear, oxidation |
| **Environmental** | Hours | 0.2-0.5% | Humidity, EMI interference |
| **Target distance** | Real-time | 0.1-0.3% | Vibration, wafer bow |

#### 3.7.2 DMD-based Drift Model

Eddy current signal can be decomposed as:

$$s(t) = s_{\text{process}}(t) + s_{\text{drift}}(t) + s_{\text{noise}}(t)$$

DMD separates these components by frequency:
- **Process signal**: Higher frequency (polishing dynamics)
- **Drift signal**: Very low frequency ($f \approx 0$, $|\lambda| \approx 1$)
- **Noise**: High frequency, low magnitude modes

```csharp
/// <summary>
/// Eddy current drift analyzer using DMD
/// </summary>
class EddyCurrentDriftAnalyzer
{
    private readonly double _driftFrequencyThreshold;  // Hz
    private readonly double _lambda;

    public EddyCurrentDriftAnalyzer(double driftFreqThreshold = 0.01, double lambda = 0.02)
    {
        _driftFrequencyThreshold = driftFreqThreshold;
        _lambda = lambda;
    }

    /// <summary>
    /// Separate drift from process signal using DMD
    /// </summary>
    public (double[] processSignal, double[] driftSignal) SeparateDrift(
        double[,] sensorData, double samplingRate)
    {
        int n = sensorData.GetLength(0);
        int m = sensorData.GetLength(1);

        using var dmd = Ula.DMD(sensorData, lambda: _lambda);

        var freqs = dmd.Frequencies;
        var modes = dmd.Modes;
        var eigReal = dmd.EigenvaluesReal;
        var eigImag = dmd.EigenvaluesImag;

        var processSignal = new double[m];
        var driftSignal = new double[m];

        for (int modeIdx = 0; modeIdx < dmd.NumModes; modeIdx++)
        {
            double freq = Math.Abs(freqs[modeIdx]) * samplingRate;  // Convert to Hz
            double magnitude = dmd.EigenvalueMagnitudes[modeIdx];

            // Reconstruct mode contribution
            var modeContrib = ReconstructMode(modes, eigReal[modeIdx], eigImag[modeIdx],
                                              modeIdx, m);

            if (freq < _driftFrequencyThreshold && magnitude > 0.95)
            {
                // Low frequency, stable mode = drift
                for (int t = 0; t < m; t++)
                    driftSignal[t] += modeContrib[t];
            }
            else if (magnitude > 0.5)
            {
                // Higher frequency, significant mode = process
                for (int t = 0; t < m; t++)
                    processSignal[t] += modeContrib[t];
            }
            // else: noise mode, discard
        }

        return (processSignal, driftSignal);
    }

    private double[] ReconstructMode(double[,] modes, double eigReal, double eigImag,
                                     int modeIdx, int timeSteps)
    {
        var result = new double[timeSteps];
        double modeSum = 0;
        int n = modes.GetLength(0);

        for (int i = 0; i < n; i++)
            modeSum += modes[i, modeIdx];
        modeSum /= n;  // Average spatial contribution

        for (int t = 0; t < timeSteps; t++)
        {
            // λ^t = |λ|^t * e^(i*θ*t)
            double magnitude = Math.Pow(Math.Sqrt(eigReal * eigReal + eigImag * eigImag), t);
            double phase = Math.Atan2(eigImag, eigReal) * t;
            result[t] = modeSum * magnitude * Math.Cos(phase);
        }

        return result;
    }
}
```

#### 3.7.3 Real-time Drift Compensation

```csharp
/// <summary>
/// Online drift compensation for eddy current sensors
/// </summary>
class OnlineDriftCompensator
{
    private readonly int _windowSize;
    private readonly double _lambda;
    private readonly Queue<double[]> _buffer;
    private double _currentDriftEstimate;
    private double _driftRate;  // Drift per time step

    public OnlineDriftCompensator(int windowSize = 100, double lambda = 0.02)
    {
        _windowSize = windowSize;
        _lambda = lambda;
        _buffer = new Queue<double[]>();
        _currentDriftEstimate = 0;
        _driftRate = 0;
    }

    /// <summary>
    /// Process new sample and return drift-compensated value
    /// </summary>
    public double ProcessSample(double[] sensorValues)
    {
        _buffer.Enqueue(sensorValues);

        if (_buffer.Count > _windowSize)
            _buffer.Dequeue();

        if (_buffer.Count >= _windowSize / 2)
        {
            UpdateDriftEstimate();
        }

        // Compensate and return average sensor value
        double avgValue = sensorValues.Average();
        return avgValue - _currentDriftEstimate;
    }

    private void UpdateDriftEstimate()
    {
        int n = _buffer.First().Length;
        int m = _buffer.Count;

        var snapshots = new double[n, m];
        int t = 0;
        foreach (var sample in _buffer)
        {
            for (int i = 0; i < n; i++)
                snapshots[i, t] = sample[i];
            t++;
        }

        using var dmd = Ula.DMD(snapshots, lambda: _lambda);

        // Find drift mode (lowest frequency, magnitude ≈ 1)
        int driftModeIdx = -1;
        double minFreq = double.MaxValue;

        for (int i = 0; i < dmd.NumModes; i++)
        {
            double freq = Math.Abs(dmd.Frequencies[i]);
            double mag = dmd.EigenvalueMagnitudes[i];

            if (freq < minFreq && mag > 0.95 && mag < 1.05)
            {
                minFreq = freq;
                driftModeIdx = i;
            }
        }

        if (driftModeIdx >= 0)
        {
            // Update drift estimate
            _driftRate = dmd.GrowthRates[driftModeIdx];

            // Estimate current drift level from mode
            double modeAvg = 0;
            for (int i = 0; i < n; i++)
                modeAvg += dmd.Modes[i, driftModeIdx];
            modeAvg /= n;

            _currentDriftEstimate = modeAvg *
                Math.Pow(dmd.EigenvalueMagnitudes[driftModeIdx], m);
        }
    }

    /// <summary>
    /// Get current drift rate (for monitoring/alerting)
    /// </summary>
    public double DriftRate => _driftRate;

    /// <summary>
    /// Get estimated drift magnitude
    /// </summary>
    public double DriftEstimate => _currentDriftEstimate;
}
```

#### 3.7.4 Temperature-Correlated Drift Analysis

Temperature is a major drift source. Use multi-channel DMD to correlate:

```csharp
/// <summary>
/// Analyze temperature-correlated drift
/// </summary>
class ThermalDriftAnalyzer
{
    public (double coefficient, double correlation) AnalyzeThermalDrift(
        double[] eddyCurrentSignal,
        double[] temperatureSignal,
        double lambda = 0.01)
    {
        int m = eddyCurrentSignal.Length;

        // Create combined snapshot matrix
        // Row 0: eddy current, Row 1: temperature
        var combined = new double[2, m];
        for (int t = 0; t < m; t++)
        {
            combined[0, t] = eddyCurrentSignal[t];
            combined[1, t] = temperatureSignal[t];
        }

        using var dmd = Ula.DMD(combined, lambda: lambda);

        // Find thermal drift mode (low frequency in both channels)
        double thermalCoeff = 0;
        double correlation = 0;

        for (int i = 0; i < dmd.NumModes; i++)
        {
            double freq = Math.Abs(dmd.Frequencies[i]);

            if (freq < 0.01)  // Very low frequency = drift
            {
                double eddyMode = dmd.Modes[0, i];
                double tempMode = dmd.Modes[1, i];

                if (Math.Abs(tempMode) > 1e-6)
                {
                    // Thermal coefficient: eddy change per temperature change
                    thermalCoeff = eddyMode / tempMode;

                    // Correlation strength
                    correlation = Math.Abs(eddyMode * tempMode) /
                        (Math.Sqrt(eddyMode * eddyMode) * Math.Sqrt(tempMode * tempMode));
                }
                break;
            }
        }

        return (thermalCoeff, correlation);
    }

    /// <summary>
    /// Apply thermal compensation to eddy current signal
    /// </summary>
    public double[] CompensateThermalDrift(
        double[] eddyCurrentSignal,
        double[] temperatureSignal,
        double thermalCoeff,
        double referenceTemp = 25.0)
    {
        var compensated = new double[eddyCurrentSignal.Length];

        for (int i = 0; i < eddyCurrentSignal.Length; i++)
        {
            double tempDelta = temperatureSignal[i] - referenceTemp;
            compensated[i] = eddyCurrentSignal[i] - thermalCoeff * tempDelta;
        }

        return compensated;
    }
}
```

#### 3.7.5 λ Selection for Eddy Current Applications

| Scenario | λ Range | Rationale |
|----------|---------|-----------|
| **Stable environment** | 0.005 - 0.01 | Low noise, capture subtle drift |
| **Temperature variations** | 0.01 - 0.03 | Filter thermal fluctuations |
| **High EMI environment** | 0.03 - 0.05 | Suppress interference modes |
| **Real-time compensation** | 0.02 - 0.04 | Balance speed vs accuracy |
| **Long-term drift analysis** | 0.001 - 0.01 | Capture slow trends |

#### 3.7.6 Drift Monitoring Dashboard

```csharp
/// <summary>
/// Monitor eddy current sensor health and drift status
/// </summary>
class EddyCurrentMonitor
{
    private readonly OnlineDriftCompensator _compensator;
    private readonly List<(DateTime time, double drift, double rate)> _history;

    // Alert thresholds
    public double DriftAlertThreshold { get; set; } = 0.5;  // % of full scale
    public double DriftRateAlertThreshold { get; set; } = 0.01;  // % per minute

    public EddyCurrentMonitor()
    {
        _compensator = new OnlineDriftCompensator();
        _history = new List<(DateTime, double, double)>();
    }

    public (double compensatedValue, DriftStatus status) ProcessReading(double[] sensorValues)
    {
        double compensated = _compensator.ProcessSample(sensorValues);

        // Log drift history
        _history.Add((DateTime.Now, _compensator.DriftEstimate, _compensator.DriftRate));

        // Keep last 24 hours
        var cutoff = DateTime.Now.AddHours(-24);
        _history.RemoveAll(h => h.time < cutoff);

        // Determine status
        var status = EvaluateDriftStatus();

        return (compensated, status);
    }

    private DriftStatus EvaluateDriftStatus()
    {
        double currentDrift = Math.Abs(_compensator.DriftEstimate);
        double currentRate = Math.Abs(_compensator.DriftRate);

        if (currentDrift > DriftAlertThreshold * 2 || currentRate > DriftRateAlertThreshold * 2)
            return DriftStatus.Critical;

        if (currentDrift > DriftAlertThreshold || currentRate > DriftRateAlertThreshold)
            return DriftStatus.Warning;

        // Check trend
        if (_history.Count > 10)
        {
            var recent = _history.TakeLast(10).Select(h => h.drift).ToArray();
            bool increasing = true;
            for (int i = 1; i < recent.Length; i++)
            {
                if (recent[i] <= recent[i - 1])
                {
                    increasing = false;
                    break;
                }
            }

            if (increasing)
                return DriftStatus.Trending;
        }

        return DriftStatus.Normal;
    }

    public void PrintStatus()
    {
        Console.WriteLine("=== Eddy Current Sensor Status ===");
        Console.WriteLine($"Current Drift: {_compensator.DriftEstimate:F4} ({_compensator.DriftEstimate * 100:F2}%)");
        Console.WriteLine($"Drift Rate: {_compensator.DriftRate:F6}/step");
        Console.WriteLine($"Status: {EvaluateDriftStatus()}");

        if (_history.Count > 0)
        {
            var minDrift = _history.Min(h => h.drift);
            var maxDrift = _history.Max(h => h.drift);
            Console.WriteLine($"24h Drift Range: [{minDrift:F4}, {maxDrift:F4}]");
        }
    }
}

public enum DriftStatus
{
    Normal,     // Within acceptable limits
    Trending,   // Drift is increasing but within limits
    Warning,    // Approaching threshold
    Critical    // Exceeds threshold, calibration needed
}
```

#### 3.7.7 Calibration Scheduling

Use DMD drift analysis to predict when calibration is needed:

```csharp
/// <summary>
/// Predict calibration needs based on drift trend
/// </summary>
DateTime? PredictCalibrationTime(
    List<(DateTime time, double drift)> history,
    double calibrationThreshold)
{
    if (history.Count < 20)
        return null;

    // Convert to snapshot matrix for DMD
    var drifts = history.Select(h => h.drift).ToArray();
    var snapshots = new double[1, drifts.Length];
    for (int i = 0; i < drifts.Length; i++)
        snapshots[0, i] = drifts[i];

    using var dmd = Ula.DMD(snapshots, lambda: 0.001);

    // Get dominant drift mode
    if (dmd.NumModes == 0) return null;

    double growthRate = dmd.GrowthRates[0];
    double currentDrift = Math.Abs(drifts.Last());

    if (growthRate <= 0)
        return null;  // Drift is stable or decreasing

    // Estimate time to threshold
    // drift(t) = drift(0) * e^(rate * t)
    // threshold = drift(0) * e^(rate * t)
    // t = ln(threshold / drift(0)) / rate

    double timeSteps = Math.Log(calibrationThreshold / currentDrift) / growthRate;

    if (timeSteps < 0 || double.IsInfinity(timeSteps))
        return null;

    // Convert to actual time (assuming history sampling interval)
    var avgInterval = (history.Last().time - history.First().time).TotalMinutes
                      / (history.Count - 1);

    return DateTime.Now.AddMinutes(timeSteps * avgInterval);
}
```

## 4. Advanced Techniques

### 4.1 Windowed DMD for Non-stationary Processes

For processes with time-varying dynamics:

```csharp
// Sliding window DMD
List<DmdResult> WindowedDMD(double[,] fullData, int windowSize, int stepSize)
{
    var results = new List<DmdResult>();
    int n = fullData.GetLength(0);
    int m = fullData.GetLength(1);

    for (int start = 0; start + windowSize <= m; start += stepSize)
    {
        var window = new double[n, windowSize];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < windowSize; j++)
                window[i, j] = fullData[i, start + j];

        results.Add(Ula.DMD(window, lambda: 0.01));
    }

    return results;
}

// Track frequency evolution
void AnalyzeFrequencyEvolution(List<DmdResult> windowedResults)
{
    Console.WriteLine("Time Window | Dominant Frequency | Growth Rate");
    Console.WriteLine("-".PadRight(50, '-'));

    for (int i = 0; i < windowedResults.Count; i++)
    {
        var dmd = windowedResults[i];
        double freq = Math.Abs(dmd.Frequencies[0]);
        double rate = dmd.GrowthRates[0];

        Console.WriteLine($"Window {i:D3}   | {freq,17:F4} Hz | {rate,10:F6}");
    }
}
```

### 4.2 Multi-scale DMD

Analyze different frequency bands separately:

```csharp
void MultiScaleDMD(double[,] snapshots, double dt)
{
    // Full spectrum analysis
    using var fullDmd = Ula.DMD(snapshots, lambda: 0.01);
    Console.WriteLine("Full Spectrum Modes:");
    fullDmd.PrintSummary(5);

    // Low-pass filtered (slow dynamics)
    var lowPass = LowPassFilter(snapshots, cutoffHz: 1.0, dt);
    using var slowDmd = Ula.DMD(lowPass, lambda: 0.005);
    Console.WriteLine("\nSlow Dynamics (< 1 Hz):");
    slowDmd.PrintSummary(3);

    // High-pass filtered (fast dynamics)
    var highPass = HighPassFilter(snapshots, cutoffHz: 5.0, dt);
    using var fastDmd = Ula.DMD(highPass, lambda: 0.02);
    Console.WriteLine("\nFast Dynamics (> 5 Hz):");
    fastDmd.PrintSummary(3);
}
```

### 4.3 DMD for Endpoint Detection

Use DMD to identify polishing endpoint:

```csharp
// Real-time endpoint detection using DMD
class DmdEndpointDetector
{
    private readonly double _lambda;
    private readonly int _windowSize;
    private readonly double _frequencyThreshold;
    private readonly double _magnitudeDropThreshold;

    private double _baselineMagnitude = 0;
    private double _baselineFrequency = 0;

    public DmdEndpointDetector(
        double lambda = 0.01,
        int windowSize = 50,
        double frequencyThreshold = 0.3,
        double magnitudeDropThreshold = 0.5)
    {
        _lambda = lambda;
        _windowSize = windowSize;
        _frequencyThreshold = frequencyThreshold;
        _magnitudeDropThreshold = magnitudeDropThreshold;
    }

    public void SetBaseline(double[,] baselineData)
    {
        using var dmd = Ula.DMD(baselineData, lambda: _lambda);
        _baselineMagnitude = dmd.EigenvalueMagnitudes[0];
        _baselineFrequency = Math.Abs(dmd.Frequencies[0]);
    }

    public bool CheckEndpoint(double[,] currentWindow)
    {
        using var dmd = Ula.DMD(currentWindow, lambda: _lambda);

        double currentMag = dmd.EigenvalueMagnitudes[0];
        double currentFreq = Math.Abs(dmd.Frequencies[0]);

        // Check for magnitude drop (layer cleared)
        double magRatio = currentMag / _baselineMagnitude;

        // Check for frequency shift (interface reached)
        double freqShift = Math.Abs(currentFreq - _baselineFrequency) / _baselineFrequency;

        return magRatio < _magnitudeDropThreshold || freqShift > _frequencyThreshold;
    }
}

// Usage example
var detector = new DmdEndpointDetector(lambda: 0.01);
detector.SetBaseline(initialSnapshots);

while (polishing)
{
    var currentWindow = GetCurrentSnapshots();
    if (detector.CheckEndpoint(currentWindow))
    {
        Console.WriteLine("Endpoint detected!");
        StopPolishing();
        break;
    }
}
```

## 5. Troubleshooting

### 5.1 Common Issues and Solutions

| Issue | Symptom | Solution |
|-------|---------|----------|
| Noisy modes | Eigenvalues scattered | Increase λ |
| Missing dynamics | Important frequencies not captured | Decrease λ, check sampling rate |
| Mode mixing | Similar frequencies merged | Use higher rank in DMD_SVD |
| Numerical instability | NaN or very large values | Check data scaling, increase λ |
| Overfitting | Modes match noise | Increase λ, reduce rank |

### 5.2 Diagnostic Code

```csharp
void DiagnoseDMD(double[,] snapshots)
{
    // Check data conditioning
    double maxVal = double.MinValue, minVal = double.MaxValue;
    double sum = 0;
    int n = snapshots.GetLength(0);
    int m = snapshots.GetLength(1);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < m; j++)
        {
            double v = snapshots[i, j];
            maxVal = Math.Max(maxVal, v);
            minVal = Math.Min(minVal, v);
            sum += v;
        }
    }

    double mean = sum / (n * m);
    double range = maxVal - minVal;

    Console.WriteLine($"Data Statistics:");
    Console.WriteLine($"  Range: [{minVal:E3}, {maxVal:E3}]");
    Console.WriteLine($"  Mean: {mean:E3}");
    Console.WriteLine($"  Dynamic Range: {range:E3}");

    // Recommend λ based on data
    double recommendedLambda = range > 1e6 ? 0.1 :
                               range > 1e3 ? 0.05 :
                               range > 1 ? 0.01 : 0.001;
    Console.WriteLine($"  Recommended λ: {recommendedLambda}");

    // Test different λ values
    Console.WriteLine("\nλ Sensitivity Analysis:");
    Console.WriteLine($"{"λ",-10} {"Mode 1 Mag",-12} {"Mode 1 Freq",-12} {"Stable?"}");
    Console.WriteLine("-".PadRight(50, '-'));

    foreach (double lambda in new[] { 0.001, 0.01, 0.05, 0.1, 0.5 })
    {
        try
        {
            using var dmd = Ula.DMD(snapshots, lambda: lambda);
            double mag = dmd.EigenvalueMagnitudes[0];
            double freq = Math.Abs(dmd.Frequencies[0]);
            bool stable = mag <= 1.0 && !double.IsNaN(mag) && !double.IsInfinity(freq);

            Console.WriteLine($"{lambda,-10:F3} {mag,-12:F6} {freq,-12:F4} {(stable ? "Yes" : "No")}");
        }
        catch
        {
            Console.WriteLine($"{lambda,-10:F3} {"FAILED",-12} {"FAILED",-12} No");
        }
    }
}
```

## 6. Best Practices Summary

1. **Start with baseline λ = 0.01** and adjust based on signal quality
2. **Use DMD_SVD for high-dimensional data** (n >> m)
3. **Monitor mode stability** - eigenvalue magnitudes should be ≤ 1 for stable processes
4. **Validate with known signals** before applying to production data
5. **Consider windowed DMD** for non-stationary processes
6. **Log DMD results** for process monitoring and trend analysis
7. **Combine with domain knowledge** - DMD modes should match expected physics

## 7. Quick Reference

### API Summary

```csharp
// Standard DMD
using var dmd = Ula.DMD(snapshots, lambda: 0.01);

// SVD-based DMD (better for large n)
using var dmd = Ula.DMD_SVD(snapshots, rank: 10, lambda: 0.01);

// Access results
double[] magnitudes = dmd.EigenvalueMagnitudes;  // Mode strengths
double[] frequencies = dmd.Frequencies;           // Oscillation frequencies
double[] growthRates = dmd.GrowthRates;          // Decay/growth rates
double[,] modes = dmd.Modes;                      // Spatial modes
double[,] A = dmd.AMatrix;                        // Linear operator

// Print summary
dmd.PrintSummary(maxModes: 5);
```

### λ Quick Reference

| Scenario | λ Range |
|----------|---------|
| Clean signal | 0.001 - 0.01 |
| Moderate noise | 0.01 - 0.05 |
| High noise | 0.05 - 0.1 |
| Very noisy | 0.1 - 0.5 |

---

*This guide is part of the ULA (Ultra Linear Algebra) library documentation.*
*For API details, see [CSHARP_GUIDE.md](CSHARP_GUIDE.md)*

---

**[한글 버전 문서 (Korean Version)](DMD_GUIDE_KO.md)**
