# DMD (동적 모드 분해) 응용 가이드

## 1. 소개

동적 모드 분해(Dynamic Mode Decomposition, DMD)는 시계열 데이터에서 시공간 패턴을 추출하는 데이터 기반 분석 방법입니다. 본 가이드는 CMP(Chemical Mechanical Planarization) 및 EPD(Endpoint Detection) 센서 데이터 분석에 DMD를 적용하기 위한 실무 지침을 제공합니다.

## 2. 수학적 기초

### 2.1 기본 DMD 알고리즘

스냅샷 시퀀스 $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_m]$이 주어졌을 때, DMD는 다음을 만족하는 최적 선형 연산자 $\mathbf{A}$를 찾습니다:

$$\mathbf{x}_{k+1} \approx \mathbf{A} \cdot \mathbf{x}_k$$

**알고리즘 순서:**
1. 데이터 분할: $\mathbf{X}_1 = [\mathbf{x}_1, \ldots, \mathbf{x}_{m-1}]$, $\mathbf{X}_2 = [\mathbf{x}_2, \ldots, \mathbf{x}_m]$
2. $\mathbf{A} = \mathbf{X}_2 \cdot \mathbf{X}_1^+$ 계산 (유사역행렬)
3. $\mathbf{A}$의 고유값 분해로 모드와 주파수 추출

### 2.2 티호노프 정규화와의 연결

유사역행렬 $\mathbf{X}_1^+$는 노이즈가 있는 데이터에서 불안정할 수 있습니다. 티호노프 정규화로 이를 안정화합니다:

$$\mathbf{X}_{1,\lambda}^+ = (\mathbf{X}_1^\top \mathbf{X}_1 + \lambda \mathbf{I})^{-1} \mathbf{X}_1^\top$$

SVD 기반 DMD에서는 특이값에 대한 필터로 적용됩니다:

$$\sigma^+ = \frac{\sigma}{\sigma^2 + \lambda}$$

**티호노프의 장점:**
- 작은 특이값으로 인한 노이즈 증폭 억제
- 부드럽고 물리적으로 의미 있는 모드 생성
- 측정 노이즈에 대한 과적합 방지

### 2.3 고유값 해석

각 고유값 $\lambda_i = |\lambda_i| \cdot e^{i\theta_i}$에 대해:

| 속성 | 수식 | 물리적 의미 |
|------|------|-------------|
| 크기 | $\|\lambda_i\|$ | 안정성 ($< 1$: 감쇠, $> 1$: 성장) |
| 성장률 | $\frac{\ln|\lambda_i|}{\Delta t}$ | 지수적 감쇠/성장 속도 |
| 주파수 | $\frac{\theta_i}{2\pi \cdot \Delta t}$ | 진동 주파수 (Hz) |

## 3. CMP/EPD 응용 가이드

### 3.1 데이터 준비

#### 스냅샷 행렬 구조

```
Snapshots[n, m] 여기서:
- n = 공간 포인트 수 (센서, 웨이퍼 위치)
- m = 시간 샘플 수
```

EPD 센서 데이터의 경우:
```csharp
// 다중 센서의 시간에 따른 EPD 신호
double[,] snapshots = new double[numSensors, numTimeSteps];

// 단일 센서의 공간 분해 (예: 파장 채널)
double[,] snapshots = new double[numChannels, numTimeSteps];
```

#### 샘플링 고려사항

| 파라미터 | 권장 사항 |
|----------|-----------|
| 샘플링 레이트 | 관심 주파수의 2배 이상 (나이퀴스트) |
| 스냅샷 수 | 예상 모드 수의 2배 이상 |
| 신호 전처리 | DC 오프셋 제거, 필요시 정규화 |

### 3.2 웨이퍼 유형별 조건

| 웨이퍼 유형 | 특성 | λ 범위 | 비고 |
|-------------|------|--------|------|
| 블랭킷 웨이퍼 | 균일 제거 | 0.001 - 0.01 | 깨끗한 신호, 낮은 λ |
| 패턴 웨이퍼 | 패턴 밀도 변화 | 0.01 - 0.1 | 패턴 노이즈용 높은 λ |
| STI 웨이퍼 | 단차 높이 변화 | 0.01 - 0.05 | 중간 정규화 |
| 메탈 CMP | 디싱/에로전 효과 | 0.01 - 0.1 | 패턴 의존적 |
| 옥사이드 CMP | 비교적 균일 | 0.001 - 0.01 | 깨끗한 동적 특성 |

**코드 예제:**
```csharp
// 블랭킷 웨이퍼 - 깨끗한 신호
using var dmd = Ula.DMD(snapshots, lambda: 0.005);

// 패턴 웨이퍼 - 더 많은 정규화
using var dmd = Ula.DMD(snapshots, lambda: 0.05);
```

### 3.3 슬러리 유형별 조건

| 슬러리 유형 | 신호 특성 | λ 범위 | 주파수 포커스 |
|-------------|-----------|--------|---------------|
| 실리카 기반 | 중간 노이즈 | 0.01 - 0.05 | 저-중 주파수 |
| 세리아 기반 | 높은 반응성, 노이즈 | 0.05 - 0.1 | 넓은 스펙트럼 |
| 알루미나 기반 | 기계적 제거 우세 | 0.01 - 0.03 | 기계적 주파수 |
| 콜로이달 | 안정적 신호 | 0.005 - 0.02 | 공정 주파수 |
| 퓸드 | 더 많은 변동성 | 0.02 - 0.05 | 고주파 노이즈 필터링 |

**슬러리별 분석:**
```csharp
// 세리아 슬러리 - 화학적 노이즈용 높은 정규화
using var dmd = Ula.DMD(epdSignal, lambda: 0.08);

// 주요 제거 메커니즘 분석
var freqs = dmd.Frequencies;
var rates = dmd.GrowthRates;

// 화학적 vs 기계적 모드 식별
for (int i = 0; i < Math.Min(5, dmd.NumModes); i++)
{
    double f = Math.Abs(freqs[i]);
    double r = rates[i];

    if (f < 1.0)  // 저주파 - 화학적 메커니즘으로 추정
        Console.WriteLine($"모드 {i}: 화학적 (f={f:F3} Hz, 감쇠={-r:F4})");
    else if (f > 10.0)  // 고주파 - 기계적/진동
        Console.WriteLine($"모드 {i}: 기계적 (f={f:F3} Hz, 감쇠={-r:F4})");
}
```

### 3.4 슬러리 경시성 (시간에 따른 변화)

슬러리 특성은 시간이 지남에 따라 변화하며, DMD 분석에 영향을 줍니다:

| 경시 단계 | 시간 | 특성 | λ 조정 |
|-----------|------|------|--------|
| 신선 | 0-24시간 | 안정적, 일관성 | 기준 λ 사용 |
| 정상 | 1-7일 | 최적 성능 | 기준 λ 사용 |
| 경시 | 1-2주 | 변동성 증가 | λ 50-100% 증가 |
| 열화 | 2주 이상 | 높은 노이즈, 불일치 | λ 100-200% 증가 |

**슬러리 경시에 따른 적응형 λ:**
```csharp
double GetAdaptiveLambda(double baseLambda, int slurryAgeDays)
{
    if (slurryAgeDays <= 7)
        return baseLambda;  // 신선/정상
    else if (slurryAgeDays <= 14)
        return baseLambda * 1.5;  // 경시
    else
        return baseLambda * 2.5;  // 열화
}

// 사용 예
double lambda = GetAdaptiveLambda(0.01, slurryAgeDays: 10);
using var dmd = Ula.DMD(snapshots, lambda: lambda);
```

**DMD를 이용한 슬러리 열화 모니터링:**
```csharp
// 시간에 따른 모드 안정성 비교
void MonitorSlurryHealth(double[,] currentSnapshots, DmdResult baselineDmd)
{
    using var currentDmd = Ula.DMD(currentSnapshots, lambda: 0.01);

    // 주요 주파수 비교
    double baselineFreq = Math.Abs(baselineDmd.Frequencies[0]);
    double currentFreq = Math.Abs(currentDmd.Frequencies[0]);
    double freqDrift = Math.Abs(currentFreq - baselineFreq) / baselineFreq;

    // 성장률(안정성) 비교
    double baselineRate = baselineDmd.GrowthRates[0];
    double currentRate = currentDmd.GrowthRates[0];
    double rateDrift = Math.Abs(currentRate - baselineRate);

    if (freqDrift > 0.2 || rateDrift > 0.1)
        Console.WriteLine("경고: 슬러리 열화 감지됨");
}
```

### 3.5 연마 헤드 경시성

헤드 상태는 압력 분포와 제거 균일성에 영향을 줍니다:

| 헤드 상태 | 압력 균일성 | 신호 특성 | λ 범위 |
|-----------|-------------|-----------|--------|
| 신품 | 높음 | 깨끗하고 균일한 모드 | 0.005 - 0.01 |
| 길들이기 | 안정화 중 | 약간의 변동 | 0.01 - 0.02 |
| 최적 | 최상 | 안정적 모드 | 0.01 - 0.02 |
| 마모 | 감소 | 모드 분리 | 0.02 - 0.05 |
| 수명 종료 | 불량 | 다중 불안정 모드 | 0.05 - 0.1 |

**헤드 마모 감지:**
```csharp
// 모드 분석을 통한 헤드 마모 감지
void AnalyzeHeadCondition(double[,] snapshots)
{
    using var dmd = Ula.DMD(snapshots, lambda: 0.01);

    // 유의한 모드 수 카운트 (크기 > 임계값)
    int significantModes = 0;
    double threshold = dmd.EigenvalueMagnitudes[0] * 0.1;

    foreach (var mag in dmd.EigenvalueMagnitudes)
    {
        if (mag > threshold) significantModes++;
    }

    // 모드 분리 확인 (비균일 마모의 징후)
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
        Console.WriteLine("경고: 헤드 마모 가능성 감지됨");
}
```

### 3.6 슬러리 + DI 워터 비율 변화

희석 비율은 화학적 활성도와 신호 품질에 영향을 줍니다:

| 희석 비율 | 화학적 활성도 | SNR | λ 범위 |
|-----------|---------------|-----|--------|
| 농축 (1:0) | 높음 | 높음 | 0.005 - 0.01 |
| 정상 (1:1 - 1:3) | 최적 | 양호 | 0.01 - 0.02 |
| 희석 (1:5 - 1:10) | 감소 | 중간 | 0.02 - 0.05 |
| 매우 희석 (>1:10) | 낮음 | 낮음 | 0.05 - 0.1 |

**희석 비율 의존 분석:**
```csharp
double GetLambdaForDilution(double slurryRatio)
{
    // slurryRatio: 1.0 = 순수 슬러리, 0.1 = 1:10 희석
    if (slurryRatio >= 0.5) return 0.01;      // 농축
    if (slurryRatio >= 0.25) return 0.02;     // 정상
    if (slurryRatio >= 0.1) return 0.04;      // 희석
    return 0.08;                               // 매우 희석
}

// 복합 요인 조정
double GetCombinedLambda(
    double baseLambda,
    string waferType,
    string slurryType,
    int slurryAgeDays,
    double headWearFactor,  // 0-1, 1 = 신품
    double dilutionRatio)
{
    double lambda = baseLambda;

    // 웨이퍼 유형 조정
    if (waferType == "patterned") lambda *= 1.5;

    // 슬러리 유형 조정
    if (slurryType == "ceria") lambda *= 1.5;

    // 슬러리 경시성 조정
    if (slurryAgeDays > 7) lambda *= 1.0 + (slurryAgeDays - 7) * 0.1;

    // 헤드 마모 조정
    lambda *= 1.0 + (1.0 - headWearFactor) * 0.5;

    // 희석 조정
    lambda *= 1.0 / dilutionRatio;

    return Math.Min(lambda, 0.5);  // 합리적인 최대값으로 제한
}
```

### 3.7 에디 커런트 센서 드리프트 보정

에디 커런트 센서는 CMP에서 금속 두께 측정 및 종점 검출에 널리 사용됩니다. 그러나 시간과 환경 변화에 따라 드리프트가 발생합니다.

#### 3.7.1 드리프트 원인

| 드리프트 원인 | 시간 스케일 | 크기 | 특성 |
|---------------|-------------|------|------|
| **열 드리프트** | 분~시간 | 0.1-1% | 온도 의존적 코일 임피던스 |
| **전자부품 노화** | 일~주 | 0.5-2% | 점진적 증폭기 드리프트 |
| **코일 열화** | 주~월 | 1-5% | 기계적 마모, 산화 |
| **환경적** | 시간 | 0.2-0.5% | 습도, EMI 간섭 |
| **타겟 거리** | 실시간 | 0.1-0.3% | 진동, 웨이퍼 휨 |

#### 3.7.2 DMD 기반 드리프트 모델

에디 커런트 신호는 다음과 같이 분해할 수 있습니다:

$$s(t) = s_{\text{공정}}(t) + s_{\text{드리프트}}(t) + s_{\text{노이즈}}(t)$$

DMD는 주파수로 이러한 성분을 분리합니다:
- **공정 신호**: 높은 주파수 (연마 동적 특성)
- **드리프트 신호**: 매우 낮은 주파수 ($f \approx 0$, $|\lambda| \approx 1$)
- **노이즈**: 고주파, 낮은 크기의 모드

```csharp
/// <summary>
/// DMD를 이용한 에디 커런트 드리프트 분석기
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
    /// DMD를 사용하여 드리프트를 공정 신호에서 분리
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
            double freq = Math.Abs(freqs[modeIdx]) * samplingRate;  // Hz로 변환
            double magnitude = dmd.EigenvalueMagnitudes[modeIdx];

            // 모드 기여 재구성
            var modeContrib = ReconstructMode(modes, eigReal[modeIdx], eigImag[modeIdx],
                                              modeIdx, m);

            if (freq < _driftFrequencyThreshold && magnitude > 0.95)
            {
                // 저주파, 안정 모드 = 드리프트
                for (int t = 0; t < m; t++)
                    driftSignal[t] += modeContrib[t];
            }
            else if (magnitude > 0.5)
            {
                // 고주파, 유의한 모드 = 공정
                for (int t = 0; t < m; t++)
                    processSignal[t] += modeContrib[t];
            }
            // else: 노이즈 모드, 버림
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
        modeSum /= n;  // 평균 공간 기여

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

#### 3.7.3 실시간 드리프트 보정

```csharp
/// <summary>
/// 에디 커런트 센서의 온라인 드리프트 보정기
/// </summary>
class OnlineDriftCompensator
{
    private readonly int _windowSize;
    private readonly double _lambda;
    private readonly Queue<double[]> _buffer;
    private double _currentDriftEstimate;
    private double _driftRate;  // 타임 스텝당 드리프트

    public OnlineDriftCompensator(int windowSize = 100, double lambda = 0.02)
    {
        _windowSize = windowSize;
        _lambda = lambda;
        _buffer = new Queue<double[]>();
        _currentDriftEstimate = 0;
        _driftRate = 0;
    }

    /// <summary>
    /// 새 샘플 처리 후 드리프트 보정된 값 반환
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

        // 보정 후 평균 센서 값 반환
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

        // 드리프트 모드 찾기 (최저 주파수, 크기 ≈ 1)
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
            // 드리프트 추정 업데이트
            _driftRate = dmd.GrowthRates[driftModeIdx];

            // 모드에서 현재 드리프트 레벨 추정
            double modeAvg = 0;
            for (int i = 0; i < n; i++)
                modeAvg += dmd.Modes[i, driftModeIdx];
            modeAvg /= n;

            _currentDriftEstimate = modeAvg *
                Math.Pow(dmd.EigenvalueMagnitudes[driftModeIdx], m);
        }
    }

    /// <summary>
    /// 현재 드리프트 속도 (모니터링/알림용)
    /// </summary>
    public double DriftRate => _driftRate;

    /// <summary>
    /// 추정된 드리프트 크기
    /// </summary>
    public double DriftEstimate => _currentDriftEstimate;
}
```

#### 3.7.4 온도 상관 드리프트 분석

온도는 주요 드리프트 원인입니다. 다채널 DMD를 사용하여 상관관계를 분석합니다:

```csharp
/// <summary>
/// 온도 상관 드리프트 분석
/// </summary>
class ThermalDriftAnalyzer
{
    public (double coefficient, double correlation) AnalyzeThermalDrift(
        double[] eddyCurrentSignal,
        double[] temperatureSignal,
        double lambda = 0.01)
    {
        int m = eddyCurrentSignal.Length;

        // 결합 스냅샷 행렬 생성
        // Row 0: 에디 커런트, Row 1: 온도
        var combined = new double[2, m];
        for (int t = 0; t < m; t++)
        {
            combined[0, t] = eddyCurrentSignal[t];
            combined[1, t] = temperatureSignal[t];
        }

        using var dmd = Ula.DMD(combined, lambda: lambda);

        // 열 드리프트 모드 찾기 (두 채널 모두에서 저주파)
        double thermalCoeff = 0;
        double correlation = 0;

        for (int i = 0; i < dmd.NumModes; i++)
        {
            double freq = Math.Abs(dmd.Frequencies[i]);

            if (freq < 0.01)  // 매우 저주파 = 드리프트
            {
                double eddyMode = dmd.Modes[0, i];
                double tempMode = dmd.Modes[1, i];

                if (Math.Abs(tempMode) > 1e-6)
                {
                    // 열 계수: 온도 변화당 에디 변화
                    thermalCoeff = eddyMode / tempMode;

                    // 상관 강도
                    correlation = Math.Abs(eddyMode * tempMode) /
                        (Math.Sqrt(eddyMode * eddyMode) * Math.Sqrt(tempMode * tempMode));
                }
                break;
            }
        }

        return (thermalCoeff, correlation);
    }

    /// <summary>
    /// 에디 커런트 신호에 열 보정 적용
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

#### 3.7.5 에디 커런트 응용을 위한 λ 선택

| 시나리오 | λ 범위 | 근거 |
|----------|--------|------|
| **안정적 환경** | 0.005 - 0.01 | 낮은 노이즈, 미세한 드리프트 포착 |
| **온도 변화** | 0.01 - 0.03 | 열 변동 필터링 |
| **높은 EMI 환경** | 0.03 - 0.05 | 간섭 모드 억제 |
| **실시간 보정** | 0.02 - 0.04 | 속도 vs 정확도 균형 |
| **장기 드리프트 분석** | 0.001 - 0.01 | 느린 추세 포착 |

#### 3.7.6 드리프트 모니터링 대시보드

```csharp
/// <summary>
/// 에디 커런트 센서 상태 및 드리프트 상태 모니터링
/// </summary>
class EddyCurrentMonitor
{
    private readonly OnlineDriftCompensator _compensator;
    private readonly List<(DateTime time, double drift, double rate)> _history;

    // 알림 임계값
    public double DriftAlertThreshold { get; set; } = 0.5;  // 풀스케일의 %
    public double DriftRateAlertThreshold { get; set; } = 0.01;  // 분당 %

    public EddyCurrentMonitor()
    {
        _compensator = new OnlineDriftCompensator();
        _history = new List<(DateTime, double, double)>();
    }

    public (double compensatedValue, DriftStatus status) ProcessReading(double[] sensorValues)
    {
        double compensated = _compensator.ProcessSample(sensorValues);

        // 드리프트 이력 기록
        _history.Add((DateTime.Now, _compensator.DriftEstimate, _compensator.DriftRate));

        // 최근 24시간 유지
        var cutoff = DateTime.Now.AddHours(-24);
        _history.RemoveAll(h => h.time < cutoff);

        // 상태 판정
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

        // 추세 확인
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
        Console.WriteLine("=== 에디 커런트 센서 상태 ===");
        Console.WriteLine($"현재 드리프트: {_compensator.DriftEstimate:F4} ({_compensator.DriftEstimate * 100:F2}%)");
        Console.WriteLine($"드리프트 속도: {_compensator.DriftRate:F6}/스텝");
        Console.WriteLine($"상태: {EvaluateDriftStatus()}");

        if (_history.Count > 0)
        {
            var minDrift = _history.Min(h => h.drift);
            var maxDrift = _history.Max(h => h.drift);
            Console.WriteLine($"24시간 드리프트 범위: [{minDrift:F4}, {maxDrift:F4}]");
        }
    }
}

public enum DriftStatus
{
    Normal,     // 허용 범위 내
    Trending,   // 드리프트 증가 중이나 범위 내
    Warning,    // 임계값에 근접
    Critical    // 임계값 초과, 교정 필요
}
```

#### 3.7.7 교정 일정 예측

DMD 드리프트 분석을 사용하여 교정이 필요한 시점을 예측합니다:

```csharp
/// <summary>
/// 드리프트 추세 기반 교정 필요 시점 예측
/// </summary>
DateTime? PredictCalibrationTime(
    List<(DateTime time, double drift)> history,
    double calibrationThreshold)
{
    if (history.Count < 20)
        return null;

    // DMD를 위한 스냅샷 행렬로 변환
    var drifts = history.Select(h => h.drift).ToArray();
    var snapshots = new double[1, drifts.Length];
    for (int i = 0; i < drifts.Length; i++)
        snapshots[0, i] = drifts[i];

    using var dmd = Ula.DMD(snapshots, lambda: 0.001);

    // 주요 드리프트 모드 획득
    if (dmd.NumModes == 0) return null;

    double growthRate = dmd.GrowthRates[0];
    double currentDrift = Math.Abs(drifts.Last());

    if (growthRate <= 0)
        return null;  // 드리프트가 안정적이거나 감소 중

    // 임계값까지의 시간 추정
    // drift(t) = drift(0) * e^(rate * t)
    // threshold = drift(0) * e^(rate * t)
    // t = ln(threshold / drift(0)) / rate

    double timeSteps = Math.Log(calibrationThreshold / currentDrift) / growthRate;

    if (timeSteps < 0 || double.IsInfinity(timeSteps))
        return null;

    // 실제 시간으로 변환 (이력 샘플링 간격 기준)
    var avgInterval = (history.Last().time - history.First().time).TotalMinutes
                      / (history.Count - 1);

    return DateTime.Now.AddMinutes(timeSteps * avgInterval);
}
```

## 4. 고급 기법

### 4.1 비정상 공정을 위한 윈도우 DMD

시간에 따라 동적 특성이 변하는 공정의 경우:

```csharp
// 슬라이딩 윈도우 DMD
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

// 주파수 변화 추적
void AnalyzeFrequencyEvolution(List<DmdResult> windowedResults)
{
    Console.WriteLine("시간 윈도우 | 주요 주파수 | 성장률");
    Console.WriteLine("-".PadRight(50, '-'));

    for (int i = 0; i < windowedResults.Count; i++)
    {
        var dmd = windowedResults[i];
        double freq = Math.Abs(dmd.Frequencies[0]);
        double rate = dmd.GrowthRates[0];

        Console.WriteLine($"윈도우 {i:D3}   | {freq,17:F4} Hz | {rate,10:F6}");
    }
}
```

### 4.2 다중 스케일 DMD

주파수 대역별 분리 분석:

```csharp
void MultiScaleDMD(double[,] snapshots, double dt)
{
    // 전체 스펙트럼 분석
    using var fullDmd = Ula.DMD(snapshots, lambda: 0.01);
    Console.WriteLine("전체 스펙트럼 모드:");
    fullDmd.PrintSummary(5);

    // 저역 통과 필터 (느린 동적 특성)
    var lowPass = LowPassFilter(snapshots, cutoffHz: 1.0, dt);
    using var slowDmd = Ula.DMD(lowPass, lambda: 0.005);
    Console.WriteLine("\n느린 동적 특성 (< 1 Hz):");
    slowDmd.PrintSummary(3);

    // 고역 통과 필터 (빠른 동적 특성)
    var highPass = HighPassFilter(snapshots, cutoffHz: 5.0, dt);
    using var fastDmd = Ula.DMD(highPass, lambda: 0.02);
    Console.WriteLine("\n빠른 동적 특성 (> 5 Hz):");
    fastDmd.PrintSummary(3);
}
```

### 4.3 종점 검출을 위한 DMD

DMD를 사용하여 연마 종점 식별:

```csharp
// DMD를 이용한 실시간 종점 검출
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

        // 크기 감소 확인 (층 제거 완료)
        double magRatio = currentMag / _baselineMagnitude;

        // 주파수 변화 확인 (계면 도달)
        double freqShift = Math.Abs(currentFreq - _baselineFrequency) / _baselineFrequency;

        return magRatio < _magnitudeDropThreshold || freqShift > _frequencyThreshold;
    }
}

// 사용 예
var detector = new DmdEndpointDetector(lambda: 0.01);
detector.SetBaseline(initialSnapshots);

while (polishing)
{
    var currentWindow = GetCurrentSnapshots();
    if (detector.CheckEndpoint(currentWindow))
    {
        Console.WriteLine("종점 검출!");
        StopPolishing();
        break;
    }
}
```

## 5. 문제 해결

### 5.1 일반적인 문제와 해결책

| 문제 | 증상 | 해결책 |
|------|------|--------|
| 노이즈 모드 | 고유값 산발적 | λ 증가 |
| 동적 특성 누락 | 중요 주파수 미검출 | λ 감소, 샘플링 레이트 확인 |
| 모드 혼합 | 유사 주파수 병합 | DMD_SVD에서 더 높은 rank 사용 |
| 수치 불안정 | NaN 또는 매우 큰 값 | 데이터 스케일링 확인, λ 증가 |
| 과적합 | 모드가 노이즈와 일치 | λ 증가, rank 감소 |

### 5.2 진단 코드

```csharp
void DiagnoseDMD(double[,] snapshots)
{
    // 데이터 조건 확인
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

    Console.WriteLine($"데이터 통계:");
    Console.WriteLine($"  범위: [{minVal:E3}, {maxVal:E3}]");
    Console.WriteLine($"  평균: {mean:E3}");
    Console.WriteLine($"  동적 범위: {range:E3}");

    // 데이터 기반 λ 권장
    double recommendedLambda = range > 1e6 ? 0.1 :
                               range > 1e3 ? 0.05 :
                               range > 1 ? 0.01 : 0.001;
    Console.WriteLine($"  권장 λ: {recommendedLambda}");

    // 다양한 λ 값 테스트
    Console.WriteLine("\nλ 민감도 분석:");
    Console.WriteLine($"{"λ",-10} {"모드 1 크기",-12} {"모드 1 주파수",-12} {"안정?"}");
    Console.WriteLine("-".PadRight(50, '-'));

    foreach (double lambda in new[] { 0.001, 0.01, 0.05, 0.1, 0.5 })
    {
        try
        {
            using var dmd = Ula.DMD(snapshots, lambda: lambda);
            double mag = dmd.EigenvalueMagnitudes[0];
            double freq = Math.Abs(dmd.Frequencies[0]);
            bool stable = mag <= 1.0 && !double.IsNaN(mag) && !double.IsInfinity(freq);

            Console.WriteLine($"{lambda,-10:F3} {mag,-12:F6} {freq,-12:F4} {(stable ? "예" : "아니오")}");
        }
        catch
        {
            Console.WriteLine($"{lambda,-10:F3} {"실패",-12} {"실패",-12} 아니오");
        }
    }
}
```

## 6. 모범 사례 요약

1. **기준 λ = 0.01로 시작**하고 신호 품질에 따라 조정
2. **고차원 데이터에는 DMD_SVD 사용** (n >> m)
3. **모드 안정성 모니터링** - 안정 공정에서 고유값 크기는 ≤ 1이어야 함
4. **알려진 신호로 검증** 후 실제 데이터에 적용
5. **비정상 공정은 윈도우 DMD 고려**
6. **DMD 결과 기록**하여 공정 모니터링 및 추세 분석
7. **도메인 지식과 결합** - DMD 모드는 예상 물리와 일치해야 함

## 7. 빠른 참조

### API 요약

```csharp
// 표준 DMD
using var dmd = Ula.DMD(snapshots, lambda: 0.01);

// SVD 기반 DMD (대형 n에 적합)
using var dmd = Ula.DMD_SVD(snapshots, rank: 10, lambda: 0.01);

// 결과 접근
double[] magnitudes = dmd.EigenvalueMagnitudes;  // 모드 강도
double[] frequencies = dmd.Frequencies;           // 진동 주파수
double[] growthRates = dmd.GrowthRates;          // 감쇠/성장률
double[,] modes = dmd.Modes;                      // 공간 모드
double[,] A = dmd.AMatrix;                        // 선형 연산자

// 요약 출력
dmd.PrintSummary(maxModes: 5);
```

### λ 빠른 참조

| 시나리오 | λ 범위 |
|----------|--------|
| 깨끗한 신호 | 0.001 - 0.01 |
| 중간 노이즈 | 0.01 - 0.05 |
| 높은 노이즈 | 0.05 - 0.1 |
| 매우 노이즈 | 0.1 - 0.5 |

---

*본 가이드는 ULA (Ultra Linear Algebra) 라이브러리 문서의 일부입니다.*
*API 상세 정보는 [CSHARP_GUIDE_KO.md](CSHARP_GUIDE_KO.md)를 참조하세요.*

---

**[English Version](DMD_GUIDE.md)**
