# ULA C# 사용자 가이드

Rust 백엔드를 사용하는 고성능 선형대수 라이브러리 ULA (Ultra Linear Algebra)의 C# 개발자를 위한 종합 가이드입니다.

## 목차

1. [설치 및 설정](#설치-및-설정)
   - [ULA Setup 설치 프로그램 사용](#ula-setup-설치-프로그램-사용)
   - [수동 설정](#수동-설정)
   - [ULA.CS (단일 파일 방식) 사용](#ulacs-단일-파일-방식-사용)
   - [프로젝트 생성 배치 파일 사용](#프로젝트-생성-배치-파일-사용)
   - [프로젝트 구성](#프로젝트-구성)
2. [빠른 시작](#빠른-시작)
3. [백엔드 선택](#백엔드-선택)
4. [행렬 연산](#행렬-연산)
5. [행렬 분해](#행렬-분해)
6. [선형 솔버](#선형-솔버)
7. [유사역행렬과 최소제곱법](#유사역행렬과-최소제곱법)
8. [티호노프 정규화](#티호노프-정규화)
9. [동적 모드 분해 (DMD)](#동적-모드-분해-dmd)
10. [선형 회귀](#선형-회귀)
11. [성능 팁](#성능-팁)
12. [문제 해결](#문제-해결)
13. [API 레퍼런스](#api-레퍼런스)
14. [추가 문서](#추가-문서)

---

## 설치 및 설정

### ULA Setup 설치 프로그램 사용

C# 개발을 위한 ULA 설정의 가장 쉬운 방법은 ULA Setup 설치 프로그램을 사용하는 것입니다.

#### 1단계: 설치 프로그램 실행

```
ULA.Setup.exe
```

설치 프로그램은 다음 옵션이 있는 그래픽 인터페이스를 제공합니다:

| 옵션 | 설명 |
|------|------|
| **설치 폴더** | 기본값: `C:\Program Files\ULA` |
| **PATH에 추가** | 네이티브 라이브러리 폴더를 시스템 PATH에 추가 (권장) |
| **샘플 프로젝트 생성** | 바로 실행 가능한 샘플 프로젝트 생성 |

#### 2단계: 설치 내용

설치 후 다음 구조가 생성됩니다:

```
C:\Program Files\ULA\
├── lib/
│   └── ULA.CSharp.dll       # C# 래퍼 라이브러리 (이것을 참조)
├── native/
│   └── ula.dll              # 네이티브 Rust 라이브러리 (PATH 또는 출력 디렉토리에 필요)
├── src/                     # 참조용 소스 파일
│   ├── Ula.cs
│   ├── UlaBackend.cs
│   ├── UlaException.cs
│   ├── NativeBindings.cs
│   ├── MatrixHelper.cs
│   └── LinearRegression.cs
├── samples/
│   └── ULA.Sample/          # 샘플 프로젝트 (선택한 경우)
│       ├── ULA.Sample.csproj
│       └── Program.cs
├── create-ula-project.bat   # 프로젝트 생성 스크립트
├── install.info             # 설치 정보
└── uninstall.bat            # 제거 스크립트
```

#### 3단계: 프로젝트에서 참조

설치 후 프로젝트에 `ULA.CSharp.dll` 참조를 추가합니다:

**옵션 A: Visual Studio 사용**
1. 프로젝트 우클릭 -> 추가 -> 참조
2. `C:\Program Files\ULA\lib\ULA.CSharp.dll`로 이동
3. 추가 클릭

**옵션 B: .csproj 직접 편집**
```xml
<ItemGroup>
  <Reference Include="ULA.CSharp">
    <HintPath>C:\Program Files\ULA\lib\ULA.CSharp.dll</HintPath>
  </Reference>
</ItemGroup>

<ItemGroup>
  <!-- 네이티브 라이브러리가 출력 디렉토리에 복사되도록 보장 -->
  <ContentWithTargetPath Include="C:\Program Files\ULA\native\ula.dll"
                         TargetPath="ula.dll"
                         CopyToOutputDirectory="PreserveNewest" />
</ItemGroup>
```

---

### 수동 설정

설치 프로그램 없이 수동으로 ULA를 설정하려면:

#### 1단계: 네이티브 라이브러리 빌드

```bash
cd ula_impl

# Faer 백엔드만 (기본값, 항상 사용 가능)
cargo build --release

# CUDA 지원 포함 (NVIDIA GPU + CUDA Toolkit 필요)
cargo build --release --features cuda

# Intel MKL 지원 포함
cargo build --release --features mkl

# 모든 백엔드 포함
cargo build --release --features cuda,mkl
```

#### 2단계: 프로젝트에 파일 복사

```bash
# 네이티브 라이브러리 복사
cp ula_impl/target/release/ula.dll your_project/

# ULA.CSharp 프로젝트 참조 추가 또는 소스 파일 복사
dotnet add reference ../ULA.CSharp/ULA.CSharp.csproj
```

#### 3단계: 프로젝트 구성

`ula.dll`이 출력 디렉토리에 복사되도록 `.csproj`에 추가:

```xml
<ItemGroup>
  <None Include="ula.dll">
    <CopyToOutputDirectory>PreserveNewest</CopyToOutputDirectory>
  </None>
</ItemGroup>
```

---

## 빠른 시작

```csharp
using ULA;

class Program
{
    static void Main()
    {
        // 1단계: ULA 초기화 (필수, 시작 시 한 번 호출)
        if (!Ula.Initialize(UlaBackend.Auto))
        {
            Console.WriteLine("ULA 초기화 실패!");
            return;
        }

        // 2단계: 사용 가능한 항목 확인
        Console.WriteLine($"백엔드: {Ula.CurrentBackend}");
        Console.WriteLine($"사용 가능: {string.Join(", ", Ula.AvailableBackends)}");

        // 3단계: 라이브러리 사용
        var a = new double[,] { { 1, 2 }, { 3, 4 } };
        var b = new double[,] { { 5, 6 }, { 7, 8 } };
        var c = new double[2, 2];

        Ula.Gemm(a, b, c);

        Console.WriteLine($"결과: [{c[0,0]}, {c[0,1]}; {c[1,0]}, {c[1,1]}]");
        // 출력: 결과: [19, 22; 43, 50]
    }
}
```

---

## 백엔드 선택

### 사용 가능한 백엔드

| 백엔드 | 열거형 값 | 설명 | 사용 시기 |
|--------|-----------|------|-----------|
| Auto | `UlaBackend.Auto` | 최적 백엔드 자동 선택 | 기본 선택 |
| Faer | `UlaBackend.Faer` | 순수 Rust (항상 사용 가능) | 소형 행렬, CPU 전용 |
| MKL | `UlaBackend.Mkl` | Intel Math Kernel Library | Intel CPU |
| CUDA | `UlaBackend.Cuda` | NVIDIA GPU 가속 | 대형 행렬 (1000+) |

### 초기화

```csharp
// 최적 백엔드 자동 감지 (권장)
Ula.Initialize(UlaBackend.Auto);

// 특정 백엔드 강제
Ula.Initialize(UlaBackend.Faer);   // 순수 Rust
Ula.Initialize(UlaBackend.Cuda);   // NVIDIA GPU
Ula.Initialize(UlaBackend.Mkl);    // Intel MKL
```

### 백엔드 가용성 확인

```csharp
// 모든 사용 가능한 백엔드 나열
Console.WriteLine("사용 가능한 백엔드:");
foreach (var backend in Ula.AvailableBackends)
{
    Console.WriteLine($"  - {backend}");
}

// 특정 백엔드 확인
if (Ula.IsAvailable(UlaBackend.Cuda))
{
    Console.WriteLine("CUDA 사용 가능!");
    Ula.Initialize(UlaBackend.Cuda);
}
else
{
    Console.WriteLine("CUDA 불가, Faer 사용");
    Ula.Initialize(UlaBackend.Faer);
}

// 현재 백엔드 확인
Console.WriteLine($"현재 백엔드: {Ula.CurrentBackend}");
```

---

## 행렬 연산

### 행렬 곱셈 (GEMM)

$\mathbf{C} = \mathbf{A} \times \mathbf{B}$ 계산:

```csharp
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var b = new double[,] { { 5, 6 }, { 7, 8 } };
var c = new double[2, 2];

Ula.Gemm(a, b, c);
// c = [[19, 22], [43, 50]]
```

### 행렬 차원

- A: m x k
- B: k x n
- C: m x n (출력)

```csharp
int m = 100, k = 50, n = 75;
var a = new double[m, k];
var b = new double[k, n];
var c = new double[m, n];

// 행렬 채우기...
Ula.Gemm(a, b, c);
```

---

## 행렬 분해

### QR 분해

$\mathbf{A} = \mathbf{Q} \mathbf{R}$ 분해 ($\mathbf{Q}$: 직교, $\mathbf{R}$: 상삼각):

```csharp
var a = new double[,] {
    { 1, 2 },
    { 3, 4 },
    { 5, 6 }
};

var (Q, R) = Ula.QR(a);

// Q: 3x2 직교 행렬
// R: 2x2 상삼각 행렬
Console.WriteLine($"Q 차원: {Q.GetLength(0)}x{Q.GetLength(1)}");
Console.WriteLine($"R 차원: {R.GetLength(0)}x{R.GetLength(1)}");
```

### 촐레스키 분해

대칭 양정치 행렬의 경우 $\mathbf{A} = \mathbf{L} \mathbf{L}^\top$ 분해:

```csharp
// 대칭 양정치 행렬
var spd = new double[,] {
    { 4, 2 },
    { 2, 5 }
};

var L = Ula.Cholesky(spd);

// L: 하삼각 행렬
Console.WriteLine($"L[0,0] = {L[0,0]:F4}");  // 2.0
Console.WriteLine($"L[1,0] = {L[1,0]:F4}");  // 1.0
Console.WriteLine($"L[1,1] = {L[1,1]:F4}");  // 2.0
```

**중요**: 입력 행렬은 대칭 양정치여야 합니다. 그렇지 않으면 `UlaException`이 발생합니다.

### SVD 분해

특이값 분해: $\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$

```csharp
var a = new double[,] {
    { 1, 2, 3 },
    { 4, 5, 6 }
};

var (U, S, Vt) = Ula.SVD(a);

// U: m x k 행렬 (왼쪽 특이벡터)
// S: k 길이 배열 (특이값, 내림차순)
// Vt: k x n 행렬 (오른쪽 특이벡터, 전치)
// k = min(m, n)

Console.WriteLine($"특이값: {string.Join(", ", S.Select(x => x.ToString("F4")))}");
```

---

## 선형 솔버

### QR을 사용한 풀이

QR 분해로 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 풀이 (안정적, 범용):

```csharp
var a = new double[,] {
    { 2, 1 },
    { 1, 3 }
};
var b = new double[] { 5, 6 };

var x = Ula.SolveQR(a, b);

Console.WriteLine($"x = [{x[0]:F4}, {x[1]:F4}]");
// 검증: 2*x[0] + x[1] = 5, x[0] + 3*x[1] = 6
```

### 촐레스키를 사용한 풀이

대칭 양정치 행렬용 (더 빠르지만 SPD 필요):

```csharp
var spd = new double[,] {
    { 4, 2 },
    { 2, 5 }
};
var b = new double[] { 1, 1 };

var x = Ula.SolveCholesky(spd, b);

Console.WriteLine($"x = [{x[0]:F4}, {x[1]:F4}]");
```

### 솔버 선택 가이드

| 솔버 | 행렬 유형 | 속도 | 안정성 |
|------|-----------|------|--------|
| `SolveQR` | 모든 정방행렬 | 느림 | 더 안정 |
| `SolveCholesky` | 대칭 양정치 | 빠름 | 덜 안정 |

---

## 유사역행렬과 최소제곱법

### 무어-펜로즈 유사역행렬

$\mathbf{A} \mathbf{A}^+ \mathbf{A} = \mathbf{A}$를 만족하는 $\mathbf{A}^+$ 계산:

```csharp
// 정방행렬
var a = new double[,] { { 1, 2 }, { 3, 4 } };
var pinv = Ula.PseudoInverse(a);

// 직사각 행렬 (과결정)
var tall = new double[,] {
    { 1, 2 },
    { 3, 4 },
    { 5, 6 }
};
var pinvTall = Ula.PseudoInverse(tall);
// pinvTall: 2x3 행렬 (좌역행렬)

// 특이값에 대한 사용자 정의 허용치
var pinvCustom = Ula.PseudoInverse(a, tolerance: 1e-10);
```

### 최소제곱법

$\min \|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2$ 풀이:

```csharp
// 직선 피팅: y = intercept + slope * x
// 설계 행렬 [1, x]
var a = new double[,] {
    { 1, 1 },   // [1, x_1]
    { 1, 2 },   // [1, x_2]
    { 1, 3 }    // [1, x_3]
};
var b = new double[] { 1, 2, 3 };  // y 값

var x = Ula.LeastSquares(a, b);

Console.WriteLine($"절편: {x[0]:F4}");  // ~ 0
Console.WriteLine($"기울기: {x[1]:F4}");  // ~ 1
```

---

## 티호노프 정규화

티호노프 정규화 (릿지 회귀)는 EPD 센서 등 노이즈가 있는 데이터 작업에 필수적입니다. 유사역행렬이 노이즈를 증폭하는 것을 방지합니다.

### MathNet 대비 성능 요약

ULA는 최소제곱 연산에서 MathNet.Numerics를 크게 능가합니다:

| 크기 | ULA 티호노프 | MathNet | ULA 속도 향상 |
|------|--------------|---------|---------------|
| 100×50 | 0.05 ms | 2.41 ms | **50배 빠름** |
| 500×200 | 1.22 ms | 144.58 ms | **119배 빠름** |
| 1000×500 | 7.63 ms | 1,773 ms | **232배 빠름** |
| 2000×1000 | 46.05 ms | 15,510 ms | **337배 빠름** |

ULA의 성능 이점은 Rust로 작성된 faer의 최적화된 BLAS 루틴에서 비롯됩니다.

### 왜 티호노프를 사용하는가?

표준 유사역행렬 $\mathbf{A}^+ = \mathbf{V} \boldsymbol{\Sigma}^+ \mathbf{U}^\top$는 특이값이 작을 때 노이즈를 증폭할 수 있습니다. 티호노프 정규화는 페널티 항을 추가합니다:

$$\mathbf{A}_\lambda^+ = (\mathbf{A}^\top \mathbf{A} + \lambda \mathbf{I})^{-1} \mathbf{A}^\top$$

여기서:
- $\lambda$ (람다)는 정규화 파라미터
- 큰 $\lambda$ = 더 많은 정규화 = 더 많은 노이즈 억제 (단, 과소적합 가능)
- 작은 $\lambda$ = 덜 정규화 = 표준 유사역행렬에 가까움

### 기본 구성

ULA는 **티호노프를 기본** 유사역행렬 방법으로 사용하며 λ = 0.01:

```csharp
// ULA 초기화 - 티호노프가 이미 기본값
Ula.Initialize(UlaBackend.Auto);

// 현재 설정 확인
Console.WriteLine($"Pinv 방법: {Ula.CurrentPinvMethod}");    // Tikhonov
Console.WriteLine($"람다: {Ula.TikhonovLambda}");           // 0.01

// 표준 PseudoInverse가 이제 내부적으로 티호노프 사용
var pinv = Ula.PseudoInverse(noisyMatrix);
```

### 정규화 파라미터 구성

```csharp
// 노이즈 레벨에 따라 람다 조정
Ula.SetTikhonovLambda(0.001);  // 덜 정규화 (낮은 노이즈)
Ula.SetTikhonovLambda(0.1);    // 더 정규화 (높은 노이즈)
Ula.SetTikhonovLambda(1.0);    // 강한 정규화 (매우 노이즈한 데이터)

// 예: 높은 노이즈의 EPD 센서 데이터
Ula.SetTikhonovLambda(0.05);
var pinv = Ula.PseudoInverse(epdMatrix);
```

### 방법 전환

```csharp
// SVD 기반 유사역행렬 사용 (표준 무어-펜로즈)
Ula.SetPinvMethod(PinvMethod.SVD);
var svdPinv = Ula.PseudoInverse(matrix);

// 티호노프로 복귀
Ula.SetPinvMethod(PinvMethod.Tikhonov);
Ula.SetTikhonovLambda(0.01);
var tikhonovPinv = Ula.PseudoInverse(matrix);
```

### 명시적 티호노프 메서드

세밀한 제어를 위해 호출별 람다가 있는 명시적 티호노프 메서드 사용:

```csharp
// 명시적 람다로 유사역행렬 (전역 설정 무시)
var pinv1 = Ula.PseudoInverseTikhonov(matrix, lambda: 0.01);
var pinv2 = Ula.PseudoInverseTikhonov(matrix, lambda: 0.1);

// 티호노프 정규화 최소제곱
// 풀이: min ||Ax - b||² + λ||x||² (릿지 회귀)
var x = Ula.LeastSquaresTikhonov(A, b, lambda: 0.05);
```

### 람다 선택 가이드

| 데이터 유형 | 권장 λ | 비고 |
|-------------|--------|------|
| 깨끗한 데이터 | 0.001 또는 SVD | 낮은 노이즈, 표준 pinv 사용 |
| 중간 노이즈 | 0.01 (기본값) | 좋은 시작점 |
| 높은 노이즈 (EPD) | 0.05 - 0.1 | 상당한 노이즈 억제 |
| 매우 노이즈 | 0.5 - 1.0 | 강한 정규화 |

**팁**: 교차 검증을 사용하여 특정 응용에 최적의 λ를 찾으세요.

---

## 동적 모드 분해 (DMD)

DMD는 시계열 데이터에서 시공간적으로 일관된 구조를 추출하는 데이터 기반 방법입니다. 유체 역학, 기후 과학, 센서 데이터 분석에 널리 사용됩니다.

> **상세 응용 가이드**는 CMP/EPD 특화 조건 (웨이퍼 유형, 슬러리 유형, 경시성, 희석 비율), 람다 선택, 윈도우 DMD 같은 고급 기법을 포함하여 **[DMD_GUIDE_KO.md](DMD_GUIDE_KO.md)**를 참조하세요.

### DMD 작동 원리

시계열 스냅샷 $\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_m]$이 주어지면 DMD는 다음을 찾습니다:
1. **동적 연산자 $\mathbf{A}$**: $\mathbf{x}_{k+1} \approx \mathbf{A} \mathbf{x}_k$를 만족하는 최적 선형 연산자
2. **DMD 모드**: 공간 패턴 ($\mathbf{A}$의 고유벡터)
3. **고유값**: 각 모드의 성장률과 주파수

$$\mathbf{A} = \mathbf{X}_2 \cdot \mathbf{X}_1^+ \quad \text{여기서} \quad \mathbf{X}_1 = [\mathbf{x}_1, \ldots, \mathbf{x}_{m-1}], \quad \mathbf{X}_2 = [\mathbf{x}_2, \ldots, \mathbf{x}_m]$$

ULA는 유사역행렬에 티호노프 정규화를 사용하여 노이즈에 강건합니다.

### 기본 사용법

```csharp
using ULA;

// 시계열 데이터: n 공간 포인트 × m 시간 스냅샷
double[,] snapshots = new double[100, 500];  // 100 센서, 500 타임 스텝
// ... 센서 데이터 채우기 ...

// 티호노프 정규화로 DMD 계산
using var dmd = Ula.DMD(snapshots, lambda: 0.01);

// 결과 접근
Console.WriteLine($"모드 수: {dmd.NumModes}");
Console.WriteLine($"상태 차원: {dmd.StateDimension}");

// 고유값 분석
var magnitudes = dmd.EigenvalueMagnitudes;  // |λ|
var growthRates = dmd.GrowthRates;          // log|λ| (타임 스텝당)
var frequencies = dmd.Frequencies;           // 위상/2π (스텝당 사이클)

// 요약 출력
dmd.PrintSummary();
```

### SVD 기반 DMD (Exact DMD)

고차원 데이터 (n >> m)의 경우 SVD 기반 DMD가 더 효율적:

```csharp
// 랭크 절단 SVD 기반 DMD
using var dmd = Ula.DMD_SVD(snapshots, rank: 10, lambda: 0.01);

// 상위 10개 모드만 계산
Console.WriteLine($"{dmd.NumModes}개 모드 계산됨");
```

### DMD 결과 해석

```csharp
using var dmd = Ula.DMD(snapshots, lambda: 0.01);

// 고유값 크기 |λ| > 1: 성장 모드
// 고유값 크기 |λ| < 1: 감쇠 모드
// 고유값 크기 |λ| ≈ 1: 안정 모드

var mags = dmd.EigenvalueMagnitudes;
var rates = dmd.GrowthRates;
var freqs = dmd.Frequencies;

for (int i = 0; i < Math.Min(5, dmd.NumModes); i++)
{
    string stability = mags[i] > 1.01 ? "성장" :
                       mags[i] < 0.99 ? "감쇠" : "안정";

    Console.WriteLine($"모드 {i + 1}: |λ|={mags[i]:F4}, " +
                      $"속도={rates[i]:F4}, 주파수={freqs[i]:F4} ({stability})");
}

// 공간 모드 패턴 접근
double[,] modes = dmd.Modes;  // n × numModes 행렬

// 동적 행렬 A 접근
double[,] A = dmd.AMatrix;    // n × n 행렬
```

### DmdResult 클래스 레퍼런스

| 속성 | 타입 | 설명 |
|------|------|------|
| `EigenvaluesReal` | `double[]` | 고유값 실수부 $\text{Re}(\lambda_i)$ |
| `EigenvaluesImag` | `double[]` | 고유값 허수부 $\text{Im}(\lambda_i)$ |
| `Modes` | `double[,]` | DMD 모드 ($n \times r$ 행렬) |
| `AMatrix` | `double[,]` | 동적 행렬 $\mathbf{A}$ ($n \times n$) |
| `NumModes` | `int` | 모드 수 |
| `StateDimension` | `int` | 상태 차원 ($n$) |
| `EigenvalueMagnitudes` | `double[]` | 각 고유값의 $\|\lambda_i\|$ |
| `EigenvaluePhases` | `double[]` | 위상 각도 $\theta_i$ (라디안) |
| `GrowthRates` | `double[]` | 타임 스텝당 $\ln\|\lambda_i\|$ |
| `Frequencies` | `double[]` | 타임 스텝당 $\frac{\theta_i}{2\pi}$ 사이클 |

**참고**: `DmdResult`는 `IDisposable`을 구현합니다. 네이티브 메모리를 적절히 해제하려면 항상 `using` 문을 사용하세요.

---

## 선형 회귀

### 단순 선형 회귀

단일 예측 변수: $y = \beta_0 + \beta_1 x$

```csharp
var x = new double[] { 1, 2, 3, 4, 5 };
var y = new double[] { 5, 8, 11, 14, 17 };  // y = 2 + 3x

var (intercept, slope, r2) = Ula.SimpleRegression(x, y);

Console.WriteLine($"절편: {intercept:F4}");  // 2.0
Console.WriteLine($"기울기: {slope:F4}");    // 3.0
Console.WriteLine($"R-제곱: {r2:F4}");       // 1.0
```

### 다중 선형 회귀

전체 통계가 있는 다중 예측 변수 $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \ldots + \beta_p x_p$:

```csharp
// y = beta_0 + beta_1*x1 + beta_2*x2
var X = new double[,] {
    { 1, 1 },
    { 2, 1 },
    { 1, 2 },
    { 2, 2 },
    { 3, 3 }
};
var y = new double[] { 6, 8, 9, 11, 16 };  // y = 1 + 2*x1 + 3*x2

using var model = LinearRegression.Fit(X, y, SolveMethod.QR);

// 결과 접근
Console.WriteLine($"R-제곱: {model.RSquared:F6}");
Console.WriteLine($"수정 R-제곱: {model.AdjustedRSquared:F6}");
Console.WriteLine($"표준 오차: {model.StandardError:F6}");
Console.WriteLine($"F-통계량: {model.FStatistic:F4}");
Console.WriteLine($"관측치: {model.Observations}");

// 계수 [절편, beta_1, beta_2, ...]
Console.WriteLine("\n계수:");
for (int i = 0; i < model.Coefficients.Length; i++)
{
    string name = i == 0 ? "(절편)" : $"X{i}";
    Console.WriteLine($"  {name}: {model.Coefficients[i]:F4} " +
                     $"(SE: {model.CoefficientStdErrors[i]:F4}, " +
                     $"t: {model.TStatistics[i]:F4})");
}

// 예측
var XTest = new double[,] { { 2, 3 }, { 4, 5 } };
var predictions = model.Predict(XTest);
Console.WriteLine($"\n예측: [{string.Join(", ", predictions.Select(p => p.ToString("F2")))}]");
```

### 솔버 방법

| 방법 | 열거형 | 장점 | 단점 |
|------|--------|------|------|
| QR | `SolveMethod.QR` | 더 수치적으로 안정 | 느림 |
| 촐레스키 | `SolveMethod.Cholesky` | 빠름 | 불량조건 데이터에 덜 안정 |

```csharp
// 안정성을 위해 QR 사용 (기본값, 권장)
using var modelQR = LinearRegression.Fit(X, y, SolveMethod.QR);

// 속도를 위해 촐레스키 사용 (데이터가 양호한 경우)
using var modelChol = LinearRegression.Fit(X, y, SolveMethod.Cholesky);
```

### 메모리 관리

`LinearRegression` 클래스는 네이티브 메모리를 할당합니다. 항상 적절히 dispose하세요:

```csharp
// 권장: using 문
using var model = LinearRegression.Fit(X, y);
// 범위 끝에서 자동 dispose

// 대안: 명시적 dispose
var model2 = LinearRegression.Fit(X, y);
try
{
    // 모델 사용...
}
finally
{
    model2.Dispose();
}
```

---

## 성능 팁

### 1. 적절한 백엔드 선택

| 행렬 크기 | 권장 백엔드 | 이유 |
|-----------|-------------|------|
| < 500x500 | Faer | GPU 오버헤드가 이점 초과 |
| 500-2000 | 둘 다 가능 | 특정 워크로드 테스트 |
| > 2000x2000 | CUDA | GPU 병렬처리 이점 |

### 2. 한 번만 초기화

백엔드 전환 오버헤드 최소화:

```csharp
// 좋음: 시작 시 한 번 초기화
Ula.Initialize(UlaBackend.Cuda);
for (int i = 0; i < 1000; i++)
{
    Ula.Gemm(a, b, c);  // CUDA 사용
}

// 나쁨: 매 반복마다 전환 (오버헤드!)
for (int i = 0; i < 1000; i++)
{
    Ula.Initialize(UlaBackend.Cuda);
    Ula.Gemm(a, b, c);
}
```

### 3. 출력 배열 재사용

루프에서 할당 방지:

```csharp
// 좋음: 한 번 할당, 재사용
var c = new double[m, n];
for (int i = 0; i < iterations; i++)
{
    Ula.Gemm(a[i], b[i], c);
    ProcessResult(c);
}

// 나쁨: 루프 내 할당
for (int i = 0; i < iterations; i++)
{
    var c = new double[m, n];  // 매 반복마다 할당!
    Ula.Gemm(a[i], b[i], c);
}
```

### 4. 연산별 백엔드 권장

| 연산 | 최적 백엔드 | 비고 |
|------|-------------|------|
| GEMM (대형) | CUDA | GPU에서 잘 확장 |
| GEMM (소형) | Faer | GPU 오버헤드가 지배 |
| QR | Faer | CUDA는 CPU로 폴백 |
| 촐레스키 | Faer | CUDA는 CPU로 폴백 |
| SVD (소형) | Faer | GPU 오버헤드가 지배 |
| SVD (대형) | CUDA | > 3000x3000에서 GPU 이점 |
| 유사역행렬 | 상황에 따라 | 기반 SVD에 의존 |

### 5. 벤치마크 데이터

**행렬 곱셈 (GEMM):**

| 크기 | Faer | CUDA | 속도 향상 |
|------|------|------|-----------|
| 500x500 | 3.27 ms | 3.18 ms | 1.03x |
| 1000x1000 | 19.15 ms | 15.27 ms | 1.25x |
| 2000x2000 | 113.66 ms | 89.97 ms | 1.26x |
| 4000x4000 | 706.00 ms | 533.28 ms | 1.32x |

---

## 문제 해결

### 일반적인 오류

#### "ULA 라이브러리 초기화 실패"

```csharp
if (!Ula.Initialize(UlaBackend.Auto))
{
    Console.WriteLine("확인 사항:");
    Console.WriteLine("1. ula.dll이 응용 프로그램 디렉토리에 있습니까?");
    Console.WriteLine("2. 네이티브 라이브러리 경로가 시스템 PATH에 있습니까?");
    Console.WriteLine("3. ULA Setup이 'PATH에 추가' 옵션으로 실행되었습니까?");
}
```

**해결책:**
1. "PATH에 추가" 체크하고 ULA Setup 실행
2. 출력 디렉토리에 `ula.dll` 복사
3. PATH 환경 변수에 네이티브 라이브러리 경로 추가

#### "행렬이 양정치가 아님"

```csharp
// 촐레스키는 대칭 양정치 행렬 필요
var notSpd = new double[,] { { 1, 2 }, { 3, 4 } };  // SPD 아님

try
{
    var L = Ula.Cholesky(notSpd);
}
catch (UlaException ex)
{
    Console.WriteLine("대칭 양정치 행렬을 사용하세요");

    // SPD 생성: A * A^T는 항상 SPD
    var spd = MultiplyTranspose(notSpd, notSpd);
}
```

#### "차원 불일치"

```csharp
// 곱셈 A(m,k) * B(k,n) = C(m,n)의 경우
// 내부 차원이 일치해야!

var a = new double[2, 3];  // 2x3
var b = new double[4, 2];  // 4x2 - 잘못됨! 3xN이어야

// 올바름:
var bCorrect = new double[3, 2];  // 3x2 - 내부 차원 일치
var c = new double[2, 2];         // 2x2 - 외부 차원
```

#### "CUDA 사용 불가"

```csharp
if (!Ula.IsAvailable(UlaBackend.Cuda))
{
    Console.WriteLine("CUDA 사용 불가. 확인:");
    Console.WriteLine("1. NVIDIA GPU 설치?");
    Console.WriteLine("2. CUDA Toolkit 12.x 설치?");
    Console.WriteLine("3. --features cuda로 라이브러리 컴파일?");

    // Faer로 폴백
    Ula.Initialize(UlaBackend.Faer);
}
```

### 네이티브 라이브러리 오류 코드

| 코드 | 의미 |
|------|------|
| 0 | 성공 |
| 1 | 행렬이 특이 또는 양정치 아님 |
| 2 | 차원 불일치 |
| 3 | 백엔드 사용 불가 |
| 기타 | 백엔드별 오류 |

---

## API 레퍼런스

### Ula 정적 클래스

#### 초기화

| 메서드 | 설명 |
|--------|------|
| `bool Initialize(UlaBackend backend)` | 지정된 백엔드로 초기화. 성공 시 true 반환. |
| `UlaBackend CurrentBackend` | 현재 활성 백엔드 가져오기. |
| `bool IsAvailable(UlaBackend backend)` | 특정 백엔드 사용 가능 여부 확인. |
| `UlaBackend[] AvailableBackends` | 모든 사용 가능한 백엔드 가져오기. |

#### 티호노프 정규화 설정

| 메서드 | 설명 |
|--------|------|
| `void SetPinvMethod(PinvMethod method)` | 유사역행렬 방법 설정 (SVD 또는 Tikhonov). 기본값: Tikhonov. |
| `PinvMethod CurrentPinvMethod` | 현재 유사역행렬 방법 가져오기. |
| `void SetTikhonovLambda(double lambda)` | 티호노프 정규화 파라미터 설정 (λ > 0). 기본값: 0.01. |
| `double TikhonovLambda` | 현재 티호노프 람다 가져오기. |

#### 행렬 연산

| 메서드 | 설명 |
|--------|------|
| `void Gemm(double[,] a, double[,] b, double[,] c)` | 행렬 곱셈: C = A x B |
| `(double[,] Q, double[,] R) QR(double[,] a)` | QR 분해 |
| `double[,] Cholesky(double[,] a)` | 촐레스키 분해 (SPD 행렬 필요) |
| `(double[,] U, double[] S, double[,] Vt) SVD(double[,] a)` | SVD 분해 |

#### 솔버

| 메서드 | 설명 |
|--------|------|
| `double[] SolveQR(double[,] a, double[] b)` | QR로 Ax=b 풀이 |
| `double[] SolveCholesky(double[,] a, double[] b)` | 촐레스키로 Ax=b 풀이 (SPD 필요) |
| `double[,] PseudoInverse(double[,] a, double tolerance = -1)` | 유사역행렬 (전역 방법 사용: SVD 또는 Tikhonov) |
| `double[] LeastSquares(double[,] a, double[] b)` | 최소제곱 해 |
| `double[,] PseudoInverseTikhonov(double[,] a, double lambda)` | 명시적 λ로 티호노프 정규화 유사역행렬 |
| `double[] LeastSquaresTikhonov(double[,] a, double[] b, double lambda)` | 명시적 λ로 티호노프 정규화 최소제곱 |
| `(double, double, double) SimpleRegression(double[] x, double[] y)` | 단순 선형 회귀 (절편, 기울기, R²) |
| `DmdResult DMD(double[,] snapshots, double lambda, int rank)` | 티호노프 정규화 동적 모드 분해 |
| `DmdResult DMD_SVD(double[,] snapshots, int rank, double lambda)` | SVD 기반 차원 축소 DMD |

### 열거형

#### UlaBackend

| 값 | 설명 |
|----|------|
| `Auto` | 최적 백엔드 자동 감지 |
| `Faer` | 순수 Rust 구현 (항상 사용 가능) |
| `Mkl` | Intel Math Kernel Library |
| `Cuda` | NVIDIA CUDA 가속 |

#### SolveMethod

| 값 | 설명 |
|----|------|
| `QR` | QR 분해 (더 안정, 기본값) |
| `Cholesky` | 촐레스키 분해 (더 빠름, 덜 안정) |

#### PinvMethod

| 값 | 설명 |
|----|------|
| `SVD` | 표준 SVD 기반 유사역행렬 (무어-펜로즈) |
| `Tikhonov` | 티호노프 정규화 (기본값, 노이즈 데이터에 적합) |

---

## 추가 문서

- **[DMD_GUIDE_KO.md](DMD_GUIDE_KO.md)** - CMP/EPD 분석을 위한 상세 DMD 응용 가이드:
  - 웨이퍼 유형 조건 및 λ 선택
  - 슬러리 유형 및 경시성 고려사항
  - 헤드 마모 감지
  - 슬러리+DI 비율 효과
  - **에디 커런트 센서 드리프트 보정** (열 드리프트, 실시간 보정, 교정 일정)
  - 윈도우 및 다중 스케일 DMD 기법
  - DMD를 이용한 종점 검출

---

## 버전 이력

- **v1.3.0**: 동적 모드 분해 (DMD)
  - 시계열 분석을 위한 `DMD()` 및 `DMD_SVD()` 추가
  - faer의 고유값 분해 및 BLAS 루틴으로 최적화
  - 노이즈 강건성을 위한 티호노프 정규화 통합
  - 고유값 분석 헬퍼가 있는 `DmdResult` 클래스

- **v1.2.0**: 성능 최적화
  - faer의 BLAS matmul로 SVD 유사역행렬 최적화 (MathNet 대비 24x-125x 빠름)
  - faer의 촐레스키 및 삼각 풀이로 티호노프 최적화 (MathNet 대비 50x-337x 빠름)
  - SVD와 티호노프 모두 faer의 병렬 BLAS 루틴 사용
  - ULA 티호노프가 ULA SVD보다 2.5-2.7x 빠름

- **v1.1.0**: 티호노프 정규화 추가
  - 티호노프 유사역행렬을 기본 방법으로
  - `PseudoInverseTikhonov` 및 `LeastSquaresTikhonov` 메서드
  - 구성 가능한 람다 파라미터

- **v1.0.0**: Faer, MKL, CUDA 백엔드로 초기 릴리스
  - GUI가 있는 ULA Setup 설치 프로그램
  - 완전한 C# 래퍼 라이브러리

---

## 지원

문제 및 기능 요청은 프로젝트 저장소를 참조하세요.

---

**[English Version](CSHARP_GUIDE.md)**
