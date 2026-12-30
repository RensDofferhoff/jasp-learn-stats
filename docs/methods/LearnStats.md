# Methods Card: Learn Classical Statistics (`jasp-learn-stats`)

> **Tier 2 Classical Pedagogical Methods Card** — Complete code-grounded statistical and simulation reference for all 10 interactive frequentist learning analyses in `jasp-learn-stats` (`src/jasp_learn_stats/`): descriptive statistics, sampling variability, standard error, Central Limit Theorem, confidence interval coverage, Normal and Binomial distribution explorers, statistical test decision tree, effect-size demonstrations, and p-value simulations. Links shared moments, Hyndman–Fan quantiles, normality tests, noncentral $t$ CIs, $t$ CIs, and correlation CIs to **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02: Nonparametric, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)).

- **Analysis ID(s):** `LSTdescriptives`, `LSTsampleVariability`, `LSTstandardError`, `LSTcentralLimitTheorem`, `LSTconfidenceIntervals`, `LSTnormDist`, `LSTbinomDist`, `LSTdecisionTree`, `LSeffectSizes`, `pValues` (10 analyses total)
- **Python Source Files:** `python/modules/jasp-learn-stats/src/jasp_learn_stats/{__init__, _common, descriptives, sampling, inference, distributions, decision_tree, effect_sizes}.py`
- **Core `jasp-stats` Functions & Tier 1 Chapters:**
  - [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md): `safe_mean`, `safe_std`, `safe_var`, `safe_mean_and_std`, `r_quantile` (Type 2 & Type 7), `t_ci`, `noncentral_t_ci_for_d`, `shapiro_wilk_safe`, `shapiro_francia`, `lilliefors_test`, `cvm_norm_test`, `ad_norm_test`
  - [Chapter 02: Nonparametric, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md): `safe_corrcoef_pair`, `correlation_ci`
  - Histogram binning and raincloud plots via `jasp_graphs.histogram_bin_edges` and `jasp_graphs.raincloud`
- **Reference R Implementation:** `jaspLearnStats` R module alongside CRAN packages `stats`, `nortest`, `goftest`, `sn`, `psych` / `MBESS`, `statpsych`, `metafor`, and `HDInterval`

---

## 1. Statistical Models, Parameterizations & Formulas

### 1.1 Descriptive Statistics (`LSTdescriptives` — `descriptives.py`)

Accepts three data sources: a comma/whitespace/semicolon-separated numeric sequence (`dataSequence`), a dataset scale column (`dataVariable`), or a simulated random sample (`dataRandom`, size $n \in [1, 50000]$) drawn from $\mathrm{Binomial}(n_B, p)$, $\mathrm{Poisson}(\lambda)$, $\mathrm{SkewNormal}(\xi, \omega, \alpha)$, $\mathrm{Uniform}(a, b)$, or $\mathrm{Normal}(\mu, \sigma)$.

`_step_compute_desc_stats` computes:
- Sample mean $\bar{x}$, unbiased sample variance $s^2$ (`ddof = 1`), and sample standard deviation $s$.
- Five-number summary (`min`, `Q1`, `median`, `Q3`, `max`), `range = max - min`, and `IQR = Q3 - Q1` using **Hyndman & Fan Type 2 quantiles** (`jasp_stats.r_quantile(values, [0, 0.25, 0.5, 0.75, 1], qtype=2)`, matching `jaspLearnStats` `LSTdescriptives.R`).
- Discrete mode(s): all unique values achieving maximum frequency $c_{\max}$ when $c_{\max} > 1$ or repeated values exist; otherwise `"All unique"`.
- Automatic discreteness detection (`np.all((values % 1.0) == 0.0)`) switches between a discrete barplot and a continuous count/density histogram.

---

### 1.2 Parent Populations, Sampling Variability, Standard Error & CLT (`LSTcentralLimitTheorem`, `LSTstandardError`, `LSTsampleVariability` — `sampling.py`)

All three analyses share `_step_generate_and_sample` (`cache="always"`). An infinite parent population is realized via a standardized 100,000-element pool (`pop_n = 100_000`) sampled **with replacement**; a finite parent population in `LSTsampleVariability` (`svParentFinite`) constructs a pool of exact size $N = \text{svParentSize}$ and draws $k = \text{cltSampleAmount}$ disjoint samples of size $n = \text{cltSampleSize}$ **without replacement** from a single random permutation (`k * n <= N` enforced).

#### Exact Population Standardization & Theoretical Standard Error — Eq. `(1)`

```math
\begin{aligned}
\text{Normal}(\mu, \sigma): &\quad x_{\mathrm{pop}} = \mu + \sigma\,\frac{z - \bar{z}}{s_z}, \qquad \sigma_{\mathrm{pop}} = \sigma, \\[4pt]
\text{Uniform}(\mu, R): &\quad x_{\mathrm{pop}} = \mu + (u - \bar{u}), \quad u \sim \mathrm{Unif}\!\left(\mu - \frac{R}{2},\; \mu + \frac{R}{2}\right), \qquad \sigma_{\mathrm{pop}} = \frac{R}{\sqrt{12}}, \\[4pt]
\text{SkewNormal}(\mu, \sigma, \alpha): &\quad x_{\mathrm{pop}} = \mu + \sigma\,\frac{y - \bar{y}}{s_y}, \quad y \sim \mathrm{SN}(0, 1, \alpha), \qquad \sigma_{\mathrm{pop}} = \sigma, \\[4pt]
\text{Binomial (2-cat, } p \text{):} &\quad \mathrm{round}(N p) \text{ copies of } 1 \text{ and } N - \mathrm{round}(N p) \text{ copies of } 2, \qquad \sigma_{\mathrm{pop}} = \sqrt{p(1 - p)}, \\[6pt]
\text{Sample stats \& CLT SE:} &\quad \bar{x}_j = \frac{1}{n}\sum_{i=1}^n x_{ji}, \qquad s_j = \sqrt{\frac{1}{n - 1}\sum_{i=1}^n (x_{ji} - \bar{x}_j)^2}, \qquad \widehat{\mathrm{SE}}_j = \frac{s_j}{\sqrt{n}}, \qquad \mathrm{SE}_{\mathrm{theo}} = \frac{\sigma_{\mathrm{pop}}}{\sqrt{n}}.
\end{aligned}
\tag{1}
```

- Skew-normal slant magnitudes (`_skew_alpha`): simulation uses $\lvert\alpha\rvert \in \lbrace 1.5, 3.0, 10.0 \rbrace$ (`low`, `medium`, `high`), while the theoretical parent density plot uses $\lvert\alpha\rvert \in \lbrace 2.0, 5.0, 50.0 \rbrace$ (negated for `left` skew) and rescales `skewnorm.pdf` to exact $(\mu, \sigma_{\mathrm{pop}})$ via $\delta = \alpha/\sqrt{1+\alpha^2}$, $\sigma_{\mathrm{SN}} = \sqrt{1 - 2\delta^2/\pi}$, $\mu_{\mathrm{SN}} = \delta\sqrt{2/\pi}$.
- In `LSTcentralLimitTheorem` and `LSTstandardError`, the Normal overlay on the sampling-distribution count histogram scales $\phi(x; \bar{\bar{x}}, s_{\bar{x}}) \cdot \Delta_{\mathrm{bin}} \cdot k$. `LSTstandardError` fixes the sampling-distribution x-axis to the parent scale $[\mu - 3.5\sigma_{\mathrm{pop}}, \mu + 3.5\sigma_{\mathrm{pop}}]$ to visually demonstrate the $1/\sqrt{n}$ shrinkage of spread relative to the parent distribution.

---

### 1.3 Normal & Binomial Distribution Explorers (`LSTnormDist`, `LSTbinomDist` — `distributions.py`)

#### Theoretical Distributions & Analytic MLEs — Eq. `(2)`

- **`LSTnormDist`:** Supports four Normal scale parameterizations (`sigma2`: $\sigma = \sqrt{\sigma^2}$, `sigma`: $\sigma$, `tau`: $\sigma = \tau^{-1/2}$, `kappa`: $\sigma = \kappa^{-1}$). For observed data $x_1, \dots, x_n$, `_step_normal_mle` computes exact $\hat{\mu} = \bar{x}$ with Student $t_{n-1}$ CI and exact $\hat{\sigma}^2$ (uncorrected $\frac{n-1}{n}s^2$ or Bessel-corrected $s^2$ when `biasCorrected = True`) with exact $\chi^2_{n-1}$ CI endpoints and analytical SEs (identical to `LDgaussianunivariate` in `DistributionsContinuous.md`). Six normality GoF tests (`_step_normal_fit_tests`) dispatch to `scipy.stats.kstest` (`exact` if $n < 100$ without ties else `asymp`) and `jasp_stats` (`cvm_norm_test`, `ad_norm_test`, `lilliefors_test`, `shapiro_wilk_safe`, `shapiro_francia`).
- **`LSTbinomDist`:** Models $P(X = x; n, p) = \binom{n}{x} p^x (1 - p)^{n-x}$ on $x \in \lbrace 0, \dots, n \rbrace$ with $E[X] = np$ and $\mathrm{Var}(X) = np(1-p)$. For $m$ observed integer counts $x_1, \dots, x_m \in \lbrace 0, \dots, n \rbrace$ with fixed trial count $n = \text{size}$ (`_step_binomial_mle`, `_step_binomial_chi_square`):

```math
\hat{p} = \frac{\sum_{i=1}^m x_i}{m n}, \qquad
\widehat{\mathrm{SE}}(\hat{p}) = \sqrt{\frac{\hat{p}(1 - \hat{p})}{m n}}, \qquad
\mathrm{CI}_{1-\alpha}(p) = \hat{p} \pm z_{1-\alpha/2}\,\widehat{\mathrm{SE}}(\hat{p}), \qquad
X^2 = \sum_{c=1}^C \frac{(O_c - E_c)^2}{E_c} \sim \chi^2_{C - 1},
\tag{2}
```

where $E_c = m \cdot P_{\hat{p}}(X = k_c) / \sum_{j=1}^C P_{\hat{p}}(X = k_j)$ over the $C \ge 2$ observed distinct count values.

---

### 1.4 Confidence Intervals Simulation & Bayesian Coverage Convergence (`LSTconfidenceIntervals` — `inference.py`)

Simulates $R = \text{nReps}$ independent samples $X_{r, 1}, \dots, X_{r, n} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ ($n \ge 2$, $\sigma > 0$) and computes each repetition's $(1 - \alpha)$ Student $t$ confidence interval and cumulative coverage trajectory (`_simulate_ci_draws_impl`, `_summarize_ci_draws`, `_step_convergence_hpd`):

```math
\begin{aligned}
\mathrm{CI}_r &= \left[\bar{x}_r - t_{1-\alpha/2,\, n-1}\frac{s_r}{\sqrt{n}},\; \bar{x}_r + t_{1-\alpha/2,\, n-1}\frac{s_r}{\sqrt{n}}\right], \qquad
I_r = \mathbf{1}\bigl[\mathrm{LL}_r < \mu < \mathrm{UL}_r\bigr], \\[6pt]
\hat{p}_{\mathrm{cov}}(m) &= \frac{K_m}{m} = \frac{1}{m}\sum_{r=1}^m I_r, \qquad
p_{\mathrm{cov}} \mid K_m, m \sim \mathrm{Beta}\bigl(K_m + 1,\; m - K_m + 1\bigr),
\end{aligned}
\tag{3}
```

with exact unimodal 95% Highest Posterior Density (HPD) intervals on the Beta posterior computed via `_common.py :: beta_hpd` (minimizing $F_{\mathrm{Beta}}^{-1}(u + 0.95) - F_{\mathrm{Beta}}^{-1}(u)$ via `scipy.optimize.minimize_scalar`, `xatol = 1e-8`, subsampled to 400 evenly spaced points when $R > 400$). If an empirical dataset `variable` is supplied, also computes its observed $t$ CI via `jasp_stats.t_ci` and emits a selectable raincloud plot.

---

### 1.5 P Values & Sampling Under $H_0$ / $H_a$ (`pValues` — `inference.py`)

Models a test statistic $T$ whose null distribution is either $F_0 = \mathcal{N}(0, 1)$ (`distribution = "normal"`) or central Student $t_\nu$ (`distribution = "tDistribution"`, $\nu = \text{tDf} > 0$), and whose alternative distribution is $\mathcal{N}(\mu_a, 1)$ (`normalMean`) or noncentral $t(\nu, \kappa)$ (`tNcp`):

```math
p(t) =
\begin{cases}
2 F_0(-\lvert t \rvert), & \text{twoSided}, \\
1 - F_0(t), & \text{greater}, \\
F_0(t), & \text{less},
\end{cases}
\qquad
t_{\mathrm{obs}}(p) =
\begin{cases}
F_0^{-1}(1 - p/2), & \text{twoSided}, \\
F_0^{-1}(1 - p), & \text{greater}, \\
F_0^{-1}(p), & \text{less}.
\end{cases}
\tag{4}
```

Simulations draw $M$ independent study statistics under $H_0$ (`nullHypothesisStudiesToSimulate`) or $H_a$ (`alternativeHypothesisStudiesToSimulate`), map each statistic to its $p$ value via Eq. `(4)`, and count significance (`p <= alpha`) to illustrate Uniform$(0, 1)$ null $p$ values, Type I error rate ($\approx \alpha$), and statistical power ($P_{H_a}(p \le \alpha)$).

---

### 1.6 Effect Sizes Demonstration & Simulation (`LSeffectSizes` — `effect_sizes.py`)

Supports three exact effect-size families (`effectSize` $\in \lbrace \text{"delta"}, \text{"rho"}, \text{"phi"} \rbrace$), each with optional simulation (`simulateData = True`, sample size $n \ge 2$) and 95% CIs:

#### 1. Cohen's $\delta$ (`effectSize = "delta"`) — Eq. `(5)`

Given control $\mathcal{N}(\mu_c, \sigma^2)$ and experimental $\mathcal{N}(\mu_e, \sigma^2)$ with $\delta = (\mu_e - \mu_c)/\sigma$ (or $\mu_e = \mu_c + \delta\sigma$ when `inputPopulation = False`):

```math
\begin{aligned}
U_3 &= \Phi(\delta), \qquad
\mathrm{OVL} = 2\Phi\!\left(-\frac{\lvert\delta\rvert}{2}\right), \qquad
P(\text{superiority}) = \Phi\!\left(\frac{\delta}{\sqrt{2}}\right), \\[6pt]
\mathrm{NNT} &= \bigl[\Phi(\delta + \Phi^{-1}(r_0)) - r_0\bigr]^{-1} \quad (\delta \ge 0,\; 0 < r_0 < 1;\; +\infty \text{ otherwise}), \\[6pt]
\hat{d} &= \frac{\bar{x}_e - \bar{x}_c}{\sqrt{(s_c^2 + s_e^2)/2}}, \qquad
t = \frac{\hat{d}}{\sqrt{2/n}}, \qquad
\mathrm{df} = 2n - 2,
\end{aligned}
\tag{5}
```

where the simulated 95% CI $[\hat{d}_L, \hat{d}_U]$ uses exact noncentral $t$ inversion (`jasp_stats.noncentral_t_ci_for_d`), and derived 95% CIs for $U_3$, Overlap (upper bound clamped to $1.0$ if $0 \in [\hat{d}_L, \hat{d}_U]$), Probability of Superiority, and NNT (order-reversed endpoints $[\mathrm{NNT}(\hat{d}_U), \mathrm{NNT}(\hat{d}_L)]$) transform $[\hat{d}_L, \hat{d}_U]$ monotonically.

#### 2. Pearson's $\rho$ (`effectSize = "rho"`) — Eq. `(6)`

Simulates $n$ draws from $\mathcal{N}_2\bigl((\mu_1, \mu_2)^\top, \Sigma(\sigma_1, \sigma_2, \rho)\bigr)$, computes $r = \mathrm{cor}(X_1, X_2)$ (`safe_corrcoef_pair`) and its 95% Fisher $z$ CI $[r_L, r_U]$ via `jasp_stats.correlation_ci`, and derives shared variance $R^2 = r^2$ with CI $[0, \max(r_L^2, r_U^2)]$ if $0 \in [r_L, r_U]$ else $[\min(r_L^2, r_U^2), \max(r_L^2, r_U^2)]$.

#### 3. Contingency Coefficient $\phi$ (`effectSize = "phi"`) — Eq. `(7)`

For $2 \times 2$ joint probabilities $(a, b, c, d) = \bigl(P(X=1, Y=1), P(X=1, Y=0), P(X=0, Y=1), P(X=0, Y=0)\bigr)$ constructed either by normalizing user joint cells (`inputPopulation = True`) or from $(\phi, p_X, p_Y)$ via $a = \phi\sqrt{p_X p_Y(1-p_X)(1-p_Y)} + p_X p_Y$, $b = p_X - a$, $c = p_Y - a$, $d = 1 - a - b - c$:

```math
\begin{aligned}
\phi &= \frac{ad - bc}{\sqrt{(a+b)(c+d)(a+c)(b+d)}}, \qquad
\mathrm{OR} = \frac{ad}{bc}, \qquad
\mathrm{RR} = \frac{a/(a+b)}{c/(c+d)}, \qquad
\mathrm{RD} = \frac{a}{a+b} - \frac{c}{c+d}, \\[6pt]
\text{Simulated } \mathrm{CI}: &\quad
\hat{\phi} \pm z_{0.975}\,\mathrm{SE}_\phi \text{ (phi\_ci, clamped to } [-1, 1]\text{)}, \qquad
\widehat{\mathrm{OR}}, \widehat{\mathrm{RR}}, \widehat{\mathrm{RD}} \text{ via metafor::escalc (+0.5 iff } \min(c_a, c_b, c_c, c_d) = 0\text{)}.
\end{aligned}
\tag{7}
```

Simulated multinomial counts $(c_a, c_b, c_c, c_d) \sim \mathrm{Multinomial}(n, (a, b, c, d))$ yield Wald 95% CIs for $\hat{p}_X, \hat{p}_Y$, Bishop–Fienberg–Holland asymptotic 95% CI for $\hat{\phi}$ (`_common.py :: phi_ci`), log-normal 95% CIs for OR and RR, and binomial-variance Wald 95% CI for RD.

---

### 1.7 Statistical Test Decision Tree (`LSTdecisionTree` — `decision_tree.py`)

`LSTdecisionTree` is a deterministic 6-question branching classifier (not an ROC classifier!) mapping design inputs `(nOutcomeVariables, typeOutcomeVariables, nPredictor, typePredictor, nCatPredictor, repCatPredictor)` plus `parametricTest` (`"parametric"` vs. `"nonparametric"`) onto **18 canonical statistical-test decision paths** (`_DECISION_PATHS`) covering correlation/regression, dependent & independent $t$ tests, one-way/factorial/mixed ANOVA & ANCOVA, logistic regression, chi-square, loglinear analysis, MANOVA, and MANCOVA, together with exact non-parametric/robust alternatives and JASP menu locations.

---

## 2. QML Option Mapping & Defaults

All Pydantic models support QML radio-button flattening via `_common.py :: promote_radio_names` (accepting either `{groupKey: "radioName"}` or `{radioName: True}`).

| Analysis ID | Key QML Options & Defaults |
|---|---|
| `LSTdescriptives` | `lstDescDataType = "dataSequence"` (`"dataRandom"`, `"dataVariable"`), `lstDescSampleN = 100`, `lstDescSampleSeed = 123`, `lstDescSampleDistType = "lstSampleDistDiscrete"`, `LSdescDiscreteDistributions = "binomialDist"`, `LSdescContinuousDistributions = "skewedNormal"`, `LSdescStatistics = "none"` (`LSdescMean`/`Median`/`Mode`/`MMM`/`Range`/`QR`/`SD`), `LSdescExplanation = False`, `LSdescHistBar = False`, `LSdescHistCountOrDens = "LSdescHistCount"`, `LSdescHistBarRugs = True`, `descBinWidthType = "sturges"`, `descNumberOfBins = 30`, `LSdescDotPlot = True`, `LSdescDotPlotRugs = True`. |
| `LSTcentralLimitTheorem`, `LSTstandardError` | `cltParentDistribution = "normal"` (`"uniform"`, `"skewed"`), `cltMean = 0.0`, `cltStdDev = 1.0`, `cltRange = 1.0`, `cltSkewDirection = "left"`, `cltSkewIntensity = "low"`, `cltSampleSize = 30`, `cltSampleAmount = 100`, `cltSampleSeed = 1`, `parentShow = samplesShow = samplingDistShow = samplingDistShowNormal = True`, `samplesShowRugs = samplingDistShowRugs = True`, `cltSampleShowType = "first"`, `cltFirstOrLastSamples = 7`, `cltBinWidthType = "sturges"`, `cltNumberOfBins = 30`. |
| `LSTsampleVariability` | `svParentSizeType = "svParentInfinite"` (`"svParentFinite"`), `svParentSize = 100`, `cltParentDistribution = "normal"` (`"uniform"`, `"skewed"`, `"binomial"`), `binomProb = 0.5`, `cltSampleSize = 10`, `cltSampleAmount = 10`, `cltSampleSeed = 1`, `svSampleShowType = "first"`, `svFirstOrLastSamples = 7`. |
| `LSTnormDist` | `parametrization = "sigma2"`, `mu = 0.0`, `varValue = 1.0`, `plotPDF = True`, `plotCDF = plotQF = False`, `minX = -3.0`, `maxX = 3.0`, `highlightType = "minmax"`, `min = 0.0`, `max = 1.0`, `newVariableName = ""`, `sampleSize = 100`, `variable = ""`, `summary = True`, `moments = False`, `momentsUpTo = 2`, `methodMLE = False`, `biasCorrected = False`, `ciIntervalInterval = 0.95`, GoF toggles all `False`, `seed = 1`. |
| `LSTbinomDist` | `prob = 0.5`, `size = 10`, `plotPMF = True`, `plotCMF = False`, `minX = 0.0`, `maxX = 10.0`, `min = 0`, `max = 10`, `newVariableName = ""`, `sampleSize = 100`, `variable = ""`, `summary = True`, `methodMLE = False`, `chiSquare = False`, `seed = 1`. |
| `LSTconfidenceIntervals` | `mu = 0.0`, `sigma = 1.0`, `n = 10`, `confidenceIntervalInterval = 0.95`, `nReps = 100`, `dataPlotShowN = 3`, `treePlot = True`, `tableTreePlot = False`, `fixAxisTreePlot = False` (`[-2, 2]`), `dataPlot = False`, `ciSampleShowType = "first"` (`7`), `convergencePlot = False`, `convergenceZoomIn = False` (`margin = 0.2`), `setSeed = False`, `seed = 1`, `variable = ""`. |
| `pValues` | `distribution = "normal"` (`"tDistribution"`, `tDf = 30.0`), `alpha = 0.05`, `alternative = "twoSided"` (`"greater"`, `"less"`), `plotTheoretical = True`, `testStatisticSpecificationType = "testStatistic"` (`1.0`; or `"pValue"` `0.3`), `nullHypothesisStudiesToSimulate = 1`, `alternativeHypothesisStudiesToSimulate = 1`, `normalMean = 0.0`, `tNcp = 0.0`, simulation plot/table toggles all `False`, `seed = 1`. |
| `LSeffectSizes` | `effectSize = "delta"` (`"rho"`, `"phi"`), `effectSizeValueDelta = 0.5`, `muC = muE = 0.0`, `sigma = 1.0`; `effectSizeValueRho = 0.5`, `sigma1 = sigma2 = 1.0`; `effectSizeValuePhi = 0.5`, `pX = pY = 0.5`, `pX1Y1..pX0Y0 = 0.25`; `simulateData = False`, `simulateDataN = 100`, `eventRate = 0.5`, `inputPopulation = False`, `setSeed = False`, `seed = 1`, auxiliary stat & plot toggles all `False`. |
| `LSTdecisionTree` | `nOutcomeVariables = "nOutcomeOne"`, `typeOutcomeVariables = "typeOutcomeCont"`, `nPredictor = "onePredictor"`, `typePredictor = "typePredictorCat"`, `nCatPredictor = "nCatPredictorTwo"`, `repCatPredictor = "noRepCatPredictor"`, `parametricTest = "parametric"`, `displayFullTree = True`. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Column Projection & D11 Decoding (`_common.py :: extract_numeric_column, display_label`):** All variable-accepting analyses (`LSTdescriptives`, `LSTnormDist`, `LSTbinomDist`, `LSTconfidenceIntervals`) project strictly via `data.select([col])`, decode labels via `sub.display_name(col)`, filter to finite numeric observations, and track `__row_id` for interactive dotplot, raincloud, Q-Q, and P-P tooltips.
2. **Input Guardrails:**
   - `LSTdescriptives`: empty or non-numeric sequence tokens emit warning/info callouts; `LSdescSD` on zero-variance data emits `"No variance: All values are equal."` and stops before plotting.
   - `LSTsampleVariability`: finite populations enforce `cltSampleSize * cltSampleAmount <= svParentSize` (`finite_population_too_small` warning).
   - `LSTnormDist` / `LSTbinomDist`: enforce $\text{varValue} > 0$, non-zero variance and $n \ge 2$ for variable mode, and integer counts in $[0, \text{size}]$ for `LSTbinomDist`.
   - `LSTconfidenceIntervals`: enforces $\sigma > 0$ (`invalid_sigma`) and `fixAxisLower < fixAxisUpper` (`invalid_axis_bounds`).
   - `LSeffectSizes`: enforces `simulateDataN >= 2` when simulating; in `"phi"` mode rejects negative implied cell probabilities or degenerate zero/one marginals (`invalid_phi`).
   - `LSTdecisionTree`: emits `no_match` warning for unsupported option combinations (e.g., multiple categorical outcomes, multiple outcomes with continuous-only predictor, or repeated measures on a categorical outcome).
3. **Content-Addressed `@jasp.step` Caching Boundaries:**
   - `cache="always"` simulation steps: `_step_sample_desc_random` (passes `None` for inactive distribution parameters so editing unused parameters hits CAS), `_step_generate_and_sample` (same inactive-param nulling + `jasp.check_cancelled()`), `_step_pv_simulate_draws` (separates raw draws from `alpha`/`alternative` p-value summarization so changing $\alpha$ or tail direction reuses cached draws!), `_step_simulate_confidence_intervals` (invoked when `setSeed = True`; uncached `_simulate_ci_draws_impl` with `eff_seed = 1` when `setSeed = False`, separating draws from `confidenceIntervalInterval` summarization!), and `_step_simulate_{delta, rho, phi}` (similarly cached when `setSeed = True`).
   - `cache="auto"` analytical steps: `_step_compute_desc_stats`, `_step_sample_summary_and_moments`, `_step_normal_mle`, `_step_normal_fit_tests`, `_step_binomial_mle`, `_step_binomial_chi_square`, and `_step_convergence_hpd`.

---

## 4. Output Tables, Plots & Footnotes

- **`LSTdescriptives`:** `descriptives_table` (12 columns: `n` through `max`), optional discrete `Barplot` or continuous count/density `Histogram` (with rug capped at 2,000), optional `Dotplot` (stacked bins with `_row_id` tooltips), dashed overlay rules for the chosen statistic (`LSdescStatistics`), and optional `explanation_text`.
- **`LSTcentralLimitTheorem` / `LSTstandardError` / `LSTsampleVariability`:** `sampling_summary` (theoretical vs. empirical mean and SE with parent footnote) or `sample_variability_summary` (per-sample `n`, `Mean`, `Std. Dev.`, and `Prop (Category 1)` for binomial); `Parent Distribution` plot (with $\pm 1\sigma$ bar in `LSTstandardError` and finite-population stacked dotplot in `LSTsampleVariability`), multi-panel `Samples` grid (capped at 12 panels for infinite, 8 for finite without-replacement tracking `Current Sample` vs. `Already Sampled`), and `Sampling Distribution of the Mean` histogram with optional Normal curve overlay.
- **`LSTnormDist` / `LSTbinomDist`:** Optional `intro_text`, `pars_support_moments`, `formulas_text`; theoretical PDF/CDF/QF or PMF/CMF plots with probability shading/density highlights; optional simulated output column (`output_column`) or workspace dataset (`output_dataset(..., commit="manual")`); empirical `Descriptives`, `Observed Moments`, `Histogram`/`Bar Plot`, `ECDF`, `Estimated Parameters` (Bessel footnote for Normal; fixed sample-size $n$ and delta-method footnotes for Binomial), `Fit Statistics` (small-sample Braun $n \le 7$ and Shapiro $n > 5000$ / too-few footnotes), and fitted PDF/PMF, Q-Q (Fox 2016 CI), CDF, and P-P (Beta CI) plots.
- **`LSTconfidenceIntervals`:** Optional `empirical_ci_table` + selectable raincloud (`variable` mode); `results_table` (`Repetitions, μ, σ, n, Coverage, Coverage %`); `Confidence Interval Tree Plot` (colored `Contains μ` vs. `Misses μ` with dashed $\mu$ rule), optional `Confidence Interval Table`, `Data Distribution Plots` (raincloud capped at 6 repetitions), and `Convergence Plot` (cumulative coverage curve + 95% Beta HPD ribbon + dashed target level).
- **`pValues`:** `theoretical_summary` (`Distribution, Alternative, α, Critical Value(s), Test Statistic, p`), `Theoretical Distribution Under H₀` with shaded critical and $p$ value regions, and separate $H_0$ / $H_a$ `Frequency Table`, `Observed Test Statistics` density histogram (with optional null/alternative overlays), and `Observed P Values` density histogram (20 bins on $[0, 1]$, significant/non-significant rug ticks, optional Uniform$(0, 1)$ dashed line and vertical $\alpha$ rule).
- **`LSeffectSizes`:** `Statistics Summary` (`Statistic, Population, (Simulation, 95% CI Lower, Upper)` plus NNT event-rate footnote; `Frequencies` $2 \times 2$ table in `phi` mode); `Population` / `Simulation` / `Combined` plots (normal densities + histogram + optional raincloud for `delta`; 36 $\times$ 36 bivariate normal heatmap + scatter + regression lines for `rho`; four-fold square or mosaic rectangles with optional proportion labels for `phi`) and optional `Explanatory Text`.
- **`LSTdecisionTree`:** `recommended_test` markdown callout, `decision_summary` table (`Decision Path, Parametric Test, Non-parametric Alternative, Recommended Choice, JASP Analysis`), and full 18-path horizontal Vega-Lite tree diagram highlighting the selected path (`displayFullTree = True`).

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Topic | `jasp-learn-stats` (Python NG) | `jaspLearnStats` R Module & CRAN Packages |
|---|---|---|
| **RNG Stream & Stateful Simulation Buttons** | Deterministic `numpy.random.default_rng` seeds; in `pValues`, toggling `nullHypothesisSimulate` / `nullHypothesisReset` offsets the seed deterministically (`+10_000` / `+20_000`) rather than accumulating mutable server-side study buffers across button clicks | `jaspLearnStats` uses R's Mersenne-Twister RNG and accumulates simulated studies in `.jasp` state objects across repeated `Simulate` clicks until `Reset` |
| **Confidence Interval Coverage HPD Band** | Computes exact unimodal Beta$(k+1, m-k+1)$ 95% HPD intervals analytically via `scipy.optimize.minimize_scalar` (`beta_hpd`) | `jaspLearnStats` uses `HDInterval::hdi(qbeta, ...)` which agrees to $\sim 10^{-7}$ |
| **Bivariate Normal Density Plot (`LSeffectSizes` $\rho$)** | Renders a $36 \times 36$ binned density heatmap (`mark_rect`) with optional regression line and overlaid scatter points | `jaspLearnStats` renders smooth `ggplot2::geom_contour_filled` / elliptical density contours |
| **Unseeded Simulation Caching (`LSTconfidenceIntervals`, `LSeffectSizes`)** | When `setSeed = False`, bypasses `@jasp.step` cache and runs with deterministic fallback `eff_seed = 1` for reproducible testing | `jaspLearnStats` draws unseeded R random streams when `setSeed = FALSE` |
| **Simulated Data Without Active Dataset (`LSTnormDist`, `LSTbinomDist`)** | Emits a new workspace dataset via `report.output_dataset(..., commit="manual")` when no active dataset rows exist | `jaspLearnStats` requires an active dataset to write a simulated column |
| **Plotting Engine** | Theme-free Altair / Vega-Lite v6 specs (with interactive tooltips and `_row_id` selection where applicable) | Static `ggplot2` / `jaspGraphs` plots |
