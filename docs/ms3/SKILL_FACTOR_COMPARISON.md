# Point-Estimate MAP vs. Variational EM for Job-Skill Factor Modeling

## Summary Conclusion

**On 232 postings, neither factor model clearly beats a simple co-occurrence baseline. This is a negative result.**

Under the same Bernoulli logistic observation model, identical 232-posting deduplicated dataset, identical employer-grouped splits, identical 26-skill training vocabulary, and identical 16-configuration tuning budgets ($K \in \{2, 4, 8, 16\} \times \lambda_W \in \{0.3, 2.0, 10.0, 40.0\}$):

1. **Primary held-out test split (35 unseen postings, 17 unseen employers, 1,365 masked entries):** Point-Estimate MAP achieves lower masked-entry log loss (`0.2233` vs. `0.2277` nats; paired difference `VEM - MAP = +0.0044`, 95% employer-bootstrap CI `[-0.0010, +0.0096]`), while Variational EM has slightly higher Recall@3 (`0.7772` vs. `0.7583`; paired difference `+0.0188`, 95% CI `[-0.0387, +0.1310]`). Variational EM requires **10.9x** longer training time, **12.3x** higher per-posting prediction latency, and **3.7x** higher peak training memory on the local reference benchmark (and comparable ratios on Vertex AI `n1-standard-4` CPU workers).
2. **Multi-seed 5-fold employer-grouped cross-validation (3 seeds $\times$ 5 folds, all 232 postings across 117 employers):** Variational EM lowers mean masked-entry log loss by `-0.0071` nats (`0.2417` vs. `0.2487`; 95% employer-bootstrap CI `[-0.0165, +0.0008]`, crossing zero) and trails Point-Estimate MAP on Recall@3 by `-0.0043` (`0.6788` vs. `0.6831`; 95% CI `[-0.0195, +0.0099]`), at **16.5x** training time, **17.6x** prediction latency, and **19.6x** peak training memory.
3. **Comparison with baselines:** Both factor models outperform the marginal Frequency baseline (`0.2603` single-split / `0.2784` CV log loss) and improve on the tempered Co-occurrence baseline on the single split (`0.2345` log loss), but the point-estimate model only matches it in cross-validation (`0.2487` vs. `0.2489`) while producing higher Recall@3 (`0.7583`–`0.7772` vs. `0.7081` single-split).

Because the 95% confidence intervals between Variational EM and Point-Estimate MAP overlap zero on both metrics while Variational EM adds an order-of-magnitude latency and memory overhead, the deployed `SkillPredictorBundle` sets `point_estimate` as `primary_method` and retains `variational_em`, `cooccurrence`, and `frequency` for side-by-side API inspection.

**How to read this:**

- In cross-validation the point-estimate model and the co-occurrence baseline have the same log loss
  (`0.2487` vs. `0.2489`). The baseline needs no training.
- Variational EM is lower (`0.2417`), about 3% below the baseline. Its difference from the point-estimate
  model has an interval that includes zero.
- The cost ratios below are large, but the absolute costs are small: a fit takes under two seconds and a
  prediction takes a few milliseconds. Cost is not the deciding factor; the lack of a clear accuracy gain is.
- The deployed bundle keeps `point_estimate` as its default method and serves all four methods.

> **Scope note:** Skill prediction is exposed strictly as an isolated experimental API (`/experimental/skill-predictions`). Existing résumé extraction, candidate retrieval, requirement matching, line-classifier models, and résumé-ranking behavior remain completely unchanged. This experiment evaluates held-out job-skill completion and does **not** establish improved résumé matching.

---

## 1. Shared Observation Model and Fitting Objectives

Let $X \in \{1, 0, -1\}^{N \times D}$ denote the ternary job-by-skill matrix over $N$ postings and $D$ canonical skills:

- `1` (`observed-present`): the skill is explicitly observed in the posting.
- `0` (`observed-absent`): the posting has been inspected for this skill and the skill is absent.
- `-1` (`unknown`): the skill entry is masked or unobserved and must be excluded from likelihood terms.

Define the visibility indicator $M_{ij} = \mathbb{I}[X_{ij} \in \{0, 1\}]$ and visible index set $V_i = \{j \in \{1,\dots,D\} : M_{ij} = 1\}$. Both factor models share the same Bernoulli logistic observation model conditioned on a latent job-factor vector $z_i \in \mathbb{R}^K$, skill loading matrix $W = [w_1,\dots,w_D]^\top \in \mathbb{R}^{D \times K}$, and skill intercepts $b \in \mathbb{R}^D$:

$$P(X_{ij} = 1 \mid z_i, W, b) = \sigma(\eta_{ij}), \qquad \eta_{ij} = w_j^\top z_i + b_j, \qquad \sigma(\eta) = \frac{1}{1 + e^{-\eta}}$$

Both models place the same isotropic Gaussian prior $p(z_i) = \mathcal{N}(z_i; 0, I_K)$ on job factors and the same L2 penalty $\frac{\lambda_W}{2}\|W\|_F^2$ on skill loadings (intercepts $b_j$ are unpenalized and initialized to empirical training log-odds). Because their training objectives differ (joint penalized log-posterior vs. penalized variational lower bound), raw training losses are not comparable; all model selection and evaluation use held-out masked-entry prediction metrics.

### 1.1 Point-Estimate Fitting (Joint MAP with Gradient Optimization)

Point-estimate fitting (`PointEstimateFactorModel` in `src/skill-factor/skill_factor/models.py`) jointly minimizes the negative log joint posterior over $(Z, W, b)$ via L-BFGS-B with analytic gradients:

$$\mathcal{L}_{\text{MAP}}(Z, W, b) = \sum_{i=1}^N \sum_{j \in V_i} \left[\log(1 + e^{\eta_{ij}}) - X_{ij}\eta_{ij}\right] + \frac{1}{2}\sum_{i=1}^N \|z_i\|_2^2 + \frac{\lambda_W}{2}\|W\|_F^2$$

- **Why loading regularization $\lambda_W$ matters in joint MAP:** Because $\eta_{ij} = w_j^\top z_i + b_j$ is bilinear, scaling $Z \leftarrow Z/c$ and $W \leftarrow cW$ leaves all logits unchanged while trading $\frac{1}{2c^2}\|Z\|_F^2$ against $\frac{\lambda_W c^2}{2}\|W\|_F^2$. When $\lambda_W \ll N/D$, joint MAP shrinks $Z$ and inflates $\|W\|_F$, causing overconfident logits on unseen postings. Searching a log-spaced grid $\lambda_W \in \{0.3, 2.0, 10.0, 40.0\}$ covers the balanced regime $\lambda_W \approx N_{\text{train}}/D \approx 162/26 \approx 6.2$ and prevents artificial miscalibration.
- **Unseen-posting inference (frozen $W, b$):** Given only visible entries $V_*$ of a new posting $x_*$, the negative log-posterior in $z_* \in \mathbb{R}^K$,
  $$f(z_*) = \sum_{j \in V_*} \left[\log(1 + e^{w_j^\top z_* + b_j}) - x_{*j}(w_j^\top z_* + b_j)\right] + \frac{1}{2}\|z_*\|_2^2,$$
  is strictly convex with positive-definite Hessian $H(z_*) = I_K + \sum_{j \in V_*} p_j(1 - p_j) w_j w_j^\top \succeq I_K$. We solve $\nabla f(\hat{z}_*) = 0$ via damped Newton-Raphson in $O(|V_*| K^2 + K^3)$ per step and output plug-in probabilities $\hat{p}_{*j} = \sigma(w_j^\top \hat{z}_* + b_j)$.

### 1.2 Variational EM (Approximate Gaussian Posterior Inference)

Variational EM (`VariationalEMFactorModel` in `src/skill-factor/skill_factor/models.py`) approximates the intractable posterior $p(z_i \mid x_{i,V_i}, W, b)$ with a full-covariance Gaussian $q_i(z_i) = \mathcal{N}(\mu_i, \Sigma_i)$ and lower-bounds each logistic factor using the Jaakkola–Jordan local variational bound with auxiliary scale parameters $\xi_{ij} > 0$:

$$\log \sigma(y_{ij}\eta_{ij}) \ge \frac{y_{ij}\eta_{ij}}{2} - \log 2 + \lambda(\xi_{ij})\left(\xi_{ij}^2 - \eta_{ij}^2\right) - \frac{\xi_{ij}}{2} + \log(1 + e^{-\xi_{ij}})^{-1}\text{-equivalent}, \qquad \lambda(\xi) = \frac{\tanh(\xi/2)}{4\xi}$$

where $y_{ij} = 2X_{ij} - 1 \in \{-1, +1\}$ and specifically:

$$\log \sigma(y_{ij}\eta_{ij}) \ge \log \sigma(\xi_{ij}) + \frac{y_{ij}\eta_{ij} - \xi_{ij}}{2} - \lambda(\xi_{ij})\left(\eta_{ij}^2 - \xi_{ij}^2\right)$$

Taking the expectation under $q_i(z_i) = \mathcal{N}(\mu_i, \Sigma_i)$ with $\mathbb{E}_{q_i}[\eta_{ij}^2] = (w_j^\top \mu_i + b_j)^2 + w_j^\top \Sigma_i w_j$ yields a monotonic penalized Evidence Lower Bound (ELBO) maximized via alternating updates:

1. **Variational E-step (closed-form posterior & $\xi$ updates over visible entries $V_i$):**
   $$\Sigma_i = \left(I_K + 2\sum_{j \in V_i} \lambda(\xi_{ij}) w_j w_j^\top\right)^{-1}, \qquad \mu_i = \Sigma_i \sum_{j \in V_i} \left(X_{ij} - \frac{1}{2} - 2\lambda(\xi_{ij}) b_j\right) w_j$$
   $$\xi_{ij} = \sqrt{(w_j^\top \mu_i + b_j)^2 + w_j^\top \Sigma_i w_j}$$
2. **Gradient M-step (L-BFGS-B over $(W, b)$):** Maximizes the expected quadratic lower bound minus $\frac{\lambda_W}{2}\|W\|_F^2$, followed by a finalizing $\xi$ tightening update so the penalized ELBO is non-decreasing at every outer iteration (verified by `test_variational_em_penalized_elbo_is_monotonic`). Note the expected quadratic term $-\sum_i \lambda(\xi_{ij}) w_j^\top \Sigma_i w_j$ automatically penalizes large loadings along uncertain latent directions.
3. **Unseen-posting inference (frozen $W, b$):** Runs the E-step using only visible entries $V_*$ (`observed-present` and `observed-absent`) to infer $q_*(z_*) = \mathcal{N}(\mu_*, \Sigma_*)$. For any target skill $j$, the logit $\eta_{*j} = w_j^\top z_* + b_j$ is Gaussian with mean $m_{*j} = w_j^\top \mu_* + b_j$ and variance $s_{*j}^2 = w_j^\top \Sigma_* w_j$, and its predictive probability is integrated via 15-node Gauss-Hermite quadrature:
   $$\hat{p}_{*j} = \int_{-\infty}^{\infty} \sigma(m_{*j} + s_{*j} u)\,\phi(u)\,du$$

### 1.3 Retained Baselines

- **Frequency baseline (`FrequencyBaseline`):** Laplace-smoothed marginal empirical probability $\hat{p}_j = \frac{c_j + \alpha}{n_j + 2\alpha}$, tuned over $\alpha \in \{0.25, 0.5, 1.0, 2.0, 4.0, 8.0\}$. Ignores per-posting context.
- **Co-occurrence baseline (`CooccurrenceBaseline`):** Shifts base log-odds $\log\frac{\hat{p}_j}{1 - \hat{p}_j}$ by shrinkage-smoothed pairwise log-odds lifts from both `observed-present` skills ($k \in V_*^+$) and `observed-absent` skills ($k \in V_*^-$), normalized by $\sqrt{\max(1, |V_*^+|)}$ and $\sqrt{\max(1, |V_*^-|)}$, tuned over a $4 \times 4 = 16$ grid ($\tau \in \{2, 5, 10, 20\} \times w_{\text{neg}} \in \{0.0, 0.25, 0.5, 1.0\}$).

---

## 2. Dataset, Deduplication, and Evaluation Protocol

All experiments read the committed CareerGraph October snapshot with verified SHA-256 digests (`split_metadata.json`):

| Input File | SHA-256 | Role |
|---|---|---|
| `data/jobs/job.json` | `8ab09beb1a0610396d5b70dc7850f8f53e4903d9f742be3d583b1feccd229ac2` | 239 raw postings (`content_hash`, employer, raw JD text) |
| `data/processed/jd_requirements.jsonl` | `f04fee8e0330e1108cca590e471c61708ae043c78925ff98a5e2d47ec4a1aeb2` | Extracted requirement skill mentions per job |
| `data/aliases.json` | `8afd8bd5eefeda6eed8dd6db0a0fdfaa8ffbab034d771dc2cc5900675e42e5b9` | Canonical skill alias dictionary |

Exact digest from `split_metadata.json`:
- `data/processed/jd_requirements.jsonl`: `f04fee8e0330e1108cca590e471c61708ae043c78925ff98a5e2d47ec4a1aeb2`
- Prepared dataset SHA-256 (`seed=7810`, full mode): `de923ef30f32a0433984284af5e52f10d5beb1a194d21a0e65ae6e14b946cab9`

### Protocol Safeguards (`src/skill-factor/skill_factor/data.py`)

1. **Exact `content_hash` deduplication:** Collapses 7 duplicate multi-location postings (`239 -> 232` unique postings across `117` employers) so identical JD text never appears across splits.
2. **Whole-token skill matching:** Canonicalizes `jd_requirements.jsonl` skills and applies case-insensitive whole-token boundary regexes (`(?<![A-Za-z0-9])...(?![A-Za-z0-9])`) to raw JD text so short aliases such as `r` or `c` never match inside unrelated words (`python: 172`, `sql: 142`, `pytorch: 46`).
3. **Employer-grouped splits (zero employer leakage):** All postings from any employer (`company`) are assigned to the same split (`test_employer_grouped_splits_have_zero_leakage`):
   - **Train:** `162` postings across `83` employers.
   - **Validation:** `35` postings across `17` employers (`105` masked instances).
   - **Test:** `35` postings across `17` employers (`105` masked instances).
4. **Training-only vocabulary selection:** Selects skills with $\ge 7$ mentions in the **training split only**, yielding $D = 26$ canonical skills (`python`, `sql`, `pytorch`, `tensorflow`, `spark`, `deep learning`, `aws`, `c++`, `git`, `llm`, `azure`, `tableau`, `causal inference`, `power bi`, `nlp`, `a/b testing`, `hadoop`, `snowflake`, `claude`, `dbt`, `excel`, `pandas`, `scala`, `scikit-learn`, `airflow`, `gcp`). Because $D = 26 > 16$, every candidate dimension $K \in \{2, 4, 8, 16\}$ is strictly sub-full-rank.
5. **Unseen-posting masked evaluation:** For each validation and test posting, 3 deterministic pseudo-random 50% entry masks (`mask_fraction = 0.5`) hide half of the vocabulary (`unknown = -1`) and leave the other half visible (`observed-present = 1` or `observed-absent = 0`), totaling `105` evaluation instances and `1,365` masked entries on test. Global parameters are frozen after training; unseen-posting factors are inferred exclusively from visible entries.
6. **Comparable tuning budgets:** Co-occurrence, Point-Estimate MAP, and Variational EM each evaluate exactly **16 hyperparameter configurations** on the validation masked instances (`n_factors` $\in \{2, 4, 8, 16\} \times$ `reg_loading` $\in \{0.3, 2.0, 10.0, 40.0\}$ for both factor models), selecting the single configuration with lowest validation masked-entry log loss.

### Evaluation Metrics

- **Masked-entry log loss (primary):** Mean binary cross-entropy (in nats) per masked instance, averaged across unseen evaluation instances.
- **Recall@3:** For masked instances with at least one true hidden positive skill (`28` of `35` test postings; `194` of `232` postings in CV), fraction of true hidden skills ranked in the top-3 predicted probabilities among masked skills.
- **Systems cost:** Selected-model wall-clock training time (`perf_counter`), mean and p95 per-posting unseen prediction latency, peak Python heap allocation during training (`tracemalloc`), and serialized JSON checkpoint size.
- **Uncertainty quantification:** 2,000-replicate paired cluster bootstrap resampled by **employer** (`paired_bootstrap_diff` in `src/skill-factor/skill_factor/evaluate.py`).

---

## 3. Empirical Results

### Cloud Execution Provenance (`ap-215`, `us-central1`)

| Execution Target | Run ID | Vertex AI Resource ID | W&B Tracked Run(s) | Status |
|---|---|---|---|---|
| Small-dataset CustomJob validation | `ms3-small-custom-v1` | `projects/37952787183/locations/us-central1/customJobs/820908927624413184` | [`k8tviz5b`](https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3/runs/k8tviz5b) | `JOB_STATE_SUCCEEDED` |
| Small-dataset 3-step Pipeline validation | `ms3-small-pipeline-v1` | `projects/37952787183/locations/us-central1/pipelineJobs/careergraph-skill-factor-pipeline-20261112121129` (`2751268982240575488`) | [`4f0h746g`](https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3/runs/4f0h746g), [`bg8w5vrb`](https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3/runs/bg8w5vrb) | `PIPELINE_STATE_SUCCEEDED` |
| **Full comparison CustomJob (+ 15-fold CV)** | **`ms3-full-custom-v1`** | **`projects/37952787183/locations/us-central1/customJobs/2142152468304232448`** | [**`7x18rjsd`**](https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3/runs/7x18rjsd) | **`JOB_STATE_SUCCEEDED`** |
| **Full 3-step Pipeline (+ 15-fold CV)** | **`ms3-full-pipeline-v1`** | **`projects/37952787183/locations/us-central1/pipelineJobs/careergraph-skill-factor-pipeline-20261112123121` (`2457127631577939968`)** | [**`gqzjux9q`**](https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3/runs/gqzjux9q), [**`g582wyj9`**](https://forge.coreweave.com/wandb/kangpingliu-harvard-university/careergraph-ms3/runs/g582wyj9) | **`PIPELINE_STATE_SUCCEEDED`** |

### 3.1 Held-Out Test Split (`seed=7810`, 162 Train / 35 Val / 35 Test Postings, $D=26$)

Predictive metrics below are identical to 8+ decimal places across the Vertex AI CustomJob (`runs/ms3-full-custom-v1/evaluated/evaluation_report.json`), Vertex AI Pipeline (`runs/ms3-full-pipeline-v1/evaluated/evaluation_report.json`), and local deterministic reference (`local-full-check`). Runtime columns report Vertex AI `n1-standard-4` timings from `ms3-full-custom-v1` alongside local Apple Silicon timings in parentheses:

| Method | Selected Hyperparameters | Val Log Loss | Test Masked Log Loss | Test Recall@3 | Test Brier | Train Time (s, Vertex / local) | Pred Latency (ms/job, Vertex / local) | Peak Train Mem (KiB) | Checkpoint (KiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frequency` | `alpha=2.0` | `0.3807` | `0.2603` | `0.6770` | `0.0700` | `0.0002` (`0.00004`) | `0.017` (`0.003`) | `42.8` | `0.6` |
| `cooccurrence` | `tau=5.0, neg_weight=0.25` | `0.3356` | `0.2345` | `0.7081` | `0.0631` | `0.0006` (`0.00011`) | `0.053` (`0.012`) | `160.0` | `28.3` |
| **`point_estimate` (MAP)** | **`K=8, reg_loading=10.0`** | **`0.3350`** | **`0.2233`** | `0.7583` | **`0.0607`** | `0.2110` (`0.0233`) | `0.295` (`0.079`) | `694.6` | `5.0` |
| `variational_em` (VEM) | `K=4, reg_loading=2.0` | `0.3490` | `0.2277` | **`0.7772`** | `0.0617` | `1.5882` (`0.2551`) | `4.897` (`0.972`) | `695.8` (`2,535.2` peak grid) | `2.9` |

**Paired Test-Split Comparison (`variational_em` minus `point_estimate`, 17 unseen employers):**
- **Masked Log Loss $\Delta$ (`VEM - MAP`):** `+0.0044` nats (95% employer-bootstrap CI: `[-0.0010, +0.0096]`)
- **Recall@3 $\Delta$ (`VEM - MAP`):** `+0.0188` (95% employer-bootstrap CI: `[-0.0387, +0.1310]`)
- **Cost ratios on Vertex AI `n1-standard-4` (`VEM / MAP`):** `7.53x` training time (`10.93x` local), `16.61x` prediction latency (`12.31x` local).

### 3.2 Multi-Seed 5-Fold Employer-Grouped Cross-Validation (`seeds=[7810, 215, 42]`, 232 Postings, 117 Employers)

Because a single 35-job test split spans 17 employers, we also run nested 5-fold employer-grouped cross-validation repeated across 3 random seeds (15 outer folds, inner employer-grouped validation tuning on every fold, vocabulary rebuilt strictly inside each fold's training split with $D \in [30, 35]$):

| Method | Mean Masked Log Loss ($\pm$ Fold SD) | Mean Recall@3 ($\pm$ Fold SD) | Mean Train Time (s) | Mean Pred Latency (ms/job) | Mean Peak Train Mem (KiB) |
|---|---:|---:|---:|---:|---:|
| `frequency` | `0.2784` ($\pm 0.0433$) | `0.6167` ($\pm 0.0613$) | `0.00004` | `0.003` | `63.5` |
| `cooccurrence` | `0.2489` ($\pm 0.0397$) | `0.6759` ($\pm 0.0493$) | `0.00014` | `0.013` | `251.1` |
| **`point_estimate` (MAP)** | `0.2487` ($\pm 0.0522$) | **`0.6831` ($\pm 0.0570$)** | `0.0303` | `0.089` | `950.9` |
| `variational_em` (VEM) | **`0.2417` ($\pm 0.0414$)** | `0.6788` ($\pm 0.0636$) | `0.5005` | `1.573` | `18,607.3` |

**Paired 15-Fold Cross-Validation Comparison (`variational_em` minus `point_estimate`, all 117 employers):**
- **CV Masked Log Loss $\Delta$ (`VEM - MAP`):** `-0.0071` nats (95% employer-bootstrap CI across 117 employers: `[-0.0165, +0.0008]`)
- **CV Recall@3 $\Delta$ (`VEM - MAP`):** `-0.0043` (95% employer-bootstrap CI across 101 recall-eligible employers: `[-0.0195, +0.0099]`)
- **CV Cost ratios (`VEM / MAP`):** `16.52x` training time, `17.58x` prediction latency, `19.57x` peak training memory.

---

## 4. Critical Engineering Diagnosis: Why Variational EM Does Not Justify Its Cost Here

1. **Why Variational EM helps slightly on worst-case CV folds:** Look at Fold 1 (`seed=7810`) in `evaluation_report.json`, where test postings contain sparser skill patterns: `point_estimate` ($K=8, \lambda_W=2.0$) incurs `0.3274` log loss whereas `variational_em` ($K=8, \lambda_W=0.3$) achieves `0.2975` (`-0.0299` nats). Retaining the posterior covariance $\Sigma_*$ and integrating $\int \sigma(m_{*j} + s_{*j} u)\phi(u)\,du$ tempers extreme probabilities toward `0.5` when few informative skills are visible, reducing fold-to-fold log-loss standard deviation from `0.0522` to `0.0414`.
2. **Why that small calibration smoothing does not justify deployment cost:**
   - Once `point_estimate` uses a properly scaled loading penalty ($\lambda_W \in \{2.0, 10.0\}$), the average log-loss gap across all 232 postings shrinks to `-0.0071` nats with a 95% employer-bootstrap CI (`[-0.0165, +0.0008]`) that includes zero, and top-3 skill ranking (`Recall@3`) is slightly *worse* under Variational EM (`-0.0043` in CV) because symmetric Gaussian uncertainty attenuation shrinks logit magnitudes without changing their relative order much.
   - Variational EM must invert a $K \times K$ matrix $\Sigma_i$ per posting across inner E-step iterations (`N x K x K` tensors in training -> `18.6 MiB` vs. `0.95 MiB` peak memory at $K=16$) and run iterative E-step + 15-node Gauss-Hermite quadrature per unseen posting (`~1.0–1.6 ms/job` vs. `~0.08–0.09 ms/job` for damped Newton MAP).
3. **Actionable recommendation:** Use **Point-Estimate MAP** (`point_estimate`) as the default production predictor (`primary_method` in `SkillPredictorBundle`). Keep `variational_em` serialized inside the same `13 KiB` bundle so researchers or API callers can request `"method": "variational_em"` explicitly if probability calibration under severe sparsity is studied on larger job corpora ($N > 10^4$, $D > 200$).

---

## 5. Ternary Skill Semantics Verification (`1` vs. `0` vs. `unknown`)

All non-marginal models (`point_estimate`, `variational_em`, and `cooccurrence`) strictly distinguish `observed_present` (`1`), `observed_absent` (`0`), and `unknown` (`-1`), verified by unit test `test_ternary_distinction_between_present_absent_and_unknown` and API test `test_api_distinguishes_observed_present_absent_and_unknown`:

- Marking a correlated skill (for example, `tensorflow` or `deep learning` alongside `pytorch`) as **`unknown`** excludes that entry from the unseen-posting likelihood sum $\sum_{j \in V_*}$.
- Marking that same skill as **`observed_absent` (`0`)** includes the negative Bernoulli factor $(1 - \sigma(w_j^\top z_* + b_j))$ in $V_*$, pulling the inferred ML/DL latent factor downward and lowering predicted probabilities for co-occurring ML skills relative to leaving it `unknown`.
- Marking that skill as **`observed_present` (`1`)** includes $\sigma(w_j^\top z_* + b_j)$ in $V_*$, pulling the latent factor upward and raising predicted probabilities for related unknown skills.
