# Incident Forecasting Project Research and Plan

Updated: 2026-03-12

## 1. Goal

Build a model that predicts whether an incident will occur within the next `H` time steps based on the previous `W` steps of one or more time-series metrics.

The assignment emphasizes:

- correct sliding-window problem formulation
- model selection and training
- evaluation setup, including thresholds and alerting metrics
- analysis of results and limitations

My working interpretation is that this should be framed as a **supervised future-incident prediction** task, not only as generic anomaly detection.

## 2. Key Findings

### 2.1 Dataset Candidates

### 1. SMD / Server Machine Dataset

Source:

- Official repo: <https://github.com/NetManAIOps/OmniAnomaly>

Factual notes from the official repository:

- 28 entities
- 38 dimensions
- training size: 708,405
- testing size: 708,420
- anomaly ratio: 4.16%
- collected from a large Internet company
- 5-week-long dataset
- labels indicate whether a test point is anomalous

Why it fits:

- It is the closest simple public option to service or infrastructure monitoring metrics.
- It is multivariate, so it supports the "one or more metrics" requirement naturally.
- It is large enough to justify real model comparisons, but still small enough to finish an internship-grade project quickly.

Risks:

- The labels are anomaly labels, not explicit "incident start" labels, so incident forecasting labels must be derived.
- The original benchmark setup is effectively semi-supervised because the official training split is expected to contain normal behavior only.
- Feature semantics are less rich than in a full production observability stack.

My judgment:

- **Best fast-track dataset for a first version, but with a supervision caveat.**

### 2. Exathlon

Sources:

- Official repo: <https://github.com/exathlonbenchmark/exathlon>
- VLDB paper: <https://people.csail.mit.edu/tatbul/publications/exathlon_vldb21.pdf>

Factual notes from the repo and paper:

- benchmark over metric monitoring in large-scale computing systems
- based on real traces from repeated executions of Apache Spark jobs
- around 100 repeated executions of 10 distributed streaming jobs
- more than 30 disturbed job executions
- nearly 100 anomaly instances across 6 anomalous event classes
- labels include both root-cause intervals and extended-effect intervals

Why it fits:

- It is highly aligned with the "incident over metrics" story.
- The interval labels are much closer to real alerting and early-warning use cases than point anomaly labels.
- It is better than most anomaly datasets if the goal is to discuss incident definitions, range-based evaluation, and alerting tradeoffs.

Risks:

- Heavier data pipeline and larger data footprint than SMD.
- More complex benchmark than needed for a first deliverable.

My judgment:

- **Best realism, but not the best first implementation choice.**

### 3. NAB / Numenta Anomaly Benchmark

Source:

- Official repo: <https://github.com/numenta/NAB>

Factual notes from the official repository:

- 58 labeled time-series files
- designed for streaming, real-time anomaly detection
- includes real-world and artificial series
- majority of the real data includes AWS server metrics, Twitter volume, ad clicking metrics, traffic data, and similar sources
- includes a scoring mechanism designed for real-time applications

Why it fits:

- Very useful for explaining alert thresholds and online alerting behavior.
- Small enough to prototype quickly.
- Strong fit for a later streaming or Prometheus-style demo.

Risks:

- Mostly univariate or weakly grouped series.
- Weaker as a core dataset for a multivariate incident-prediction pipeline.

My judgment:

- **Good evaluation or deployment-demo dataset, but not the best main benchmark.**

### 4. AIOps KPI Dataset

Sources:

- Official repo: <https://github.com/NetManAIOps/KPI-Anomaly-Detection>
- Benchmark paper: <https://arxiv.org/abs/2208.03938>

Factual notes from the benchmark paper:

- published as one of three public real-world AIOps datasets
- aimed at KPI anomaly detection
- released to support benchmarking for AIOps tasks

Why it fits:

- Strong domain match to cloud or service KPI monitoring.
- Useful if the project later expands toward broader AIOps themes.

Risks:

- Competition-style dataset and documentation are less convenient than SMD.
- Less attractive than SMD for a clean first multivariate pipeline.

My judgment:

- **Good backup option, not my first recommendation.**

### 2.2 Recommended Dataset Decision

Recommended order:

1. `SMD` as the main dataset
2. `Exathlon` as the stronger second benchmark if time remains
3. `NAB` only for a later streaming or alert-demo extension

Reasoning:

- `SMD` gives the best balance of domain fit, public availability, reproducibility, and project finishability.
- `SMD` needs an adapted supervised split because its official training split is normal-only.
- `Exathlon` is stronger for realism and event-interval reasoning, but it raises project complexity significantly.
- `NAB` is great for real-time scoring discussion, but too limited as the main modeling benchmark.

### 2.3 Model Selection Findings

### Main modeling recommendation

Use a **direct supervised sliding-window classifier** rather than making an unsupervised anomaly detector the main approach.

Reasoning:

- The assignment asks for predicting whether an incident will occur within the next `H` steps.
- Because the target is known after relabeling the windows, this is more naturally a binary classification problem over windows.
- Reconstruction-based anomaly detectors such as OmniAnomaly are relevant background literature, but they optimize a different objective.

### Recommended model stack

#### Baseline 0: Rule-based baseline

- simple threshold or rolling z-score rule
- useful to show that the ML models beat naive alerting

#### Baseline 1: Logistic Regression

- input: engineered window features
- purpose: transparent linear baseline

#### Baseline 2: XGBoost

Source:

- Paper: <https://arxiv.org/pdf/1603.02754>

Why include it:

- strong classical baseline for structured features
- fast to train
- good interpretability through feature importance
- often very competitive on moderate-size datasets

Suggested features:

- per-metric mean, std, min, max
- last value
- change over window
- slope or linear trend
- quantiles
- short rolling volatility

#### Main deep model: TCN

Source:

- Paper: <https://arxiv.org/abs/1803.01271>

Why include it:

- The TCN paper argues that convolutional models should be treated as a natural starting point for sequence modeling.
- It is easier to train and parallelize than recurrent models.
- It usually gives a better "engineering story" than jumping directly to more complex architectures.

Input:

- raw tensor of shape `W x D`

Output:

- probability that an incident starts within the next `H` steps

#### Optional comparison model: GRU or LSTM

Why include it:

- recurrent models are common in time-series anomaly literature
- useful as a familiar sequence baseline

Why it is optional:

- it is less necessary if `XGBoost` and `TCN` already provide a strong classical vs deep comparison

### 2.4 Models I Do Not Recommend as the First Main Path

- `OmniAnomaly` as the primary model
- heavy Transformer architectures
- Kubeflow-first workflow before the core modeling is stable

Reasoning:

- They increase scope and implementation burden.
- They are harder to justify for this specific assignment than a clean supervised forecasting pipeline.
- The assignment is more about formulation, evaluation, and explainable design decisions than about using the most complicated stack.

## 3. Recommended Problem Formulation

For each time index `t`:

- input window: `X_t = metrics[t-W+1 : t]`
- target label: `y_t = 1` if an incident **starts** in `[t+1, t+H]`, else `0`

Important design choice:

- Prefer **incident-start-in-horizon** labels over **incident-exists-in-horizon** labels.

Why:

- It makes the task an early-warning problem instead of merely detecting an already active incident.
- It reduces the risk that the model learns to recognize an ongoing anomaly rather than predict it ahead of time.

Recommended data handling rule:

- Drop or separately track windows whose input region overlaps an active incident if the goal is pure pre-incident forecasting.

## 4. Recommended Evaluation Setup

Validation thresholding:

- choose the alert threshold on the validation split
- either maximize `F1` or enforce a precision floor such as `precision >= 0.8`

Metrics to report:

- PR-AUC
- ROC-AUC
- precision
- recall
- F1
- event-level recall
- false alarms per hour or per day
- mean lead time before incident start

Reasoning:

- Accuracy is not informative enough for rare incidents.
- Event-level metrics and lead time make the project closer to a real alerting system.

## 5. Scope Decision

### 5.1 What should be in the first serious version

- one solid public dataset
- reproducible preprocessing and window labeling
- at least two classical baselines and one sequence model
- threshold selection on validation data
- analysis of false positives, missed incidents, and lead time
- clear repo documentation

### 5.2 What should be postponed

- full Kubeflow pipeline
- complex cloud deployment
- multi-service retraining orchestration
- overly large benchmark suite

Reasoning:

- For this internship task, a strong core ML pipeline is more valuable than a large but shallow MLOps stack.

## 6. Execution Plan

### Phase 1: Problem Definition

- finalize dataset: `SMD`
- choose initial `W` and `H`
- define the incident-start labeling policy
- define how to handle overlapping incident windows

Deliverable:

- written problem statement with exact label semantics

### Phase 2: Data Pipeline

- implement dataset loader
- create train/validation/test splits
- generate sliding windows
- generate engineered features for tabular baselines

Deliverable:

- reproducible preprocessing script and saved metadata

### Phase 3: Baselines

- rule baseline
- logistic regression
- XGBoost

Deliverable:

- baseline metrics table and validation threshold report

### Phase 4: Sequence Model

- implement TCN classifier
- train with early stopping
- compare against baselines

Deliverable:

- model comparison table and plots

### Phase 5: Analysis

- inspect false positives
- inspect missed incidents
- compare thresholds
- report lead-time behavior

Deliverable:

- short report section suitable for README or final write-up

### Phase 6: Optional Demo Layer

- wrap best model in a small inference service
- replay historical metric data as a stream
- expose prediction metrics
- optionally connect Prometheus and Alertmanager

Deliverable:

- lightweight end-to-end demo, only if the core ML pipeline is already solid

## 7. Final Recommendation

If the goal is to maximize quality and completion probability for the internship project:

- use `SMD` as the primary dataset
- implement `Logistic Regression + XGBoost + TCN`
- define labels using **incident starts within horizon**
- evaluate with both classification metrics and alerting metrics
- treat deployment and monitoring as a second-stage extension

If more time remains after the first strong version:

- add `Exathlon` as the second benchmark
- add a small serving plus alerting demo

## 8. References

- OmniAnomaly repo and SMD description: <https://github.com/NetManAIOps/OmniAnomaly>
- OmniAnomaly KDD paper: <https://netman.aiops.org/wp-content/uploads/2019/08/OmniAnomaly_camera-ready.pdf>
- Exathlon repo: <https://github.com/exathlonbenchmark/exathlon>
- Exathlon VLDB paper: <https://people.csail.mit.edu/tatbul/publications/exathlon_vldb21.pdf>
- NAB repo: <https://github.com/numenta/NAB>
- AIOps KPI dataset repo: <https://github.com/NetManAIOps/KPI-Anomaly-Detection>
- AIOps benchmark paper: <https://arxiv.org/abs/2208.03938>
- TCN paper: <https://arxiv.org/abs/1803.01271>
- XGBoost paper: <https://arxiv.org/pdf/1603.02754>
