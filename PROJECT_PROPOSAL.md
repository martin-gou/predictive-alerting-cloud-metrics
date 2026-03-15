# Incident Forecasting Project Proposal

Updated: 2026-03-12

## 1. Executive Summary

This project will predict whether an incident will start within the next `H`
time steps using the previous `W` steps of multivariate system metrics.

The project is designed for the JetBrains internship task, but it is also
structured to look credible as a public GitHub repository. The plan is to:

1. formulate the task as supervised sliding-window incident forecasting
2. benchmark strong classical and deep models
3. evaluate both classification quality and alerting usefulness
4. optionally deploy the best model as a monitored service with Kubernetes,
   Prometheus, and email alerts

The key constraint is scope control. The first version must prioritize a strong
ML core. Kubernetes and MLOps are second-stage extensions, not the main story.

## 2. What Success Looks Like

The repository should be able to answer these questions clearly:

- What exactly is an "incident" in the dataset?
- How are windows and future horizons constructed?
- Why was the chosen model family appropriate?
- How is alert thresholding handled?
- How far ahead can the model warn before incident start?
- How many false alarms does the system produce?

If the repository can answer those well, it already meets the task strongly.

## 3. Recommended Scope

### 3.1 Submission Tier

This is the minimum scope that should definitely be completed.

- one public dataset
- explicit incident labeling policy
- reproducible data pipeline
- at least three model tiers:
  - rule-based
  - classical ML
  - sequence model
- validation-based threshold selection
- event-level analysis
- clean README and experiment report

### 3.2 Portfolio Tier

This is the best extension after the ML core is stable.

- one lightweight inference service
- containerized deployment
- Prometheus scraping
- Alertmanager email notifications
- demo replay of historical metrics as a pseudo-stream

### 3.3 Stretch Tier

Only attempt this if everything above is already solid.

- second benchmark dataset
- Kubernetes-native serving layer
- Kubeflow Pipelines or Katib integration
- cloud deployment automation

## 4. Dataset Strategy

### 4.1 Decision Table

| Dataset | Domain fit | Supervised fit | Complexity | Recommendation |
| --- | --- | --- | --- | --- |
| SMD | High | Medium | Low | Best fast-track option |
| Exathlon | Very high | High | High | Best realism option |
| NAB | Medium | Medium | Low | Good for streaming demo |
| AIOps KPI | High | Medium | Medium | Backup option |

### 4.2 Primary Track: SMD

Source:

- Official repo: <https://github.com/NetManAIOps/OmniAnomaly>
- Paper: <https://netman.aiops.org/wp-content/uploads/2019/08/OmniAnomaly_camera-ready.pdf>

Why this is still a strong first choice:

- It is multivariate and operationally plausible.
- It is manageable enough to finish quickly.
- It supports a convincing first public repository.

Important caveat:

- The official benchmark is effectively semi-supervised because the provided
  training split is normal-only.
- Therefore, supervised incident forecasting must be built from relabeled
  portions of the labeled sequences rather than blindly following the original
  anomaly-detection split.

Planned adaptation:

- Use the official train split for normalization and exploratory analysis.
- Derive incident intervals from labeled anomalous segments.
- Build supervised windows from labeled sequences.
- Use chronological train, validation, and test splits over labeled windows.

Why this adaptation is acceptable:

- The internship task is not asking to reproduce the original OmniAnomaly
  benchmark.
- It is asking for a correctly formulated predictive task.
- The adaptation will be fully documented as part of the project methodology.

### 4.3 Secondary Track: Exathlon

Source:

- Official repo: <https://github.com/exathlonbenchmark/exathlon>
- VLDB paper: <https://people.csail.mit.edu/tatbul/publications/exathlon_vldb21.pdf>

Why this is valuable:

- It is the most realistic option among the shortlisted datasets.
- It is closer to incident intervals and system monitoring than most anomaly
  benchmarks.

Why it is not first:

- It is significantly heavier to preprocess and manage.
- It can easily consume time that should go to model evaluation and write-up.

Decision:

- Keep Exathlon as the planned second benchmark if the first version succeeds.

### 4.4 Recommendation

Proceed in this order:

1. implement the full pipeline on `SMD`
2. validate the labeling and evaluation story
3. only then decide whether to add `Exathlon`

## 5. Problem Formulation

### 5.1 Input and Target

At time index `t`:

- input window: `X_t = metrics[t-W+1 : t]`
- target: `y_t = 1` if an incident starts in `[t+1, t+H]`, else `0`

This is a binary classification problem over sliding windows.

### 5.2 Incident Definition

For point anomaly labels, derive incident intervals as contiguous anomalous
regions. Optionally merge two intervals if the gap between them is very short.

Recommended initial rule:

- contiguous anomaly points form one incident
- intervals separated by fewer than `G` steps may be merged
- `G` should start small, for example `G in {1, 3, 5}`

Why merging matters:

- Alerting systems care about incident episodes, not every isolated positive
  point.
- Without interval consolidation, evaluation becomes noisy and unfair.

### 5.3 Positive and Negative Windows

Positive window:

- the next `H` steps contain an incident start

Negative window:

- no incident start occurs in the next `H` steps

Excluded or separately tracked windows:

- windows whose input region overlaps an already active incident

Reason:

- if the input already contains the live incident, the task becomes detection of
  an ongoing failure, not early forecasting

### 5.4 Default Search Space for `W` and `H`

Do not hard-code a single pair too early. Start with a small grid:

- `W in {30, 60, 120}`
- `H in {5, 10, 20}`

Selection principle:

- choose the smallest horizon that still provides useful lead time
- choose the smallest window that does not materially hurt recall

This helps build a clean argument around latency vs predictive context.

## 6. Data Splitting Strategy

### 6.1 Primary Recommendation for SMD

Use chronological splits on the relabeled supervised sequences:

- early segment: train
- middle segment: validation
- late segment: test

Rules:

- no window may cross a split boundary
- threshold selection uses validation only
- final results are reported once on test only

Why this is the most practical:

- It preserves temporal order.
- It keeps the implementation simple.
- It matches the operational story: train on past data, evaluate on future data.

### 6.2 Stronger Optional Evaluation

After the main version works, add a harder split:

- train on some entities
- validate on different entities
- test on held-out entities

Why:

- This tests generalization across machines, not only across time.

Why optional:

- It adds substantial complexity to preprocessing and normalization.

## 7. Feature and Model Plan

### 7.1 Rule Baseline

Purpose:

- establish the minimum viable alerting heuristic

Recommended versions:

- global threshold on max z-score across metrics
- rolling z-score or EWMA-based rule

This is important because it shows whether the ML pipeline beats simple alert
rules.

### 7.2 Logistic Regression Baseline

Purpose:

- interpretable linear baseline

Input features per window:

- per-metric mean
- std
- min and max
- last value
- delta from first to last
- linear slope
- quantiles
- volatility summary

Why it belongs:

- it is simple
- it gives a sanity check for feature usefulness
- it is easy to explain in interviews

### 7.3 XGBoost Baseline

Source:

- Paper: <https://arxiv.org/pdf/1603.02754>

Purpose:

- strong tabular baseline over window features

Why it is likely the best classical model here:

- handles nonlinear interactions well
- robust on moderate-size datasets
- produces feature importance views for analysis

Expected role:

- likely strongest non-deep baseline

### 7.4 Main Deep Model: TCN

Source:

- Paper: <https://arxiv.org/abs/1803.01271>

Purpose:

- sequence model over raw `W x D` windows

Why TCN is the preferred first deep model:

- strong sequence-modeling baseline with simpler training than RNNs
- parallelizable convolutions
- controllable receptive field via dilation
- easier to benchmark fairly than more complex attention models

Planned output:

- probability of incident start within horizon

### 7.5 Optional RNN Comparison

Candidate:

- GRU or LSTM

Reason to include:

- widely recognized in time-series work

Reason it is optional:

- if `XGBoost` and `TCN` already cover classical vs deep tradeoffs well, adding
  an RNN may provide limited extra insight

## 8. Training and Calibration Plan

### 8.1 Class Imbalance

Incidents are rare, so imbalance handling must be explicit.

Planned approach:

- use class weights for logistic regression
- tune `scale_pos_weight` for XGBoost
- use weighted binary cross-entropy for TCN

Optional later:

- balanced sampling
- focal loss

### 8.2 Validation Objective

Primary early-stopping metric:

- `PR-AUC` on validation

Reason:

- it is more informative than accuracy when positive windows are rare

### 8.3 Threshold Selection

Pick the alert threshold on validation only.

Candidate policies:

- maximize validation `F1`
- maximize event-level recall under a minimum precision constraint
- enforce a false-alarm budget

Recommended default:

- maximize event-level `F1` while monitoring false alarms per unit time

## 9. Evaluation Plan

### 9.1 Classification Metrics

- PR-AUC
- ROC-AUC
- precision
- recall
- F1
- calibration plot or Brier score if feasible

### 9.2 Alerting Metrics

- event-level recall
- mean lead time before incident start
- median lead time
- false alarms per 1,000 steps or per day
- alerts per incident

### 9.3 Alert Suppression Policy

To avoid overcounting repeated alerts on adjacent windows, simulate a cooldown.

Recommended first policy:

- once an alert fires, suppress repeated alerts for `C` steps

Try:

- `C in {H, 2H}`

Why this matters:

- it makes evaluation much closer to a real monitoring system
- it prevents noisy threshold settings from looking better than they are

### 9.4 Result Analysis

For the final report, include:

- which incident types are caught early
- which incidents are systematically missed
- whether false alarms cluster before true incidents or occur arbitrarily
- how performance changes as `H` grows
- whether the best model is better because of recall, precision, or calibration

## 10. Recommended Experiment Matrix

Keep the first matrix small and disciplined.

Phase A:

- one dataset
- one window-horizon pair
- rule baseline
- logistic regression
- XGBoost

Phase B:

- add TCN
- compare thresholding policies

Phase C:

- small grid over `W` and `H`
- optional entity-held-out split

Do not run a wide hyperparameter sweep before the main pipeline works.

## 11. Repository Structure

Recommended layout:

```text
metrics/
├── README.md
├── RESEARCH_PLAN.md
├── PROJECT_PROPOSAL.md
├── configs/
│   ├── data/
│   ├── models/
│   ├── train/
│   └── serving/
├── data/
│   ├── raw/            # gitignored
│   ├── interim/
│   └── processed/
├── docs/
│   ├── figures/
│   └── reports/
├── scripts/
│   ├── download_smd.py
│   ├── prepare_windows.py
│   ├── train_baselines.py
│   ├── train_tcn.py
│   ├── evaluate.py
│   └── replay_stream.py
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── serving/
├── tests/
├── deployments/
│   ├── docker/
│   ├── k8s/
│   ├── prometheus/
│   └── alertmanager/
└── .github/workflows/
```

## 12. MLOps and Deployment Plan

### 12.1 Recommended Minimal Stack

For this project, the most pragmatic stack is:

- training and evaluation: Python scripts
- experiment tracking: DVC plus DVCLive
- CI: GitHub Actions
- containerization: Docker
- local Kubernetes: kind
- monitoring: Prometheus
- alert delivery: Alertmanager email receiver

Relevant official references:

- DVC experiment tracking: <https://doc.dvc.org/use-cases/experiment-tracking>
- DVCLive: <https://dvc.org/doc/dvclive>
- GitHub Actions Python CI: <https://docs.github.com/en/actions/tutorials/build-and-test-code/python>
- kind quick start: <https://kind.sigs.k8s.io/docs/user/quick-start/>
- Prometheus alerting rules: <https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/>
- Alertmanager and integrations: <https://prometheus.io/docs/alerting/latest/alertmanager/>
- Alertmanager configuration and SMTP settings: <https://prometheus.io/docs/alerting/latest/configuration/>

Why this stack is preferable to Kubeflow-first:

- lower setup burden
- faster path to a working public repo
- enough operational credibility for an internship project
- easier to debug and explain end-to-end

### 12.2 Serving Architecture

Recommended first serving design:

- package the best model with a lightweight HTTP inference service
- expose:
  - prediction probability
  - number of firing alerts
  - inference latency
  - model version
- have Prometheus scrape the service metrics endpoint
- define Prometheus alert rules on the prediction score or alert counter
- let Alertmanager route emails through SMTP

High-level flow:

```mermaid
flowchart LR
    A[Historical Metrics Replay] --> B[Inference Service]
    B --> C[Predicted Risk Score]
    B --> D[/metrics]
    D --> E[Prometheus]
    E --> F[Alert Rules]
    F --> G[Alertmanager]
    G --> H[Email]
```

### 12.3 CI/CD Plan

Phase 1 CI:

- lint
- unit tests
- smoke preprocessing test
- one tiny train/eval smoke run

Phase 2 CI:

- build Docker image
- optionally push image to GHCR on tags

Phase 3 CD:

- deploy manifests to a local `kind` cluster
- optionally document a cloud deployment path

This keeps CI useful without requiring cloud credentials on day one.

### 12.4 Kubernetes Scope

Recommendation:

- use plain Kubernetes `Deployment`, `Service`, `ConfigMap`, and `Secret` first
- add Helm only if repetition becomes annoying

Why:

- a simple deployment is enough to demonstrate Kubernetes understanding
- it avoids turning the project into infrastructure work

### 12.5 Kubeflow Recommendation

Kubeflow should not be part of the first milestone.

Official references:

- Kubeflow Pipelines overview: <https://www.kubeflow.org/docs/components/pipelines/overview/>
- Kubeflow pipeline concepts: <https://www.kubeflow.org/docs/components/pipelines/concepts/pipeline/>
- Katib overview: <https://www.kubeflow.org/docs/components/katib/overview/>

My recommendation:

- do not block the project on Kubeflow
- if you want one Kubernetes-native MLOps extension, prefer:
  - `Kubeflow Pipelines` for orchestrating retraining, or
  - `Katib` for hyperparameter search
- only add this after the base training scripts and evaluation are already done

Important note:

- Kubeflow Katib is documented as beta in the current official docs, which is
  another reason not to depend on it for the first deliverable

### 12.6 KServe Recommendation

If you want a stronger Kubernetes serving story later, consider KServe.

Official references:

- KServe overview: <https://kserve.github.io/website/>
- KServe resources: <https://kserve.github.io/website/docs/concepts/resources>
- custom predictor guide: <https://kserve.github.io/website/docs/model-serving/predictive-inference/frameworks/custom-predictor>

Recommendation:

- first ship a normal containerized inference service
- only then consider replacing it with a KServe `InferenceService`

## 13. Deliverables

### 13.1 Core Deliverables

- public GitHub repository
- README with project overview and reproducibility steps
- experiment report with metrics and plots
- saved trained model artifact
- reproducible scripts for preprocessing, training, and evaluation

### 13.2 Optional Demo Deliverables

- Docker image
- Kubernetes manifests
- Prometheus and Alertmanager configuration
- replay script that triggers live predictions and alerts

## 14. Milestone Plan

### Milestone 1: Finalize the ML Story

- dataset decision
- incident definition
- split design
- success metrics

Output:

- stable problem statement and configs

### Milestone 2: Build the Core Pipeline

- loader
- relabeling
- sliding windows
- baseline models

Output:

- first metrics table

### Milestone 3: Add the Main Sequence Model

- TCN implementation
- threshold tuning
- event-level evaluation

Output:

- comparison report and key plots

### Milestone 4: Harden the Repository

- README
- tests
- reproducibility scripts
- CI

Output:

- public-repo quality

### Milestone 5: Add the Demo Layer

- inference service
- Prometheus
- Alertmanager
- Kubernetes deployment

Output:

- working incident-alerting demo

## 15. Risk Register

### Risk 1: SMD adaptation looks awkward for supervised training

Mitigation:

- document the adaptation clearly
- keep Exathlon as the backup benchmark

### Risk 2: Sequence model does not beat XGBoost

Mitigation:

- this is acceptable if the analysis is honest
- frame the result as a useful finding about data scale and feature sufficiency

### Risk 3: Too much time goes into deployment

Mitigation:

- define a hard cut line after Milestone 4
- only start Kubernetes work after the metrics table and report are stable

### Risk 4: Alerting demo becomes noisy

Mitigation:

- use cooldown suppression
- keep false-alarm metrics in the evaluation loop

## 16. Interview Talking Points

The project should make it easy to explain:

- why incident-start forecasting is a better task than generic anomaly scoring
- why event-level evaluation matters
- why a simple model may outperform a deep model
- how the threshold was chosen under operational constraints
- what would change in a real production alerting system
- why the deployment layer was staged after the ML core

## 17. Final Recommendation

The best overall plan is:

1. finish a strong `SMD`-based supervised forecasting pipeline first
2. benchmark `rule-based + Logistic Regression + XGBoost + TCN`
3. evaluate with both predictive and operational metrics
4. only then add containerization, Prometheus, Alertmanager, and Kubernetes
5. treat Kubeflow and KServe as stretch goals, not prerequisites

This plan matches the internship task well because it keeps the focus on the
actual prediction problem while still leaving room for a production-minded demo.
