# Methodology Journal

> **Rules:** Write entries at the time of the decision. Commit together with related code. No retroactive writing — checked via git timestamps.

---

## CW 19 – 05.05.2026

### Initial Meeting

- Weekly meeting on tuesdays
  - First approach: parallel work for research and data examination and then iteratively discuss next steps on weekly meeting

---

## CW 20 – 15.05.2026

### Decision: Approach Planning

We defined the first project milestones, including the selection of the region of interest (ROI), preprocessing methods, and anomaly detection approaches. The first project goal is to reproduce and exceed the baseline model performance from the reference paper. If this goal is not achieved, the modelling approach will be adjusted.

We also planned the next paper tasks, including the introduction, motivation, and related work sections. This planning phase was completed before implementation to ensure a structured workflow and clear documentation of methodological decisions.

### Decision: Research and Literature Review

We reviewed the baseline paper to better understand the dataset, preprocessing pipeline, evaluation strategy, and model architecture. In addition, we collected and compared related work on anomaly detection methods and preprocessing approaches for trajectory-based data.

The literature review showed that recurrent autoencoder architectures are commonly used for sequential anomaly detection tasks and provide a suitable baseline for this project.

### Decision: Selection of Detection Model

We selected an LSTM Autoencoder as the primary anomaly detection model because AIS trajectories represent sequential temporal data with dependencies between vessel positions and movement behavior over time. LSTM-based architectures are designed to capture such temporal sequence patterns and are frequently used in trajectory anomaly detection literature.

We defined normal maritime behavior as predictable and reconstructable vessel movement sequences following common spatial-temporal trajectory patterns. This definition influenced the selection of a sequence-aware reconstruction-based anomaly detection approach.

In addition, reconstruction-based anomaly detection aligns well with the explainability objectives of H8. The model reconstructs the same trajectory features provided as input (e.g. position, speed, and course), allowing reconstruction errors to be analyzed per feature and per timestep. This supports interpretable anomaly explanations and trajectory-level visualization of abnormal behavior.

We also considered Variational Autoencoders (VAE), prediction-based approaches, and Graph Neural Networks (GNN). However, these approaches were not selected for the initial implementation because they introduce higher implementation complexity, more difficult training procedures, and less intuitive explanation mechanisms for operator-facing anomaly interpretation. They remain possible future extensions if additional optimization is required.

### Decision: Preprocessing, Region of Interest, and Data Selection

We decided to initially follow the preprocessing pipeline, region of interest definition, and data selection strategy from the baseline paper. This was done to ensure comparability with the baseline results and reduce uncontrolled variables during the first experiments.

Potential preprocessing optimizations and adjustments will only be explored after establishing a reproducible baseline model.

The initial goal is to reproduce the preprocessing assumptions of the baseline paper before introducing additional methodological changes, ensuring comparability with the reported baseline results.

### AI Interaction - CW20 - 15.05.2026

**Task:** Research suitable anomaly detection architectures and preprocessing approaches for maritime trajectory data.

**Tool:** ChatGPT

**Prompt summary:** Asked for suitable anomaly detection models for temporal trajectory data, comparisons between LSTM Autoencoders, VAEs, and GNN-based approaches, and common preprocessing methods used in related work.

**Output summary:** The AI provided explanations of different anomaly detection architectures, advantages and disadvantages of the models, preprocessing suggestions for AIS trajectory data, and references to commonly used approaches in anomaly detection literature.

**Accepted / rejected / modified:** Accepted the recommendation to use an LSTM Autoencoder as the initial baseline model. Rejected the immediate use of VAE and GNN approaches due to their complexity and project time limitations. Modified preprocessing suggestions to stay aligned with the baseline paper.

**Reasoning:** The main objective at this stage is to establish a reproducible baseline and exceed the performance reported in the reference paper. The LSTM Autoencoder provides a good balance between implementation complexity and suitability for temporal data.

**Paper implication:** The methodology section will explain the selection of the LSTM Autoencoder, discuss alternative approaches considered during planning, and justify the decision to initially replicate the preprocessing strategy from the baseline paper.

---

### CW 21 - 22.05.2026

### Decision: Paper Work Part 1

Because of the due date of the first paper submission there was no work at the code of the project. The main focus was literature research and paper work. The approaches defined and chosen in the paper will be applied in the following weeks

### AI Interaction - CW 21

**Task:** Review our paper work

**Tools:** ChatGPT, Claude

**Prompt summary:** The AI was asked to review the given paper reagrding grammar, syntax, intelligibility, logic and requirements of a publishable paper.

**Output summary:** The AI highlighted grammar mistakes and inconsistency in citation with the exact sentences to fix it.

**Accepted / rejected / modified:** We accepted the found errors and adjusted them in the paper.

---

## CW 22 - 31.05.2026

### Decision: Primary Focus - Abnormality Detection

Although the explainability part of this work is equally important to us, we decided to work on the abnormality detection first, since this is the basis.

Our main pipeline for this will be divided into three parts:

1. Preprocessing
2. Training
3. Evaluating

### Decision: Preprocessing

We already decided during the start of the project to copy the preprocessing of the baseline paper (Olesen et al. (2023)). We implemented this in our preprocessing.py which is part of our main pipeline.
Some additions to the preprocessing are made to fit it to the LSTM approach. These are circular sin/cos encoding, normalization and fixed length sequence construction. Additionally to that we came up with ideas to modify the preprocessing further, but kept them stored in the repo to test them later.

### Decision: Model

As a base model, the LSTM Autoencoder developed by [matanle51](https://github.com/matanle51/LSTM_AutoEncoder/tree/master) is chosen. In the further process the model is tested within the pipeline and adjusted.

### Decision: Evaluation

For the evaluation the DTU dataset, generated from Olesen et al. (2023), is preprocessed, similar to the training data. To calculate the anomaly score, the reconstruction error is used. To further analyse and optimize the model, multiple metrics are chosen, based on metrics known from the lecture and the baseline paper.

### Decision: Computation

The training will be computed via the provided SIC HPC cluster access. To access it, a cluster folder was introduced based on the condor tutorial.

### AI Interaction - CW 22

**Task:** Create notebooks, fix bugs in pipeline, setup cluster usage

**Tools:** Claude Code

**Prompt summary:** The AI was asked to create jupyter notebooks from the pipeline to test it and during testing it was asked to fix multiple bugs and errors, that occured. The AI also had the task to help fixing error regarding the submission of the code towards the HPC cluster (this is still ongoing).

**Output summary:** The AI created the notebooks, helped fixing the bugs regarding input and output sizes as well as layer structure. It also provided a structure for using arguments for the pipeline. Also recommendations for the HPC usage were given.

**Accepted / rejected / modified:** The notebooks where modifed to reduce logging and fit to local data. We accepted the fixes regarding bugs and agrument structure, but the HPC recommendations did not work.

---

## CW 23 – 03.06.2026

### Decision: Model Fine-Tuning Strategy

The baseline pipeline from CW 22 produced an ROC-AUC of 0.6586 (target: 0.79). Diagnostic analysis revealed that the model reconstructed anomalous trajectories better than normal ones. We addressed this iteratively:

1. **Architecture:** Reduced latent size (32 -> 3) to tighten the bottleneck. Simplified to num_layers=1, dropout=0.0 (PyTorch only applies LSTM dropout between layers). Final config: hidden_size=64, latent_size=3, num_layers=1, dropout=0.0.

2. **Training stabilization:** The following parameters were adjusted to stabilize the training and prevent over- and underfitting: Epochs (100 -> 150), learning rate (1e-3 -> 1e-4), batch size (64 -> 32), patience (10 -> 20).

3. **Feature addition:** Added kinemtatic derivatives as features to train the model on movement changes. The added features are rate of turn (ROT) and acceleration.

4. **Feature selection:** Per-feature analysis showed spatial features were counter-productive — anomalous vessels follow simpler paths that are easier to reconstruct. We removed lat, lon and kept 7 kinematic features (sog, cog_sin/cos, heading_sin/cos, rot, acc).

5. **StandardScaler replacing MinMaxScaler:** MinMaxScaler equalizes range but not variance, letting high-variance features dominate MSE. Switching to StandardScaler required removing the decoder's Sigmoid activation.

6. **Autoregressive decoder:** Replaced the repeat-decode pattern (latent copied 150x) with teacher-forced autoregressive decoding. At each timestep the decoder receives [previous output + latent]. This forces the model to learn temporal transitions, making complex normal trajectories easier and simple anomalous ones harder to reconstruct. Biggest single improvement: ROC-AUC 0.67 -> 0.71.

7. **Correct DTU evaluation dataset:** We had been evaluating on `600_99999999_0` (unfiltered, no resampling). Cross-referencing the baseline paper parameters (10 min minimum, 12h max, 120s resampling) with the pickle metadata identified `600_43200_120` as the correct dataset. On this dataset: ROC-AUC = 0.8377 - beating the 0.79 baseline.

### AI Interaction - CW 23

**Task:** Diagnose model performance, implement improvements, identify correct evaluation dataset.

**Tools:** Claude Code

**Prompt summary:** The AI was asked to analyze inverted reconstruction errors, iteratively implement architecture/feature/scaler changes, implement the autoregressive decoder, and cross-reference the baseline paper to identify the correct DTU dataset variant.

**Output summary:** The AI implemented all changes above, tested each locally, and identified `600_43200_120` as the paper-matching dataset by extracting metadata from the pickle files.

**Accepted / rejected / modified:** Accepted architecture changes, feature selection, StandardScaler, autoregressive decoder. Rejected autoregressive inference at eval (performance degraded). A teammate's StandardScaler recommendation was integrated.

**Paper implication:** Document the autoregressive decoder as key architectural improvement, the rationale for kinematic-only features, StandardScaler choice, and clearly state `600_43200_120` as the evaluation dataset matching the baseline paper.

---

## CW 24 – 09.06.2026

### Decision: H8 Explanation Pipeline

With H7 beating the 0.79 baseline, we built the explainability layer on top of the trained LSTM-AE. Design decisions:

1. **Primary attribution: reconstruction-share.** The anomaly score is the masked mean of squared per-feature errors, so per-feature contributions sum exactly back to the score — faithful by construction, no surrogate model. Verified numerically in `verify_faithfulness()`; max deviation across flagged DTU trajectories is ~1e-5.

2. **Cross-check: SHAP (gated).** `GradientExplainer` is run only on flagged trajectories (explanations are only consulted when an alarm fires). Used to compute an attribution agreement rate — fraction of flagged trajectories where recon-share and SHAP pick the same top operator group. DTU result: 3/3 = 100%, all `dynamics`.

3. **Operator-group taxonomy.** The 7 model features are aggregated into 4 operator-facing groups: speed (sog), course (cog_sin/cos), heading (heading_sin/cos), dynamics (rot, acc). Sin/cos pairs are summed back into their physical quantity before reporting.

4. **Spatial localisation from raw lat/lon.** Since lat/lon was removed from model inputs in CW 23, we carry raw lat/lon alongside the model input via `load_dtu_raw_latlon()`, padded with the same policy so timestep indices align. The peak-error timestep is mapped to its raw lat/lon for the operator payload.

5. **Operator-trust proxy: actionability checklist.** A score-only output answers one operator question (is there an alert?); a structured explanation answers four (what / when / where / why). On the 3 flagged DTU trajectories: full explanation 1.00, score-only 0.25, ratio 4×.

### Decision: Drop Temporal-Localisation Metric

DTU's `outlierLabels` is per-trajectory only — no per-segment annotations of *when* within a trajectory the anomalous behaviour occurs. We cannot quantitatively evaluate peak-window placement on DTU. Dropped from the metrics list; added as a limitation under *Assumptions and Constraints*. The qualitative `when` output is still produced and shown in the visualisation notebook.

### Decision: Rename `mahalanobis` → `gaussian_3sigma`

The threshold method label was a misnomer. The implementation computes `μ + 3σ` of normal-set scores — a univariate Gaussian rule, not Mahalanobis distance. Renamed across `train.py`, `main.py`, the training notebook, and persisted artefacts (`meta.json`, `h7_results.json`). Numerical behaviour unchanged.

### AI Interaction - CW 24

**Task:** Implement H8 explanation pipeline and operator-trust proxy, audit paper consistency, create visualisation notebook.

**Tools:** Claude Code

**Prompt summary:** The AI was asked to audit the existing H8 code against the current H7 model, implement SHAP gating and the attribution-agreement metric, verify reconstruction-share faithfulness numerically, design an operator-trust proxy, and build a notebook with three operator-facing figures.

**Output summary:** The AI rewrote the explanation pipeline to match the current 7-feature autoregressive model, added the faithfulness check, threaded raw lat/lon through the pipeline, implemented the actionability checklist as the operator-trust proxy, and built `notebooks/explanation.ipynb`.

**Accepted / rejected / modified:** Accepted the faithfulness check, SHAP gating, agreement-rate metric, actionability checklist, and mahalanobis rename. Dropped the proposed temporal-localisation metric after confirming DTU has no segment-level labels.

**Paper implication:** Methodology will document reconstruction-share as the primary explanation method, SHAP as a gated cross-check, the four-group operator taxonomy, and the actionability checklist as operator-trust proxy. Assumptions and Constraints will note the lack of per-segment DTU labels.

---

## CW 24 – 10.06.2026

### Decision: Detection threshold

ROC-AUC was already good (0.84), but recall was low. We first checked the score aggregation (mean vs. max vs. top-k vs. 95th percentile of the per-timestep error). It barely changed the result, and max made recall worse, so we kept the mean score.

After that different factors for the gaussian approach as well as different percentiles were tested. The 95th percentile worked best: recall went from 0.29 to 0.60 (15 of 25), F1 0.42, precision 0.32, ROC-AUC unchanged. So we use mean aggregation with the 95th-percentile threshold.

### Decision: Ablation study and recall ceiling

We ran an ablation over the four design choices, retraining one change at a time with a fixed seed. Summarized insights:

- Replacing autoregression with repeat decoder: ROC-AUC drops (0.84 -> 0.82)
- Dropping motion derivatives: PR-AUC drops (0.27 t-> 0.23)
- Adding position: ROC-AUC drops slightly (-0.003)
- Using a wider bottleneck (k=16): ROC-AUC raises marginally (+0.004)

The first two proof our decisions, the second two don't have a high impact and will not be changed to keep the model simpler and prevent overfitting.

We also checked whether recall (0.60) can go higher. The limit is mostly structural: the model only sees kinematics, so anomalies that are positionally odd but kinematically normal cannot be detected - we excluded position on purpose because it lowers overall ROC-AUC. Pushing recall further on only 25 labelled anomalies would risk overfitting the benchmark, so we keep 0.60 and report the position blind spot as a limitation.

### AI Interaction - CW 24

**Task:** Raise recall and pick the detection threshold.

**Tools:** Claude Code

**Summary:** Added a per-timestep error grid and aggregation helpers, compared aggregations on the trained model, then calibrated thresholds on the training scores and tested them on DTU. Also worked out why the three DTU pickle files give different trajectory counts (423 / 521 / 505) and regenerated the results and plots. We kept mean aggregation and switched to the 95th-percentile threshold.

**Paper implication:** Use the 95th-percentile rule as the default instead of mu+k*sigma (which does not fit the skewed scores), report recall 0.60 and F1 0.42 next to ROC-AUC 0.837, and fix the dataset numbers to 521 trajectories / 25 anomalies.

---

## CW 25 – 19.06.2026

### Decision: Comparative Model Exploration and Final Model Choice

After the LSTM-AE pipeline had exceeded the published ROC-AUC baseline, we explored two additional anomaly detection models to test whether the modelling approach could be improved further:

Plain Autoencoder without LSTM
Isolation Forest

The purpose of this comparison was not only to improve detection performance but also to assess whether a simpler or non-neural model could replace the LSTM-AE while still meeting the requirements of both hypotheses.

Both alternative models achieved stronger ROC-AUC than our LSTM-AE, and Isolation Forest achieved the strongest overall ROC-AUC and Best-F1. However, we decided to keep the LSTM-AE as the final model for the project.

There are two main reasons for this decision.

First, the LSTM-AE still performs best under the calibrated threshold used in our main pipeline. Its calibrated F1 score is 0.417, compared with 0.394 for the plain AE and 0.293 for Isolation Forest. Since the calibrated threshold reflects the actual detection setup used in the project, this metric is more relevant for the final deployed pipeline than a post-hoc Best-F1 threshold.

Second, and more importantly, the LSTM-AE is required for the explainability objective in H8. Our second hypothesis depends on extracting time-aware anomaly evidence per feature. The LSTM-AE reconstructs sequential trajectories and allows us to compute reconstruction errors per feature and per timestep. This directly supports our operator-facing explanation pipeline, including identifying what feature group contributed to the anomaly and when the peak abnormal behaviour occurred.

### AI Interaction - CW 25

**Task:** Implement and compare additional anomaly detection models.

**Tools:** ChatGPT

**Prompt summary:** The AI was asked to modify the existing LSTM-AE pipeline into two alternative model variants: a plain Autoencoder without LSTM and an Isolation Forest model. It was also used to adjust the training and cluster execution scripts after the model changes.

**Output summary:** The AI provided updated model, training, evaluation, and main pipeline code for both alternatives. It also helped adapt the HTCondor submission and shell scripts by removing neural-network-specific arguments such as epochs and batch size for Isolation Forest, and replacing them with Isolation Forest parameters such as number of estimators, max samples, and contamination.

**Accepted / rejected / modified:** We accepted the implementation of both alternative models for comparison. However, we rejected replacing the final LSTM-AE with either of the alternatives. The plain AE was rejected as the final model because it lacks explicit temporal modelling. Isolation Forest was rejected as the final model because its explanation pipeline would require more computationally costly SHAP-based tree explanations and would not align as directly with the reconstruction-based H8 explanation method.

**Paper implication:** The paper will include the plain AE and Isolation Forest as comparison models. The results show that both alternatives can improve ROC-AUC, especially Isolation Forest. However, the final methodology will justify retaining the LSTM-AE because it achieves the best calibrated F1 among the tested models and directly supports time-aware, feature-level reconstruction explanations required for the second hypothesis.

## CW 27 - 30.06.2026

### Decision: Bootstrap

To verify our results we added a bootstrap script to estimate the statistical evidence of our results. For this we use the same data as for the evaluation and 2000 bootstrap iterations on randomized variations of the dataset.

### AI Interaction - CW 27

**Task:** Build bootstrap script.

**Tools:** Claude Code

**Prompt summary:** The AI was asked to build a bootstrap script based on our evalutation dataset.

**Output summary:** The AI provided the full script.

**Accepted / rejected / modified:** We accepted the script.

**Paper implication:** The paper will include the results of the bootstrap run to make our results more credible.

---

## CW 27 – 03.07.2026

### Decision: Contribution reframe – explainability over raw detection performance

We repositioned the paper's central claim from "best detector" to "explainable, benchmark-clearing decision-support artifact." The LSTM-AE still exceeds the baseline, which is the empirical anchor for H1, but we no longer claim it beats Isolation Forest on ranking metrics. Instead we argue its value is the intrinsic, faithful, per-feature explanation layer, which a black-box ranker cannot provide. This is argued explicitly in the Discussion.

Rather than downplaying Isolation Forest's stronger ROC-AUC/PR-AUC, we report it transparently in Table 1 and use it to sharpen the argument: IF's ranking edge comes at the cost of a much higher false-positive rate and zero interpretability.

### Decision: Narrowed scope for H2

We scoped our H2 evidence to three functionally-grounded, directly measurable properties – faithfulness, attribution agreement, and information-completeness – following Doshi-Velez and Kim (2017) and Hoffman et al. (2018), who distinguish functionally-grounded from human-grounded evaluation. Every claim we make is directly backed by measured evidence.

### Decision: Structural edits for the 15-page limit

The WITS template enforces a hard 15-page limit, double-spaced throughout including tables, figures, and references. To get there without dropping any review-relevant claim, we restructured:

- Hyperparameter table and RQ/hypothesis table converted to prose.
- Four-variant ablation study condensed to one summary sentence in Modelling Approach, keeping the finding (autoregressive decoder and motion-derivative features confirmed load-bearing).
- Related Work consolidated into one continuous section.
- Formal problem-definition notation replaced with equivalent prose.
- Reference list tightened to citations directly load-bearing for the paper's claims.
- ROC/PR curve figure removed; the ROC-AUC and PR-AUC values remain fully reported in text and Table 1.

### Decision: Reporting the baseline comparison under bootstrap uncertainty

The review flagged that our claim of exceeding the Olesen et al. (2023) baseline reads as a confirmed result in Abstract/Discussion, while our own bootstrap (CW 27, 30.06.2026) gives a 95% CI of [0.745, 0.913] whose lower bound falls below the baseline. We report the point estimate as the primary anchor for H1 because Olesen et al. report no confidence interval of their own, so a like-for-like uncertainty comparison against their number is not possible; the width of our interval is a direct consequence of DTU's small positive class (n=25 anomalies), not evidence of an unstable method. We already disclose this interval in Discussion as a limitation of benchmark size. Going forward, the baseline comparison should be read as directional evidence for H1, not as a statistically confirmed superiority claim.

### Decision: Related Work scope under the hard page limit

The feedback asked for broader coverage of competing neural AIS anomaly detectors and trust-in-automation literature. As noted above, the WITS chairs confirmed no exception to the 15-page, double-spaced limit. Given this constraint, we prioritized citations that directly ground a specific measured construct in the paper (interpretability: Lipton 2018, Miller 2019; operator trust: Lee and See 2004; functionally- vs. human-grounded evaluation: Doshi-Velez and Kim 2017, Hoffman et al. 2018) over survey-style breadth, since citations not tied to a specific claim would cost space without strengthening the argument. This is a deliberate trade-off under a hard page constraint rather than an oversight; a longer version would additionally cite neural AIS detectors beyond Malhotra (2015) and empirical trust-calibration studies in maritime/automation settings.

### Decision: Explicit acknowledgement of the actionability proxy's structural nature

The operator-trust proxy is a checklist count over four fields (what/when/where/why), not an independently measured behavioural outcome: a four-field explanation mechanically answers more checklist items than a single score, by construction. The paper already frames this as functionally-grounded rather than human-grounded evidence (Doshi-Velez and Kim, 2017). We record here explicitly, for our own defense, that the 4x ratio should be read as an information-completeness count, not as evidence of improved operator trust or actionability in practice.

### Decision: Threshold sweep and test-set independence

The diagnostic sweep (`experiments/threshold_sweep.py`) computes ROC-AUC/PR-AUC/F1 for five threshold rules (mu+3sigma, mu+2.5sigma, mu+2sigma, p95_train, p90_train, plus an oracle best-F1 reference) evaluated against DTU, which we then used to decide that p95_train (CW 24, 10.06.2026, "Decision: Detection threshold") was a reasonable rule. We acknowledge this is model-selection-adjacent and creates a grey zone with respect to test-set independence. We mitigate it in two ways: (1) the threshold *value* itself (tau = 17.22) is computed purely from the training-set score distribution, not from DTU scores — DTU labels only informed which *rule family* we chose to report, not the numeric threshold; (2) our headline uncertainty estimate (the bootstrap CI on ROC-AUC/PR-AUC/F1) is computed after this threshold choice and does not re-select the threshold per bootstrap replicate, so it is not inflated by this choice. We treat this as a documented methodological limitation rather than a hidden one, and would run threshold selection on a validation split disjoint from DTU in a longer iteration.

### AI Interaction - CW 27 (03.07.2026)

**Task:** Iteratively review paper drafts against Round-3 reviewer feedback and the WITS 15-page limit, and draft the reframing and shortening edits.

**Tools:** Claude Code

**Prompt summary:** Across multiple sessions, the AI was given each new paper export (PDF) and asked to check it against the reviewer feedback and against the previous export, verify page count, catch factual/reference inconsistencies introduced by shortening, and propose paste-ready text edits to reach 15 pages without dropping review-relevant content.

**Output summary:** The AI proposed and verified the reframe (explainable artifact vs. best detector), the narrowed H2 scope, the construct-definition paragraph, and the structural cuts listed above. It also caught and flagged concrete errors introduced during editing (a dangling citation, an orphaned reference, a broken figure cross-reference) before submission.

**Accepted / rejected / modified:** Accepted the reframe, the narrowed H2 scope, the construct definitions, and the structural cuts. The team decided independently to remove the ROC/PR curve figure to close the remaining page gap. All flagged reference/citation errors were fixed.

**Paper implication:** Abstract, Discussion, and Conclusion reflect the explainability-first framing; Related Work carries the construct definitions; Explanation Results and Discussion carry the narrowed H2 language; Methodology and References reflect the space-driven structural cuts.
