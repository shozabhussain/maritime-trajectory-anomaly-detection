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
