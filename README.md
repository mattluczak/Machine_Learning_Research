# Benchmarking and Interpretability of Tabular Foundation Models

Undergraduate machine learning research conducted at the University of Notre Dame under the guidance of Dr. Tiffany Tang.

This project investigates the predictive performance and interpretability of tabular foundation models through controlled simulation experiments, comparing their performance against conventional machine learning approaches.

## Research Questions

1. How do tabular foundation models compare against conventional machine learning models across varying experimental conditions?
2. When a model fails to correctly identify relevant features, does the failure originate from the predictive model or the interpretability method?

## Research Progress

| Research Phase | Status |
| --- | --- |
| Comparative Model Benchmarking | Experiments developed and conducted |
| Investigation of Model vs. Interpretability Errors | Future research |

The current repository contains the computational experiments developed to investigate the first research question. Future development will focus on the second research question.

## Phase 1: Comparative Model Benchmarking

### Models

The current experimental framework compares three tabular foundation models against XGBoost, a conventional gradient-boosted tree model.

| Model | Model Type |
| --- | --- |
| TabICL | Tabular Foundation Model |
| TabDPT | Tabular Foundation Model |
| Kumo | Tabular Foundation Model |
| XGBoost | Gradient-Boosted Decision Trees |

### Experimental Design

Models are evaluated using synthetic tabular datasets in which the underlying data-generating process and relevant predictors are known.

This allows for controlled comparisons across different experimental conditions without relying exclusively on observational datasets.

The experimental framework examines variations in:

- Response noise variance
- Predictor correlation
- Linear and nonlinear relationships
- Relevant and irrelevant predictors
- Feature interactions
- Continuous and binary predictors

Experiments are repeated across multiple replicates to reduce dependence on individual train-test splits and random noise realizations.

### Synthetic Datasets

The current implementation includes two primary synthetic regression settings:

- **Simulation 1:** A linear relationship involving two relevant predictors and additional irrelevant features.
- **Simulation 2:** A more complex nonlinear relationship incorporating polynomial terms, trigonometric functions, binary predictors, indicator functions, and feature interactions.

Because the true relevant features are known, these simulations allow predictive performance and feature importance to be evaluated within the same experimental framework.

### Evaluation Metrics

| Metric | Description |
| --- | --- |
| R² | Measures predictive performance on held-out test data. |
| Top-k Accuracy | Measures the proportion of truly relevant predictors identified among the top-k ranked features. |
| Rank Sum | Measures the combined ranking positions of truly relevant predictors, with lower values indicating better recovery. |

Feature rankings are primarily derived from mean absolute SHAP values.

Additional interpretability diagnostics implemented in the experimental framework include:

- SHAP feature importance plots
- SHAP beeswarm plots
- Individual Conditional Expectation (ICE) plots
- Leave-One-Covariate-Out (LOCO) analysis

### Baseline Experimental Configuration

The following settings reflect the V7.5 implementation and can be modified within the script.

| Parameter | Value |
| --- | --- |
| Observations per Dataset | 500 |
| Total Predictors | 10 |
| Test Set Proportion | 50% |
| Experimental Replicates | 10 |
| Observations Explained with SHAP | 100 per fitted model |
| Noise Variance Levels | 0.25, 0.50, 1.00, 2.00, 4.00 |
| Predictor Correlation Levels | 0.0, 0.2, 0.4, 0.6, 0.8 |

## Phase 2: Investigating Interpretability Errors

The next phase of the research will investigate the relationship between predictive accuracy and interpretability accuracy.

When a predictive model fails to recover the relevant features of a known data-generating process, there are multiple possible explanations:

- The predictive model failed to learn the underlying relationships.
- The interpretability method failed to accurately characterize the learned relationships.
- Both the predictive model and interpretability method contributed to the error.

Future experiments will aim to distinguish between these possibilities through controlled comparisons of model predictions, known ground truth, and feature importance estimates.

Potential research directions include:

- Evaluating interpretability methods against known data-generating functions.
- Comparing SHAP with alternative feature importance methods.
- Examining the relationship between predictive performance and feature recovery.
- Studying the effects of correlated predictors on feature attribution.
- Investigating computationally efficient alternatives to SHAP.

## Repository Structure

| Files | Description |
| --- | --- |
| `Python_Practice-V1.py` and `Python_Practice-V2.py` | Initial exploratory implementations. |
| `Python_Practice-V3-SimData.py` and `Python_Practice-V4-SimData.py` | Development of synthetic data experiments. |
| `Python_Practice-V5-NewModel.py` | Iteration of the model comparison framework. |
| `Python_Practice-V6-RepeatSimulations.py` | Repeated simulation experiments. |
| `Python_Practice-V7*-Streamlined.py` | Streamlined experimental framework and subsequent experimental variations. |
| `submit_job.sh` | Cluster job submission script for Notre Dame's Center for Research Computing (CRC). |

Earlier versions are retained to document the development of the experimental methodology.

The latest version is `Python_Practice-V7.5-Streamlined.py`.

## Technologies

- Python
- NumPy
- pandas
- Matplotlib
- scikit-learn
- PyTorch
- XGBoost
- shapiq
- TabICL
- TabDPT
- Kumo (SDM)

## Getting Started

Clone the repository:

```bash
git clone https://github.com/mattluczak/Machine_Learning_Research.git
cd Machine_Learning_Research
```

The Python environment must include the dependencies imported by the selected experimental script, including the relevant foundation model packages.

### Running the Experiments

Experimental settings are defined near the beginning of each Python script.

To run the latest experimental implementation:

```bash
python Python_Practice-V7.5-Streamlined.py
```

For a shorter preliminary test, set `RUN_SMOKE_TEST_ONLY = True` and select the desired model and simulation using the corresponding settings.

### High-Performance Computing

The experimental framework supports computational execution through Notre Dame's Center for Research Computing.

The provided job script is configured for Grid Engine and requests GPU resources. Users will need to adapt the environment path, scheduler settings, and notification settings to their own computing environment.

For example:

```bash
qsub -N tabular_benchmark submit_job.sh Python_Practice-V7.5-Streamlined.py model_outputs_benchmark_001
```

**Important:** The job script clears the specified output directory before beginning execution. Always use a new, dedicated output directory to avoid overwriting previous experimental results.

## Experimental Outputs

The framework generates:

- Predictive performance visualizations
- Feature ranking accuracy visualizations
- SHAP feature importance plots
- Replicate-level experimental results
- Aggregated experimental results

The primary CSV outputs are:

- `sweep_runs.csv`: Individual model evaluations across experimental configurations and replicates.
- `sweep_summary.csv`: Aggregated performance and feature recovery metrics.

Detailed interpretability plots are generated when the corresponding execution setting is enabled.

## Contributors

- Matthew Luczak, Undergraduate Research Assistant
- Dr. Tiffany Tang, Faculty Research Advisor

University of Notre Dame

## Research Status

This repository represents an ongoing undergraduate research project. Experimental methods, model configurations, and research directions may evolve as the investigation progresses.
