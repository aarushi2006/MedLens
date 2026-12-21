# MedLens — A Three-Stage Machine Learning Framework for Kidney Injury Risk and Outcome Prediction

MedLens is an undergraduate research prototype. The app uses ordinary or class-weighted logistic regression. A separate benchmark compares 13 model configurations for 14-day AKI progression. The three stages are conceptual clinical contexts, NOT a linked patient trajectory. Seven independent binary classifiers use three separate clinical cohorts. Do not merge the cohorts or interpret their AUCs as a controlled head-to-head comparison. No clinical deployment or treatment recommendations.

## Quick start (Python 3.11 or 3.12)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py
streamlit run app.py
```

On Windows use `.venv\Scripts\activate` instead. Saved models are included. The terminal demo runs all seven outcomes with illustrative training medians/modes; the dashboard has a combined results view and editable inputs by module. Scores of weighted classifiers are not calibrated patient risks. Streamlit is optional for training and command-line predictions.

To reproduce training and charts:

```bash
python train.py
python plot_results.py
```

For custom input, supply a JSON object containing all named features from the relevant `models/<target>.json` file: `python predict.py --target postoperative_aki --input patient.json`.

## Clinical modules

1. **VitalDB:** preoperative prediction of creatinine-defined postoperative AKI. Source: https://physionet.org/content/vitaldb/1.0.0/ (clinical_data.csv, lab_data.csv and dictionaries). From 6,388 surgical cases, include adults with positive preoperative creatinine and at least one valid positive postoperative creatinine measurement within seven days after operation end. Positive label: rise of at least 0.3 mg/dL within 48 hours after operation end, or at least 1.5 times preoperative creatinine within seven days. This is an approximate creatinine-only definition, not full KDIGO adjudication; urine-output criteria and missing follow-up are not captured. 3,952 eligible cases, 3,782 patients, 295 positives. 23 explicit preoperative features; no intraoperative or postoperative features used for prediction. Patient-grouped 5-way split (one fold held out: 791 cases; 3,161 training); four-fold patient-grouped training cross-validation.
2. **KAT-AKI:** four existing 14-day targets: AKI progression, dialysis, mortality and composite. Original user-provided MedLens CSV splits, 4,003 records; 2,802 training, 600 validation, 601 test. Ten original baseline features. Composite is an independent classifier, not an average of three predictions. The original split has been inspected previously.
3. **CRRT:** mortality at 28 and 90 days after CRRT initiation; 1,144 records, 33 candidate initiation/baseline predictors. Source: https://datadryad.org/dataset/doi:10.5061/dryad.6v0j9 (converted CSV from provided XLS). Outcome labels, survival times, 24-hour phosphate information and CRRT dose excluded, as is a redundant phosphate group. The data dictionary places the 2-hour urine-output feature at initiation; if it actually reflects future monitoring, it must be excluded in a strictly instantaneous deployment. Separate stratified 80:20 split per target; five-fold training cross-validation.

## Methodology for the seven original models

Median imputation for numeric features, most-frequent imputation for categories, standardization of numerical features, one-hot encoding for categorical features. All transformations fitted inside each training fold. Logistic Regression with C=1, L2 regularization, ordinary and balanced class-weight options. Select by Average Precision on validation (KAT-AKI) or out-of-fold training scores (VitalDB/CRRT). Select F1-maximizing threshold on those same development predictions, then fit the selected pipeline on the training partition and evaluate the historical held-out split. No synthetic data or advanced models. These historical test partitions have been examined in earlier experiments, so results are exploratory. No external validation.

## Comparing models for 14-day AKI progression

GitHub Actions runs the regression suite on pull requests to `main` and pushes to `main`. The tests use synthetic records. Run these commands from the repository root with the quick-start environment active.

```bash
python -m unittest discover -v
python aki_benchmark.py
python aki_benchmark.py --nested --evaluate --export
```

The default command reads only the training and validation files. `--nested` adds an outer cross-validation loop. `--evaluate` reads the historical test file after model selection and writes [aggregate results](results/aki_progression_benchmark.json). `--export` saves the selected model and the balanced logistic control with their thresholds under `artifacts/aki_progression14/<model>/`. The app and `predict.py` continue to use the original seven models. Only load locally trusted joblib files.

### Selection and leakage checks

- Pool the 2,802 training and 600 validation records for development. The 3,402 rows include 450 positives and 3,364 distinct baseline profiles. Use only the ten original baseline features. Exclude identifiers, allocation, treatment and other outcomes from model inputs.
- Reject duplicate record IDs within and across splits. Keep identical baseline profiles in the same fold with stratified grouped five-fold cross-validation repeated with seeds 42, 43 and 44. Fit imputation, encoding, scaling and nonlinear transforms separately inside each training fold.
- Compare 13 configurations spanning ordinary and balanced logistic regression, nonlinear logistic variants, random forests, Extra Trees, histogram gradient boosting and three soft-voting blends. Average each row's three out-of-fold scores. Pick the threshold maximizing development F1 for each candidate, then maximize the sum of F1 and ROC-AUC with average precision breaking ties. These development scores are used for selection.
- Fit the selected model and a prespecified balanced logistic control on all development rows. Evaluate each with its own frozen threshold. Replay the historical baseline separately with its original training rows and validation threshold.
- In the nested check, repeat the whole selection procedure inside each of five outer training folds (outer seed 2026). On pooled outer predictions, selection scored **0.2563 F1 and 0.5848 ROC-AUC** versus **0.2630 and 0.5884** for the balanced logistic control. Different folds selected different configurations.

### Historical test results

The selected blend averages a random forest and logistic regression with a Yeo-Johnson transform on age and baseline creatinine. The historical test split contains 601 records with 81 positives.

| Model | Threshold | F1 | ROC-AUC | Average precision | True positives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original balanced logistic | 0.54529 | 0.2739 | 0.6157 | 0.1905 | 33 | 127 |
| Balanced logistic refit | 0.52400 | 0.2918 | 0.6156 | 0.1896 | 41 | 159 |
| Development-selected blend | 0.14078 | 0.2475 | 0.6024 | 0.1740 | 37 | 181 |

The refit detected eight more positives at the cost of 32 more false positives. Its paired 95% bootstrap intervals for the change versus the original span zero for F1 (−0.0200 to +0.0641) and ROC-AUC (−0.0121 to +0.0115). These intervals use 1,000 paired resamples of test rows with fixed predictions and seed 42. They omit training and selection uncertainty.

The test split has been examined in earlier work. Record IDs are unique, but patient identity cannot be established from these files. As a sensitivity check, excluding the 24 test rows with a matching development profile leaves 577 records and 77 positives. F1 and ROC-AUC were 0.2667 and 0.6143 for the original, 0.2868 and 0.6161 for the refit, and 0.2473 and 0.6067 for the blend. Matching profiles can belong to different people. These exploratory results do not establish an improvement on independent patients or justify replacing the default model.

## Results

See `results/comparison.csv` for all metrics, thresholds and confusion counts, `results/candidate_selection.csv` for both variants, and per-target prediction CSVs for reproducibility. ROC-AUC measures ranking, not accuracy. Average Precision depends strongly on positive prevalence. The results are for different endpoints and cohorts. In particular, the KAT-AKI dialysis model has only six test positives and very low precision; the composite F1-selected threshold has high false-positive burden. Do not claim clinical usefulness from high recall alone.

## Files

- `train.py`: cohort construction, preprocessing, training and evaluation
- `predict.py`: saved-model command-line demo and reusable prediction function
- `app.py`: optional unified Streamlit interface
- `plot_results.py`: ROC-AUC and precision-recall plots
- `data/`: source CSVs and VitalDB dictionaries
- `models/`: seven serialized Logistic Regression pipelines and input specifications
- `results/`: measured results, predictions and figures

## Deployed Model
https://medlens-ka5bhatjfnrgb5akmhhddv.streamlit.app/

