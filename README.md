# MedLens — A Three-Stage Machine Learning Framework for Kidney Injury Risk and Outcome Prediction

An undergraduate research prototype using only Logistic Regression (ordinary or class-weighted). The three stages are conceptual clinical contexts, NOT a linked patient trajectory. Seven independent binary classifiers use three separate clinical cohorts. Do not merge the cohorts or interpret their AUCs as a controlled head-to-head comparison. No clinical deployment or treatment recommendations.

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

## Basic ML methodology

Median imputation for numeric features, most-frequent imputation for categories, standardization of numerical features, one-hot encoding for categorical features. All transformations fitted inside each training fold. Logistic Regression with C=1, L2 regularization, ordinary and balanced class-weight options. Select by Average Precision on validation (KAT-AKI) or out-of-fold training scores (VitalDB/CRRT). Select F1-maximizing threshold on those same development predictions, then fit the selected pipeline on the training partition and evaluate the historical held-out split. No synthetic data or advanced models. These historical test partitions have been examined in earlier experiments, so results are exploratory. No external validation.

## Results

See `results/comparison.csv` for all metrics, thresholds and confusion counts, `results/candidate_selection.csv` for both variants, and per-target prediction CSVs for reproducibility. ROC-AUC measures ranking, not accuracy. Average Precision depends strongly on positive prevalence. The results are for different endpoints and cohorts. In particular, the KAT-AKI dialysis model has only six test positives and very low precision; the composite F1-selected threshold has high false-positive burden. Do not claim clinical usefulness from high recall alone.

### Reproduce the 14-day AKI progression evaluation

After installing the quick-start requirements, run this command from the repository root.

```bash
python reproduce_aki_progression.py
```

The script refits the KAT-AKI preprocessing and weighted logistic regression on the 2,802 records in `data/real_train.csv`. It uses the ten features and decision threshold recorded in `models/aki_progression14.json`. The original training run selected the model variant and threshold on the separate 600-record validation split. This replay keeps those choices fixed.

On the historical test split, the script checks each score and classification against `results/aki_progression14_predictions.csv`, then compares the metrics and confusion counts with `results/comparison.csv`. A mismatch exits with an error. It only reads the tracked artifacts.

| Held-out records | Positives | ROC AUC | Average precision | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 601 | 81 | 0.615681 | 0.190535 | 0.273859 |

At the stored threshold of approximately 0.5453, the model identified 33 of 81 progression cases, missed 48, and flagged 127 of 520 negative cases. These results describe this previously examined test split.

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

