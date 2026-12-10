# CRSS Accident Severity Prediction

A Rutgers University CS210 course project that integrates the 2024 NHTSA Crash Report Sampling System (CRSS) data to predict whether a recorded traffic crash involves an injury or fatality. The project combines relational database design, SQL-based data cleaning and feature engineering, machine learning, and model interpretation.

The final XGBoost model achieves a **held-out ROC AUC of 0.8067** and **recall of 75.43%**. The project also investigates whether a small set of intuitive risk factors is sufficient for injury classification through a feature ablation study.

## Research Question

How well can roadway conditions, environmental factors, vehicle characteristics, and participant information predict whether a recorded traffic crash involves injuries or fatalities?

## Dataset and Database

**Source:** National Highway Traffic Safety Administration (NHTSA), Crash Report Sampling System (CRSS), 2024.

Three source tables are imported into a SQLite database and linked through `CASENUM` (crash identifier). Vehicle and person records are aggregated to the crash level before integration to avoid duplicating crashes.

| Source table | Unit of observation | Example information |
|---|---|---|
| Accident | Crash | Time, weather, lighting, roadway context, maximum injury severity |
| Vehicle | Vehicle within a crash | Vehicle type, model year, speed limit, road characteristics, vehicle weight class |
| Person | Participant within a crash | Age, person type, sex, restraint information |

The integrated dataset contains **50,781 crashes**, **57 candidate features**, a crash identifier, and a binary target. After reviewing feature availability and redundancy, 54 original features are retained for the final model.

### Target Definition

| Original `MAX_SEV` | Binary target | Meaning |
|---|---:|---|
| 0 | 0 | No recorded injury |
| 1–5 | 1 | Recorded injury or fatality |
| 6, 8, 9 | Excluded | Insufficient or ineligible severity information |

The task is binary injury classification, not prediction of individual injury severity levels. Person-level injury severity is used to validate the crash-level target and is excluded from the predictors. The final dataset contains 26,049 positive and 24,732 negative cases.

## Methodology

1. **Database creation:** Create relational tables and lookup tables in SQLite, import the original CSV files, and validate primary and foreign keys.
2. **Data cleaning:** Interpret special codes, define the binary target, synchronize filtering across tables, and check label consistency.
3. **Feature engineering:** Use SQL joins and aggregations to construct crash-level counts, ratios, numerical summaries, and indicators.
4. **Preprocessing:** Review potential leakage and feature availability; use model-specific preprocessing pipelines for categorical, numerical, and missing values.
5. **Baseline modeling:** Compare a majority-class classifier, logistic regression, and XGBoost using stratified 10-fold cross-validation.
6. **Feature redundancy reduction:** Review correlated and redundant features, reducing the modeling feature set from 56 to 54.
7. **Hyperparameter tuning:** Optimize XGBoost with 40 Optuna trials using mean cross-validation ROC AUC.
8. **Threshold optimization:** Compare classification thresholds using out-of-fold (OOF) predictions. Select 0.42 to meet a development recall target of at least 75% while retaining reasonable precision.
9. **Final evaluation:** Refit the models on the complete training set and evaluate them on the held-out test set.
10. **Model interpretation and ablation:** Compare gain, permutation importance, and SHAP; investigate whether the three leading predictors alone explain the model's performance.

### Evaluation Design

- Stratified 80/20 split: 40,624 training crashes and 10,157 held-out test crashes.
- Stratified 10-fold cross-validation on the training set (random state 42).
- Preprocessing is fitted within each training fold to avoid validation leakage.
- Feature selection, hyperparameter tuning, and threshold selection use training data only.
- ROC AUC is the primary model-selection metric; average precision, accuracy, precision, recall, and F1 are also reported.

## Results

### Held-out Test Performance

| Model | ROC AUC | Average Precision | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority class | 0.5000 | 0.5129 | 0.5129 | 0.5129 | 1.0000 | 0.6781 |
| Logistic regression | 0.7762 | 0.8227 | 0.7016 | 0.7770 | 0.5866 | 0.6685 |
| Default XGBoost | 0.7995 | 0.8365 | 0.7157 | 0.7589 | 0.6532 | 0.7021 |
| Tuned XGBoost (0.50) | **0.8067** | **0.8426** | 0.7216 | 0.7784 | 0.6392 | 0.7019 |
| **Final XGBoost (0.42)** | **0.8067** | **0.8426** | 0.7102 | 0.7025 | **0.7543** | **0.7275** |

Hyperparameter tuning improves test ROC AUC from 0.7995 to 0.8067 and reduces the training-to-test AUC gap from 0.0956 to 0.0449. The tuned model's mean cross-validation AUC of 0.8085 is close to its held-out test AUC.

Lowering the threshold from 0.50 to 0.42 reduces false negatives from **1,880 to 1,280** (31.9% fewer missed injury crashes), at the cost of 716 additional false positives. ROC AUC and average precision remain unchanged because the predicted scores are the same.

### Model Interpretation

Gain-based importance, permutation importance, and SHAP identify a consistent set of leading predictors, including:

- Pedestrian and cyclist involvement and motorized-cycle ratio.
- Number of people and vehicles involved in the crash.
- Maximum lane count and speed limit.
- Recorded restraint none/not-applicable ratio.

SHAP dependence and local explanation plots are used to examine prediction direction and individual cases. These results describe predictive associations, not causal effects.

An exploratory feature ablation study found that the top three predictors alone achieved a mean CV ROC AUC of 0.6444, compared with 0.7952 using the remaining 51 features and 0.8085 using all 54 features. This highlights the additional predictive value of integrating different crash, vehicle, and participant characteristics, although some remaining features may indirectly capture information about the removed predictors.

## Project Structure

The completed workflow is organized as follows. Data and result files are generated locally; notebook numbering follows the project workflow.

```text
CRSS-Accident-Severity-Prediction/
├── data/
│   ├── raw/
│   │   ├── accident.csv
│   │   ├── vehicle.csv
│   │   ├── person.csv
│   │   └── nhtsa_crss_2024.db
│   └── processed/
│       └── crash_full_dataset.csv
├── notebooks/
│   ├── 01_database_creation.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_feature_aggregation.ipynb
│   ├── 04_exploratory_data_analysis.ipynb
│   ├── 05_model_preprocessing.ipynb
│   ├── 06_baseline_modeling.ipynb
│   ├── 07_redundancy_reduction.ipynb
│   ├── 08_hyperparameter_tuning.ipynb
│   ├── 09_threshold_optimization.ipynb
│   ├── 10_final_evaluation.ipynb
│   ├── 11_model_interpretation.ipynb
│   ├── 12_additional_analysis.ipynb
│   ├── preprocessing.py
│   └── reproducibility.py
├── results/
│   ├── eda_graph/
│   ├── baseline/
│   ├── redundancy/
│   ├── tuning/
│   ├── threshold/
│   ├── final_evaluation/
│   ├── interpretation/
│   └── additional_analysis/
├── .gitignore
├── requirements.txt
└── README.md
```

`preprocessing.py` provides shared feature definitions, data loading, train/test splitting, cross-validation, and model-specific preprocessing functions. Notebook 12 is supplementary; it does not change the final model.

## Setup and Reproduction

### 1. Install dependencies

Use Python 3.13.12 to match the reported modeling runs. Create a virtual environment from the project root.

```bash
python -m venv .venv
```

Activate it in PowerShell or in a macOS or Linux shell.

```powershell
.venv\Scripts\Activate.ps1
```

```bash
source .venv/bin/activate
```

Install the project dependencies.

```bash
python -m pip install -r requirements.txt
```

SQLite is available through Python's built-in `sqlite3` module. The dependency list pins the versions recorded for modeling and interpretation. An environment on a different platform may produce small numerical differences when refitting.

### 2. Prepare the data

Obtain the 2024 CRSS Accident, Vehicle, and Person CSV files from NHTSA and place them in `data/raw/` using the lowercase filenames shown above. Open Jupyter with `python -m notebook` from the project root, or open the project in VS Code and select the environment created above. Run Notebooks 01, 02, and 03 in order to generate the SQLite database and integrated CSV. [NHTSA 2024 CRSS download](https://www.nhtsa.gov/file-downloads?p=nhtsa%2Fdownloads%2FCRSS%2F2024%2F)

If `data/raw/nhtsa_crss_2024.db` already contains the `crash_full_dataset` table, proceed directly to model evaluation. To rebuild from raw data, move or back up the existing database before running Notebook 01. Notebook 01 stops when downstream tables are present.

To regenerate the exploratory figures, run Notebook 04 after Notebook 03 creates `data/processed/crash_full_dataset.csv`. If the CSV is already available, run Notebook 04 directly. Figures are saved to `results/eda_graph/`.

### 3. Reproduce the reported results

Leave `CRSS_RUN_DIR` unset. Run Notebook 10 using the committed feature list, Trial 38 hyperparameters, OOF predictions, and 0.42 threshold. The notebook refits the models, evaluates the original test split, and saves the final pipeline under `results/final_evaluation/`. You can skip Notebooks 05–09 because their required outputs are already in the repository.

Run Notebook 11 after Notebook 10 to regenerate the interpretation results. Run Notebook 12 to regenerate the supplementary ablation results. The committed `results/final_evaluation/test_predictions.csv` also supports checking the reported metrics without fitting a model.

### 4. Optional fresh hyperparameter search

Set `CRSS_RUN_DIR` in the shell before starting Jupyter. Use a new directory for each fresh search. Paths are relative to the project root.

```powershell
$env:CRSS_RUN_DIR = "results/retune/run-01"
python -m notebook
```

```bash
export CRSS_RUN_DIR=results/retune/run-01
python -m notebook
```

1. Run Notebook 08. It uses the committed redundancy results and saves a new Optuna study and tuning outputs in the chosen run directory. Reuse that directory to resume the same study. A resumed search may follow a different sequence from an uninterrupted search.
2. Run Notebook 09 and review the OOF strategy table. Enter the chosen `SELECTED_THRESHOLD` in the export cell, update `SELECTION_STRATEGY` if you chose a different strategy, and rerun that cell. The saved configuration records this run's OOF metrics and the threshold choice.
3. Run Notebook 10 in the same session. Notebooks 11 and 12 can also use this run's results. Their outputs go to the chosen directory.

To switch back to the report, clear `CRSS_RUN_DIR` (`Remove-Item Env:CRSS_RUN_DIR` in PowerShell or `unset CRSS_RUN_DIR` in bash) and relaunch Jupyter.

## Future Improvements

- **Cross-year validation:** Extend the dataset to include additional CRSS years and evaluate the model on more recent, unseen crash records.
- **Feature engineering:** Explore additional crash and vehicle characteristics, refine the treatment of missing and not-applicable restraint records, and investigate correlated features.
- **Model performance:** Explore probability calibration and alternative classification strategies to further reduce missed injury crashes while maintaining reasonable precision.
- **Further ablation analysis:** Examine groups of related features and optimize feature-subset models separately to better understand their incremental predictive value.
- **Population-level analysis:** Incorporate CRSS survey weights and sampling design to support more representative estimates of traffic injury patterns.
- **Broader applications:** Explore a separate model using only information available before a crash to investigate pre-crash risk prediction.

## Tools and Technologies

Python · SQLite · SQL · pandas · NumPy · scikit-learn · XGBoost · Optuna · SHAP · Matplotlib · Jupyter Notebook · Git
