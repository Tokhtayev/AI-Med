# AI-Med

AI-Med is an English and Uzbek Streamlit lab for learning how health datasets, model training, and assessment interact. It provides educational demonstrations and does not give medical diagnoses or guide care.

| Module | Available in this branch | Assessment output |
| --- | --- | --- |
| Diabetes | BRFSS 2015 model, data explorer and assessment. | Class from a cross-sectional survey indicator. |
| Heart Disease | UCI Cleveland model, data explorer and assessment. | Recorded Cleveland class for a sample clinical profile. |
| Obesity | NHANES 2017–2018 model and adult BMI calculator. | BMI category from example height and weight, or a separate model of the measured BMI category. |
| Breast Cancer | Working Wisconsin Diagnostic Breast Cancer exploration, model lab and sample assessment. | Benign or malignant class for a sample from a breast mass. |

## Screenshots

### English dashboard in light mode

![AI-Med desktop dashboard in English with four module cards and the breast cancer dataset overview](docs/screenshots/dashboard-light.png)

### Uzbek model lab in dark mode

![AI-Med model lab in Uzbek with NHANES model comparison, aggregate holdout metrics, and a confusion matrix](docs/screenshots/model-lab-dark-uzbek.png)

### Mobile assessment

![AI-Med mobile view showing the model output for a built-in breast cancer demonstration case](docs/screenshots/assessment-mobile.png)

## Run locally

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To run the automated checks:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
```

Use the sidebar to change the language or appearance. Each module has an overview, training data explorer, model lab, and assessment. Assessments use example values. The app does not collect names, ask for medical records, save submitted values, or cache personal inputs. Streamlit session state and the browser hold widget values during a session. The hosting platform can have its own operational logs. Do not enter personal or clinical records.

## Datasets and manual downloads

The repository's original CSVs are historical fixtures. Their checksums are covered by tests. Neither file is used by an assessment, the data explorer, or a performance report.

The checked-in releases let the dashboard run without source downloads. To reproduce training, retrieve the originals from the publishers and keep them under the Git-ignored `data/verified/`. See the [dataset record](docs/DATASETS.md) for provenance, source terms, integrity checks, fingerprints, and cohort limitations. The `--terms-reviewed` flag records your review of the applicable terms.

### Diabetes · CDC BRFSS 2015

Download the full distribution from the [UCI dataset page](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) or the [official archive](https://archive.ics.uci.edu/static/public/891/cdc+diabetes+health+indicators.zip). Save `cdc_diabetes.csv` in `data/verified/`. The loader also accepts the full binary `diabetes_binary_health_indicators_BRFSS2015.csv` filename and validates its labels and row counts. It rejects the balanced and three-class versions.

```bash
python -m scripts.train diabetes --source data/verified/cdc_diabetes.csv --terms-reviewed
```

### Heart Disease · Cleveland

Download the [UCI Heart Disease archive](https://archive.ics.uci.edu/static/public/45/heart+disease.zip). Extract `processed.cleveland.data` into `data/verified/` and keep its original `?` missing-value markers.

```bash
python -m scripts.train heart --source data/verified/processed.cleveland.data --terms-reviewed
```

### Obesity · NHANES 2017–2018

Download the [demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt), [body measures](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.xpt), and [physical activity](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/PAQ_J.xpt) files. Save them in `data/verified/nhanes/` as `DEMO_J.XPT`, `BMX_J.XPT`, and `PAQ_J.XPT`. Use those three files alone to reproduce the checked-in release. The loader can also evaluate across cycles if all three corresponding 2015–2016 files are supplied, which produces a different release.

```bash
python -m scripts.train obesity --source data/verified/nhanes --terms-reviewed
```

The separate [adult BMI calculator](https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html) uses entered example height and weight. The model uses age, recorded sex and activity to estimate a dataset class. Its features exclude all measures used to define the BMI target.

### Breast Cancer · Wisconsin Diagnostic

Use the dataset distributed by the pinned scikit-learn release. The [scikit-learn description](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset) documents 569 cases and 30 measurements of cell nuclei in digitized images of fine-needle aspirates. Attribute the source to W. H. Wolberg, W. N. Street, and O. L. Mangasarian, [UCI DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). UCI lists the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [UCI record](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) and [ZIP](https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip) identify the original release. The workspace verified the scikit-learn publisher description and bundled dataset. Its direct connection to UCI was denied.

```bash
python -m scripts.train breast
```

The trainer maps the scikit-learn malignant class to positive. The assessment uses held-out examples and shows a model class. The dataset describes a sampled breast mass and cannot support a symptom checker, a personal probability of cancer, screening, or a different cancer type.

## Evaluation and reproducibility

Training uses seed 42, a reserved holdout, and five training folds. Diabetes groups identical predictor profiles. NHANES splits whole masked survey strata within the 2017–2018 cycle. Cleveland and Wisconsin use stratified holdouts. Numeric imputation and scaling, categorical missing-value handling and encoding, and the NHANES activity feature stay inside each pipeline. No evaluation rows are resampled.

The highest mean training-fold ROC-AUC among candidate classifiers selects the model. The new releases set the teaching threshold by maximizing F1 on training-fold predictions. Wisconsin retains its original 0.50 threshold. ROC-AUC and average precision describe score ranking across thresholds. The displayed precision, recall, and F1 apply to the selected threshold. Held-out permutation importance measures how much shuffling an input changes ROC-AUC.

### Measured holdout results

All four releases selected logistic regression. Accuracy, precision, recall, and F1 use the positive class and threshold defined for each dataset.

| Module | Training | Holdout | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diabetes | 202,941 | 50,739 | 0.204 | 0.787 | 0.349 | 0.612 | 0.444 | 0.805 | 0.365 |
| Heart Disease | 242 | 61 | 0.454 | 0.869 | 0.813 | 0.929 | 0.867 | 0.959 | 0.953 |
| Obesity | 4,066 | 1,054 | 0.313 | 0.440 | 0.415 | 0.937 | 0.576 | 0.587 | 0.491 |
| Breast Cancer | 455 | 114 | 0.500 | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 | 0.994 |

The obesity model had 563 false positives among 627 negatives. It is useful for teaching the tradeoff between precision and recall. Diabetes had 8,084 false positives and 2,742 false negatives. Neither survey evaluation uses population weights. Cleveland and Wisconsin are small historical cohorts. The scores are uncalibrated and the app displays educational dataset classes only.

Each release records training summaries, source and artifact hashes, and a fitted pipeline. Use Joblib artifacts only from this repository or a trusted build because loading them can execute Python code.

## Prepare Streamlit Community Cloud

After review and explicit approval to deploy, create an app in [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud). Select the GitHub repository, the reviewed branch, and `app.py`. Choose Python 3.12 in Advanced settings. The repository pins runtime dependencies and includes all four fitted releases, so the service can start without downloading datasets, training, or requiring secrets.

Verify both languages, light and dark appearance, all four assessment flows, the obesity calculator, and the unavailable state for a missing artifact after deployment. Hosting resources, uptime, and access controls depend on the platform. This branch has not been deployed.

The app uses Streamlit's native controls and session state. Dataset loaders live in `aimed/datasets.py`, training in `aimed/learning.py` and `scripts/train.py`, and interface copy and model explanations in `aimed/catalog.py`, `aimed/dashboard.py`, and `aimed/education.py`.
