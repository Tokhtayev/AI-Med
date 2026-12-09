# AI-Med

AI-Med is an English and Uzbek Streamlit lab for learning how health datasets, model training, and assessment interact. It provides educational demonstrations and does not give medical diagnoses or guide care.

| Module | Available in this branch | Assessment output |
| --- | --- | --- |
| Diabetes | Dataset preparation and training workflow. Requires the official BRFSS 2015 binary source. | Class from a cross-sectional survey indicator. |
| Heart Disease | Dataset preparation and training workflow. Requires the UCI Cleveland source. | Recorded Cleveland class for a sample clinical profile. |
| Obesity | Adult BMI calculator. The model requires both NHANES cycles below. | BMI category from example height and weight, or a separate model of the measured BMI category. |
| Breast Cancer | Working Wisconsin Diagnostic Breast Cancer exploration, model lab and sample assessment. | Benign or malignant class for a sample from a breast mass. |

## Screenshots

### English dashboard in light mode

![AI-Med desktop dashboard in English with four module cards and the breast cancer dataset overview](docs/screenshots/dashboard-light.png)

### Uzbek model lab in dark mode

![AI-Med model lab in Uzbek with model comparison, aggregate holdout metrics, and a confusion matrix](docs/screenshots/model-lab-dark-uzbek.png)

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

The published-source downloads for diabetes, heart and obesity were blocked in the implementation environment. To run them locally, download from the publishers, review the reuse terms for the exact release, and keep the raw files under the Git-ignored `data/verified/`. The trainer validates the expected names and schema, records source SHA-256 checksums, and requires `--terms-reviewed` for external files. That flag is an operator attestation. A checksum recorded after download identifies those bytes for reproducibility and does not independently authenticate the file. Before sharing any additional release, record the source, date accessed, terms, and provenance evidence.

### Diabetes · CDC BRFSS 2015

1. Open the [UCI dataset page](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) and review the variable definitions and dataset terms. Download the [official UCI ZIP](https://archive.ics.uci.edu/static/public/891/cdc+diabetes+health+indicators.zip).
2. Extract the full binary `diabetes_binary_health_indicators_BRFSS2015.csv` into `data/verified/`. Use the original 253,680-row distribution. The loader rejects the balanced and three-class versions.
3. Train with the following command. Source files stay local.

```bash
python -m scripts.train diabetes --source data/verified/diabetes_binary_health_indicators_BRFSS2015.csv --terms-reviewed
```

The positive label includes reported prediabetes or diabetes. The model uses selected self-reported health indicators, habits, and age band. Survey responses cannot establish future risk or detect undiagnosed disease. Evaluation is unweighted and does not estimate population prevalence.

### Heart Disease · Cleveland

1. Review the [UCI dataset page and terms](https://archive.ics.uci.edu/dataset/45/heart+disease) and download the [official UCI ZIP](https://archive.ics.uci.edu/static/public/45/heart+disease.zip).
2. Extract `processed.cleveland.data` into `data/verified/`. Keep the original 303 records and `?` missing-value markers.
3. Train with the command below.

```bash
python -m scripts.train heart --source data/verified/processed.cleveland.data --terms-reviewed
```

The lab groups source codes 1–4 into the positive class and preserves 0 as the reference class. Predictors include clinical tests that most users cannot supply independently. This small historical clinical cohort does not establish performance for population screening.

### Obesity · NHANES adult BMI category

1. Review the [NHANES data-use restrictions](https://www.cdc.gov/nchs/nhanes/about/nhanes-data-use-restrictions.html). Download the six public-use XPT files below into `data/verified/nhanes/`. Official files may download with lowercase extensions. Name the local copies as in the table.

   | Component | 2015–2016 training cycle | 2017–2018 holdout cycle |
   | --- | --- | --- |
   | Demographics | [DEMO_I.XPT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/DEMO_I.xpt) | [DEMO_J.XPT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt) |
   | Body measures | [BMX_I.XPT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BMX_I.xpt) | [BMX_J.XPT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.xpt) |
   | Physical activity | [PAQ_I.XPT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/PAQ_I.xpt) | [PAQ_J.XPT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/PAQ_J.xpt) |

2. Cross-check the releases using the [2015–2016](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BMX_I.htm) and [2017–2018](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm) body-measures codebooks, then run:

```bash
python -m scripts.train obesity --source data/verified/nhanes --terms-reviewed
```

The loader joins each cycle by participant ID and then excludes the ID from modeling. It includes adults aged 20 or older with observed BMI, excluding known pregnancy where the survey records it. The target is measured BMI of at least 30. Height, weight, and BMI are excluded from model inputs. The data lab uses an unweighted cohort and does not estimate national prevalence. The separate [adult BMI calculator](https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html) is a direct calculation and can run without NHANES.

### Breast Cancer · Wisconsin Diagnostic

Use the dataset distributed by the pinned scikit-learn release. The [scikit-learn description](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset) documents 569 cases and 30 measurements of cell nuclei in digitized images of fine-needle aspirates. Attribute the source to W. H. Wolberg, W. N. Street, and O. L. Mangasarian, [UCI DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). UCI lists the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [UCI record](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) and [ZIP](https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip) identify the original release. The workspace verified the scikit-learn publisher description and bundled dataset. Its direct connection to UCI was denied.

```bash
python -m scripts.train breast
```

The trainer maps the scikit-learn malignant class to positive. The assessment uses held-out examples and shows a model class. The dataset describes a sampled breast mass and cannot support a symptom checker, a personal probability of cancer, screening, or a different cancer type.

## Evaluation and reproducibility

The training code uses seed 42, keeps a reserved holdout, and compares models with five folds of the training partition. Identical predictor profiles are grouped when they repeat in a single cohort. NHANES reserves the later survey cycle and groups training folds by survey stratum. Numeric imputation and scaling and categorical missing-value handling and encoding are fitted inside each training fold. NHANES adds an activity-domain count inside the pipeline. No evaluation rows are resampled.

Cross-validation displays mean ROC-AUC, accuracy, and F1, plus fold variation for ROC-AUC. The baseline gives a reference. The highest mean training-fold ROC-AUC among the candidate classifiers selects the model. The final holdout reports accuracy, precision, recall, F1, ROC-AUC, average precision, a confusion matrix, and the two score curves. The threshold is fixed at 0.50. Held-out feature permutation estimates how much each input affects ROC-AUC. It does not establish cause, and correlated inputs can share importance.

The checked-in breast release selected **logistic regression** from 455 training cases. Results on 114 held-out cases, including 42 malignant samples:

| Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 | 0.9943 |

Holdout counts were 71 true negatives, 1 false positive, 3 false negatives, and 39 true positives. These are one internal holdout's measurements. The model has no external clinical validation, subgroup performance claim, or calibrated patient probability. Diabetes, heart and obesity model metrics are unavailable in this branch because their official inputs could not be retrieved. The obesity calculator is deterministic and has no classifier metrics.

A release contains aggregate training summaries, evaluation results, source hashes, and one fitted pipeline with a checksum. Only the reviewed breast release is included in Git. Additional outputs are local by default. Use release files generated by your own checkout or a trusted maintainer. Joblib files are executable Python serialization and should never be loaded from untrusted uploads.

## Prepare Streamlit Community Cloud

After review and explicit approval to deploy, create an app in [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud). Select the GitHub repository, the reviewed branch, and `app.py`. Choose Python 3.12 in Advanced settings. The repository pins runtime dependencies and includes the breast release, so the service can start without downloading datasets, training, or requiring secrets. Keep the other models unavailable until their releases are validated and approved for redistribution.

Verify both languages, light and dark appearance, breast sample assessment, the obesity calculator, and the unavailable states after deployment. Hosting resources, uptime, and access controls depend on the platform. This branch has not been deployed.

The app uses Streamlit's native controls and session state. Dataset loaders live in `aimed/datasets.py`, training in `aimed/learning.py` and `scripts/train.py`, and interface copy and model explanations in `aimed/catalog.py`, `aimed/dashboard.py`, and `aimed/education.py`.
