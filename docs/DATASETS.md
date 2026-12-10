# Dataset provenance and use

AI-Med uses public-use teaching datasets for internal evaluation. The three new releases were built from five files supplied by the maintainer as publisher downloads. The SHA-256 values below identify the exact bytes used. They are locally calculated fingerprints. The Cloud proxy denied direct publisher downloads and publisher metadata requests, so independent byte-for-byte verification against those endpoints was unavailable. Checks below include schemas, release counts, label coding, and, for NHANES, join integrity and cycle checks. Cleveland also matches a separately hosted reference copy byte for byte.

The raw downloads stay in the Git-ignored `data/verified/` directory. Only fitted logistic pipelines and aggregate exploration and evaluation outputs are checked in for the three new releases. The Cleveland assessment defaults come from training medians and modes. The NHANES release includes no respondent examples, participant IDs, survey group values, or raw respondent records. The historical CSVs under `data/` retain their original bytes and are excluded from training and evaluation.

## Sources and terms

| Dataset | Publisher and attribution | Reuse terms and scope |
| --- | --- | --- |
| CDC Diabetes Health Indicators | [UCI record](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators), [DOI 10.24432/C53919](https://doi.org/10.24432/C53919), derived from [CDC BRFSS 2015](https://www.cdc.gov/brfss/annual_data/annual_2015.html) | UCI lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the source and describe cleaning, feature selection and transformations. |
| Heart Disease, processed Cleveland | [UCI record](https://archive.ics.uci.edu/dataset/45/heart+disease), [DOI 10.24432/C52P4X](https://doi.org/10.24432/C52P4X). Creators Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano. | UCI lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project uses only the Cleveland subset and maps published labels 1–4 to one positive class. |
| NHANES 2017–2018 | CDC/NCHS National Health and Nutrition Examination Survey. See the [demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm), [body measures](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm), and [physical activity](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/PAQ_J.htm) codebooks. | [NCHS public-use data restrictions](https://www.cdc.gov/nchs/nhanes/about/nhanes-data-use-restrictions.html) apply. Use the data for analysis and do not attempt to identify respondents. |
| Wisconsin Diagnostic Breast Cancer | W. H. Wolberg, W. N. Street, and O. L. Mangasarian, [UCI DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). Data distributed with the pinned scikit-learn release. | UCI lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). AI-Med maps the malignant label to the positive class. The prior release and its evaluation are preserved. |

## Integrity checks and fingerprints

| Input | Validation evidence | SHA-256 |
| --- | --- | --- |
| `cdc_diabetes.csv` | 253,680 rows, 218,334 label 0 and 35,346 label 1. Verified the selected predictors and their category values. Excluded the ID field. | `9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964` |
| `processed.cleveland.data` | 303 rows and 14 columns, with source label counts 164/55/36/35/13 for 0–4. Verified missing-value markers and categorical values. Exact byte match with a [reference copy](https://github.com/lanpa/tensorboardX/blob/4787585b119fc86b9fb4f0c7183a1abe88c40f2c/examples/processed.cleveland.data). | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |
| `DEMO_J.XPT` | 9,254 unique participant keys, release code 10 and 15 masked strata. | `c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec` |
| `BMX_J.XPT` | 8,704 unique participant keys, all present in demographics. | `8d675e42d8826ac98714b2c3dd4c5138a5e353fb4424f7eff5e6db4a01ce838a` |
| `PAQ_J.XPT` | 5,856 unique participant keys, all present in demographics. Validated the activity response codes. | `048120aa3a5c8b5cd457ad3e13dfd62d728b12ea6644960e933ad374ec907e79` |

## Cohorts and limitations

- **Diabetes** uses the full binary BRFSS distribution. Repeated predictor profiles stay together in both holdout and cross-validation. The label is a self-reported survey indicator that includes prediabetes or diabetes. The data are cross-sectional and the evaluation is unweighted.
- **Heart Disease** uses the 303-record historic Cleveland cohort. Several inputs require clinical tests. The holdout has 61 records, which limits confidence in the estimate and subgroup interpretation.
- **Obesity** joins the three 2017–2018 XPT files by participant key. The 5,120-record cohort includes adults aged 20 or older with an observed BMI and excludes known pregnancy. The binary target is measured BMI of at least 30. Height, weight, BMI and survey design fields are excluded from features. Entire masked strata stay together during the holdout and training folds. This is a within-cycle, unweighted evaluation. The low holdout discrimination and many false positives limit the model to a teaching example. The separate BMI calculator uses a formula.
- **Breast Cancer** uses cell-nuclei measurements from digitized fine-needle aspirate images of sampled breast masses. It supports the Wisconsin dataset’s benign or malignant classification demonstration and has no clinical or population-screening validation.
