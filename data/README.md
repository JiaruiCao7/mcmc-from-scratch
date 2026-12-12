# Which NHANES participants are in the model?

The [original group study](https://github.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/tree/705279d8cf47c42a861b1ab28ee2943d63a9ad26) used 5,026 participants from the August 2021–August 2023 National Health and Nutrition Examination Survey (NHANES). The regression here uses 4,967. The difference comes from one variable, body mass index (BMI).

| Step | Participants | Cases of undiagnosed diabetes |
|---|---:|---:|
| Included in the group study | 5,026 | 126 |
| Excluded here because BMI was missing | 59 | 1 |
| Included in this regression | 4,967 | 125 |

## Rebuilding the sample

Run `python -m data.download` from the repository root. The command retrieves two files from a fixed revision of the group repository. To download them manually, save both files in this directory under their original filenames.

- [data/nhanes_diabetes_2021_2023_verified.csv](https://raw.githubusercontent.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/705279d8cf47c42a861b1ab28ee2943d63a9ad26/data/nhanes_diabetes_2021_2023_verified.csv)
- [results/aim1/cohort_membership.csv](https://raw.githubusercontent.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/705279d8cf47c42a861b1ab28ee2943d63a9ad26/results/aim1/cohort_membership.csv)

The first file contains the measurements and outcome. The second records who met the original eligibility criteria. The [loader](../src/bayesian_logistic.py) checks each SHA-256 digest after normalising line endings, joins the tables one-to-one on `participant_id` and keeps rows with `included = 1`. It then checks for missing values in the outcome and all three predictors.

## What counts as a case?

The model uses the group's existing `diabetes_undiagnosed` label. Among eligible participants, the group checked the label against an HbA1c threshold of 6.5%. The [source study](https://github.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/tree/705279d8cf47c42a861b1ab28ee2943d63a9ad26#data-and-cohort) documents the exclusions for reported diabetes, treatment, medication responses and pregnancy. HbA1c contributes to the outcome definition, so the model uses age, BMI and sex as predictors.

## What does one unit mean?

I centred age and BMI at their means in the 4,967 complete records and divided each by its sample standard deviation. That puts the reported odds ratios on the following scales.

| Predictor | Comparison, holding the other two predictors fixed |
|---|---|
| Age | 18.25 years higher |
| BMI | 7.03 kg/m² higher |
| Sex | Male compared with female |

The intercept gives the log odds for a female participant aged 50.98 years with a BMI of 29.05 kg/m², the sample means. The regression omits NHANES survey weights, strata and clusters. The intervals describe model uncertainty in these complete records. Generalising to the US population would require accounting for the survey design and the selection of participants.
