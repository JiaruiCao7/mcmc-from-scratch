# Rebuild the analysis sample

The input is the public [NHANES group study](https://github.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/tree/705279d8cf47c42a861b1ab28ee2943d63a9ad26). The source README describes eligibility, the HbA1c-based outcome and survey design. Run `python -m data.download` from the repository root or save both linked files here under their original names.

- [data/nhanes_diabetes_2021_2023_verified.csv](https://raw.githubusercontent.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/705279d8cf47c42a861b1ab28ee2943d63a9ad26/data/nhanes_diabetes_2021_2023_verified.csv)
- [results/aim1/cohort_membership.csv](https://raw.githubusercontent.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/705279d8cf47c42a861b1ab28ee2943d63a9ad26/results/aim1/cohort_membership.csv)

The loader checks SHA-256 after normalizing CRLF to LF and joins by participant_id one-to-one. The included flag selects 5,026 participants and 126 events. Removing 59 observations with missing BMI leaves 4,967 participants and 125 events. Predictors are sample-standardized age and BMI plus an indicator for male sex. The endpoint is diabetes_undiagnosed. No glucose marker is used as a predictor.

This exploratory model conditions on complete records. It omits weights, clusters and strata. Its uncertainty describes the fitted model within this sample. Selection and residual confounding limit interpretation. Source data are excluded from Git.
