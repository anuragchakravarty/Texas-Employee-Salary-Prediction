# Texas Employee Salary Prediction

**[Explore the notebook](Texas_Employee_Salary_Prediction.ipynb)** · [Model comparison](#model-comparison) · [Run locally](#run-locally)

I built this project to learn how to estimate annual salaries from job details and how to tell when a model's overall score hides a problem. I used **149,481 employment records across 113 Texas state agencies** to explore pay differences and compare five regression algorithms.

The final model explained **93.93% of salary variation** on the held-out test set. The most useful finding came from looking closer. The average prediction error for part-time positions was **more than twice** the error for full-time positions.

## What the payroll data shows

The dataset contains 149,465 distinct employee IDs. Some employees have more than one position, so I used one employment record per prediction and counted unique IDs for employee headcounts.

| Payroll measure | Result |
|---|---:|
| Total annualised salary across positions | $7.58 billion |
| Mean annual salary | $50,714.21 |
| Median annual salary | $44,642.04 |
| Records flagged by the 1.5 × IQR rule | 9,031 (6.04%) |

- **Salary extremes.** The upper tail pulled the mean above the median. I retained flagged records because unusual salaries can reflect differences in responsibilities and working hours.
- **Management pay gaps.** Among eligible agencies, the Cancer Prevention and Research Institute of Texas had the largest difference in average annual salary between management and other positions, at **$133,789.52**. I compared 40-hour full-time positions and required at least 10 records in each group. I inferred management status from job titles, so the comparison cannot establish pay inequity.
- **Hiring cohorts.** The payroll snapshot allows comparisons by joining year. Measuring historical changes in headcount, salaries or total compensation would require additional records from earlier periods.

## How I built the model

1. **Defined the prediction target.** I predicted the annual salary of a position. I excluded monthly pay, hourly rates and combined salaries because they reveal information about the target.
2. **Engineered features.** I extracted job level, management status and employment characteristics from titles and status labels. I estimated tenure using 30 June 2020, the latest employment date in the data, as a reference point. The exact payroll snapshot date was unavailable.
3. **Separated employees across splits.** I used `GroupShuffleSplit` to reserve about 20% of employees for testing. No employee ID appeared in both sets. Names, employee IDs, gender and ethnicity were excluded from the predictors.
4. **Compared models consistently.** I used five-fold `GroupKFold` on the training set. Each pipeline fitted its preprocessing inside each fold. I tested a Yeo-Johnson transformation for tenure and used grid or randomised search to tune four models.

## Model comparison

I ranked candidates by mean absolute error (MAE) in dollars and checked root mean squared error (RMSE) to see how heavily large misses affected each model. The table shows the best configuration by validation MAE for each algorithm, plus a median baseline. The notebook includes all 12 configurations.

| Model | CV MAE ↓ | MAE std. dev. | CV RMSE ↓ | CV R² ↑ |
|---|---:|---:|---:|---:|
| Decision Tree, tuned | $3,317.47 | $53.75 | $7,727.53 | 0.9049 |
| **Linear Regression, Yeo-Johnson** | **$3,330.15** | **$22.39** | **$6,414.62** | **0.9346** |
| Ridge, tuned | $3,332.28 | $21.60 | $6,415.91 | 0.9345 |
| XGBoost, tuned | $3,534.36 | $24.26 | $6,848.54 | 0.9253 |
| Random Forest, initial | $5,657.52 | $43.29 | $10,753.06 | 0.8160 |
| Median baseline | $15,941.08 | $89.47 | $25,803.35 | −0.0589 |

**Why I chose Linear Regression.** The tuned Decision Tree beat it by just $12.68 in MAE. Linear Regression lowered RMSE by about $1,313 and showed less variation in MAE across folds. That trade-off mattered to me because a handful of large errors could distort a payroll estimate.

## Where the model struggled

On **29,895 held-out records**, the selected model achieved an MAE of **$3,309.97**, an RMSE of **$6,227.51** and an R² of **0.9393**.

| Employment type | Test records | MAE | Negative predictions |
|---|---:|---:|---:|
| Full-time | 29,348 | $3,248.94 | 0 |
| Part-time | 547 | $6,584.56 | 9 |

All nine negative estimates occurred in part-time positions. I kept them in the reported metrics so the evaluation reflects the model's actual behaviour.

**What I learned.** Full-time positions dominated the test set, so the overall MAE closely tracked full-time performance. Breaking the errors down by employment type changed how I interpreted the result. My next experiment would test whether allowing the effect of working hours to vary by job role improves part-time predictions.

This is a learning project. The results describe unseen employees within one payroll snapshot. Using the model for compensation decisions would require newer data, independent validation, fairness checks and safeguards against unrealistic predictions.

---

**[Anurag Chakravarty](https://www.linkedin.com/in/anurag-chakravarty/)**
