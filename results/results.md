# Results

`python -m dropout_model train` writes this file. Do not edit it by hand. The [model card](../MODEL_CARD.md) explains what the figures mean.

## At enrollment

### Held-out test students

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| All | 885 | 0.907 | 0.748 | 0.182 | 0.589 |
| Courses in the first-year model | 838 | 0.900 | 0.753 | 0.179 | 0.600 |

Without the students who were still enrolled, accuracy is 0.716.

| Outcome | Precision | Recall | F1 | Students |
| --- | --- | --- | --- | --- |
| Dropout | 0.58 | 0.50 | 0.54 | 284 |
| Enrolled | 0.39 | 0.03 | 0.06 | 159 |
| Graduate | 0.59 | 0.84 | 0.70 | 442 |

| Predicted chance of dropping out | Students | Average prediction | Share who dropped out |
| --- | --- | --- | --- |
| 0% to 10% | 53 | 9% | 8% |
| 10% to 20% | 181 | 14% | 12% |
| 20% to 40% | 409 | 29% | 30% |
| 40% to 60% | 179 | 50% | 52% |
| 60% to 80% | 53 | 69% | 66% |
| 80% to 100% | 10 | 84% | 90% |

### Choice of model (cross-validation on training students)

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Outcome shares only | 3539 | 1.020 | 0.499 | 0.218 | 0.499 |
| Logistic regression | 3539 | 0.929 | 0.710 | 0.192 | 0.580 |
| Random forest | 3539 | 0.938 | 0.697 | 0.195 | 0.574 |
| Gradient boosting | 3539 | 0.969 | 0.686 | 0.199 | 0.561 |
| Logistic regression, course only | 3539 | 0.965 | 0.641 | 0.206 | 0.537 |

### Features that were left out (cross-validation on training students)

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Chosen features | 3539 | 0.929 | 0.710 | 0.192 | 0.580 |
| + gender | 3539 | 0.920 | 0.722 | 0.189 | 0.578 |
| + all personal attributes | 3539 | 0.910 | 0.737 | 0.183 | 0.594 |
| + scholarship | 3539 | 0.897 | 0.735 | 0.186 | 0.587 |
| + debt and tuition payments | 3539 | 0.856 | 0.778 | 0.163 | 0.631 |
| + economy | 3539 | 0.928 | 0.709 | 0.192 | 0.582 |
| + everything | 3539 | 0.813 | 0.815 | 0.152 | 0.640 |

### Trained on the first seven years, tested on the last three (years inferred from unemployment rates)

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Later cohorts | 986 | 0.965 | 0.672 | 0.186 | 0.563 |

### Errors by group (cross-validation on training students)

| Group | Students | Dropped out | Average prediction | False alarms | Missed dropouts |
| --- | --- | --- | --- | --- | --- |
| Women | 2293 | 25% | 29% | 15% | 62% |
| Men | 1246 | 46% | 38% | 26% | 46% |
| Aged 23 or younger | 2531 | 24% | 26% | 8% | 78% |
| Aged 24 or older | 1008 | 54% | 49% | 56% | 28% |
| Portuguese students | 3454 | 32% | 32% | 18% | 54% |
| International students | 85 | 31% | 30% | 15% | 62% |
| No scholarship | 2655 | 39% | 34% | 21% | 52% |
| Scholarship | 884 | 13% | 26% | 11% | 70% |
| Not in debt | 3128 | 28% | 31% | 17% | 55% |
| In debt | 411 | 61% | 39% | 28% | 53% |

## After the first year

### Held-out test students

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| All | 838 | 0.603 | 0.907 | 0.104 | 0.761 |
| Assessed in the second semester | 800 | 0.626 | 0.894 | 0.108 | 0.751 |

Without the students who were still enrolled, accuracy is 0.906.

| Outcome | Precision | Recall | F1 | Students |
| --- | --- | --- | --- | --- |
| Dropout | 0.79 | 0.74 | 0.77 | 265 |
| Enrolled | 0.53 | 0.31 | 0.39 | 150 |
| Graduate | 0.79 | 0.93 | 0.85 | 423 |

| Predicted chance of dropping out | Students | Average prediction | Share who dropped out |
| --- | --- | --- | --- |
| 0% to 10% | 371 | 4% | 5% |
| 10% to 20% | 89 | 14% | 12% |
| 20% to 40% | 118 | 30% | 27% |
| 40% to 60% | 66 | 49% | 53% |
| 60% to 80% | 46 | 71% | 63% |
| 80% to 100% | 148 | 93% | 93% |

### Choice of model (cross-validation on training students)

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Outcome shares only | 3371 | 1.019 | 0.499 | 0.217 | 0.501 |
| Logistic regression | 3371 | 0.585 | 0.907 | 0.102 | 0.766 |
| Random forest | 3371 | 0.604 | 0.904 | 0.105 | 0.764 |
| Gradient boosting | 3371 | 0.655 | 0.899 | 0.108 | 0.748 |
| Logistic regression, course only | 3371 | 0.959 | 0.647 | 0.204 | 0.543 |

### Features that were left out (cross-validation on training students)

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Chosen features | 3371 | 0.585 | 0.907 | 0.102 | 0.766 |
| + gender | 3371 | 0.583 | 0.908 | 0.101 | 0.772 |
| + all personal attributes | 3371 | 0.582 | 0.910 | 0.101 | 0.774 |
| + scholarship | 3371 | 0.578 | 0.907 | 0.102 | 0.768 |
| + debt and tuition payments | 3371 | 0.555 | 0.918 | 0.093 | 0.784 |
| + economy | 3371 | 0.584 | 0.907 | 0.102 | 0.772 |
| + everything | 3371 | 0.543 | 0.925 | 0.090 | 0.790 |

### Trained on the first seven years, tested on the last three (years inferred from unemployment rates)

|  | Students | Log loss | Dropout AUC | Dropout Brier score | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Later cohorts | 936 | 0.590 | 0.898 | 0.094 | 0.760 |

### Errors by group (cross-validation on training students)

| Group | Students | Dropped out | Average prediction | False alarms | Missed dropouts |
| --- | --- | --- | --- | --- | --- |
| Women | 2215 | 24% | 26% | 9% | 26% |
| Men | 1156 | 46% | 44% | 15% | 21% |
| Aged 23 or younger | 2381 | 23% | 24% | 8% | 34% |
| Aged 24 or older | 990 | 53% | 51% | 19% | 14% |
| Portuguese students | 3291 | 32% | 32% | 10% | 24% |
| International students | 80 | 29% | 31% | 9% | 22% |
| No scholarship | 2527 | 38% | 38% | 13% | 22% |
| Scholarship | 844 | 12% | 15% | 4% | 41% |
| Not in debt | 2984 | 28% | 30% | 10% | 24% |
| In debt | 387 | 62% | 50% | 19% | 24% |
