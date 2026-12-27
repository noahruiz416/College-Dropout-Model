# Notes on the 2023 Scripts

The scripts in `Models`, `EDA` and `Data_And_Processing_Scripts` are the original work from 2023 and have not been changed. In December 2026 they were run again with library versions close to that time (NumPy 1.23, pandas 1.5, scikit-learn 1.2.1 and CatBoost 1.2 on Python 3.11). Each script reads its files from `Desktop/STP_494_Project/`, so that folder must exist in the directory where the script is started.

| Script | Result |
| --- | --- |
| `feature_engineering.py` | Runs and reproduces `cleaned_data.csv` exactly |
| `exploratory_analysis.py` | Runs on Python 3.10 with `dataprep`, which could not be installed on Python 3.11 |
| `baseline_models.py` | Stops at the first `metric_scoring` call (problem 1) |
| `baseline_models_2.py` | Stops at `reshape(102,1)` (problem 3) |
| `baseline_models_3.py`, `baseline_models_4.py` | Run, but need NumPy before 1.24 since they use `np.float` |

## Problems

1. `baseline_models.py` scores test data that was never prepared. The training data is scaled, encoded and reordered, but `X_test` is not. A comment in the script says that the model predicts that everyone will pass and suggests resampling the classes. However, class balance was not the cause. When the raw test data is passed in without the binned grades or the column name check, the support vector machine predicts "graduate" for all 726 test students, which is 62.0% accurate. After the same preparation is applied to the test data, it is 90.4% accurate.
2. `feature_engineering.py` overwrites four columns. The qualification and occupation of both parents are filled with the student's marital status, so `cleaned_data.csv` contains this error and every model used it.
3. `baseline_models_2.py` does not match the current data. It expects 102 columns, which is the count without the binned grades. With them there are 112.
4. The students who were still enrolled were removed, which is 794 of 4,424. Since nobody knows in advance who they will be, the accuracy is higher than it would be in use.
5. The scripts use second-semester grades without saying when the prediction is made. Because of this, they cannot be used at enrollment.
6. The cross-validation at the end of `baseline_models_4.py` is not the comparison that its comment describes. It uses 5 folds and not 10, only tests CatBoost, and marks the categorical columns with positions from a different table.

There is no resampling before the split, and the target is encoded correctly (1 is "graduate").

## Scores

The scripts calculate their scores but do not print them. To read them, we ran copies with printing added, and with 102 changed to 112 in `baseline_models_2.py`.

| Model | Accuracy | F1 for graduates |
| --- | --- | --- |
| Logistic regression, all columns (`baseline_models_2.py`) | 91.7% | 0.931 |
| Logistic regression, 13 columns (`baseline_models_2.py`) | 83.5% | 0.868 |
| CatBoost, all columns (`baseline_models_3.py`) | 91.6% | 0.930 |
| CatBoost, 9 columns (`baseline_models_3.py`) | 85.3% | 0.880 |
| Logistic regression, 9 columns (`baseline_models_4.py`) | 82.6% | 0.861 |

These should not be compared with the accuracy in the main README, since they leave out the students who were still enrolled. The [new results](../results/results.md) also give an accuracy without those students, which is the closer comparison.
