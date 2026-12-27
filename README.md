# College Dropout Model (In Progress)
This project hopes to develop a model and ML based application that will allow users to predict the probability that they will graduate or dropout of college. After the final model is developed I hope to upload the model to a simple web app that will allow students, educators or faculty to use the model to understand any potential risk when it comes to dropping out of college.

For the project, we build of the dataset provided by "Realinho, V.; Machado, J.; Baptista, L.; Martins, M.V. Predicting Student Dropout and Academic Success. Data 2022, 7, 146." 

Which can be found here: https://doi.org/10.3390/data7110146

## Main Findings

The first version of the model gives three probabilities for each student: graduated, still enrolled or dropped out by the normal end of the course. Since grades are only known later, we compare one model that uses the application with one that also uses the first-year results. The table shows how each did on students that it had not seen.

| When the estimate is made | What the model uses | Students tested | Dropout AUC | Accuracy |
| --- | --- | --- | --- | --- |
| At enrollment | Course, application route, order of preference and previous qualification | 885 | 0.748 | 58.9% |
| After the first year | The same, plus the units enrolled, units passed and average grade of each semester | 838 | 0.907 | 76.1% |

The AUC measures how well the model ranks students who dropped out above those who did not, where 0.5 is chance and 1 is perfect. For comparison, always guessing "graduate" would be right 49.9% of the time at enrollment and 50.5% of the time after the first year.

At enrollment the estimate is weak. The 0.748 is also on the high side, since cross-validation on the other students gave 0.710 and the most recent students gave 0.672. It can show which courses and application routes had more dropouts, but it should not be used to act on a single student. After the first year the estimate is good enough to help decide who to offer support, though it misses 26% of the students who dropped out. However, the 0.907 includes students who had most likely left before the estimate is made. In the data, 220 of the 221 students without any assessment in the second semester dropped out, so for them the model reads off something that has already happened. Without these students the AUC is 0.894.

The dataset also counts a move to another course or institution as dropping out, so an estimate is not only about leaving college.

The [model card](MODEL_CARD.md) covers the limits, the sensitive attributes and the errors by group. The [full results](results/results.md) are written by the code.

## How to Run the Project

Python 3.12 or later is needed, and the tests were run on 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python -m dropout_model train   # repeats the evaluation and rewrites results/
python -m dropout_model serve   # website on http://localhost:8000, or add --port 8001
```

The website only runs on your computer and does not store what you enter. The API is described at http://localhost:8000/docs.

## Files

- `dropout_model` contains the model, its evaluation and the website.
- `results` contains the figures that `train` produces.
- `tests` contains the tests of the data, the model and the website.
- `Data_And_Processing_Scripts` contains the dataset and the 2023 cleaning script.
- `EDA` and `Models` contain the 2023 exploration and baseline models, which are kept as a record. The [notes on the 2023 scripts](Models/README.md) list what still runs and what was wrong.

## Data

The dataset covers 4,424 students of the Polytechnic Institute of Portalegre in Portugal. It is shared under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/). We compared `dataset.csv` with the copy in the [UCI repository](https://doi.org/10.24432/C5MC89) and found the same students and values. However, the category codes are numbered differently here, and the admission grade and the grade of the previous qualification are missing.
