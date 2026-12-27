# Model Card

## Model Details

Two logistic regressions estimate the probability of three outcomes at the end of the normal duration of a course: graduated, still enrolled or dropped out. The first only uses the application, and the second adds the results of both first-year semesters. All figures below come from [results.md](results/results.md), unless another source is named.

## Intended Use

- Learning how dropout relates to a student's record.
- Helping a person decide who to offer support after the first year.

Out of scope:

- Admission, funding, discipline or any other decision against a student (the errors are too large and differ between groups).
- Other institutions (the data comes from one Portuguese polytechnic, and nothing here shows that the model works elsewhere).

## Data

The data covers 4,424 students, of whom 2,209 graduated, 1,421 dropped out and 794 were still enrolled. The 2023 scripts removed the students who were still enrolled. This version keeps them, since nobody knows at the time of the estimate who will be in that group. The [paper](https://doi.org/10.3390/data7110146) counts a move to another course or institution as dropping out, so the estimate is not only about leaving college.

In Animation and Multimedia Design, 180 of the 215 students have no first-year units recorded. Because of this, the first-year model leaves that course out, and the website says so.

## Evaluation

First, 20% of the students were held out before anything was fitted. The model and its features were then chosen with five-fold cross-validation on the other 80%. Logistic regression was at least as good as a random forest and gradient boosting at both stages, though those two used fixed settings and were not tuned.

In ten of the twelve probability ranges, the average estimate and the share of held-out students who dropped out differ by around 4 points or less. The largest gap is 8 points, in a range with 46 students.

The results also have several weaknesses:

- The held-out AUC of 0.748 at enrollment is probably a little high, since cross-validation on the training students gave 0.710.
- Students who were still enrolled are hard to predict. The model finds 3% of them at enrollment and 31% after the first year.
- The enrollment model was weaker on later students. The dataset has no year, so we inferred the order from its unemployment rates, which match the published rates for Portugal from 2008 to 2017. (The paper gives the academic years 2008/2009 to 2018/2019.) When the model is trained on the first seven years and tested on the last three, the AUC is 0.672 at enrollment and 0.898 after the first year.
- The data does not say when a student dropped out, and some had already left during the first year. In particular, 220 of the 221 covered students without any assessment in the second semester dropped out, which the model reads off the empty record. Among the 800 held-out students who were still assessed, the first-year AUC is 0.894 instead of 0.907.

## Attributes That Were Left Out

The table shows the dropout AUC in cross-validation on the training students.

| Features | At enrollment | After the first year |
| --- | --- | --- |
| Chosen features | 0.710 | 0.907 |
| With all personal attributes (gender, age, nationality, marital status, special needs, living away from home, parents' education and occupation) | 0.737 | 0.910 |
| With scholarship | 0.735 | 0.907 |
| With debt and tuition payments | 0.778 | 0.918 |
| With everything, including the state of the economy | 0.815 | 0.925 |

Personal attributes add almost nothing after the first year. At enrollment they add 0.027, which does not make a weak estimate good enough to use on a person.

Debt, tuition payments and scholarships add more at enrollment. However, the dataset does not say when they were recorded. A student who has left may stop paying, so late tuition could be a result of dropping out and not a warning of it. They would be worth using if the college confirmed the date.

Leaving an attribute out does not remove its influence. In particular, the application routes "Over 23 years old" and "International student" reveal it directly.

## Errors by Group

A false alarm is a student who did not drop out, although the model gave dropout as the most likely outcome. A missed dropout is the reverse. These are cross-validation results on the training students.

| Group | Dropped out | Average estimate at enrollment | False alarms at enrollment | Missed at enrollment | Average estimate after the first year | False alarms after the first year | Missed after the first year |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Women | 25% | 29% | 15% | 62% | 26% | 9% | 26% |
| Men | 46% | 38% | 26% | 46% | 44% | 15% | 21% |
| Aged 23 or younger | 24% | 26% | 8% | 78% | 24% | 8% | 34% |
| Aged 24 or older | 54% | 49% | 56% | 28% | 51% | 19% | 14% |
| International students | 31% | 30% | 15% | 62% | 31% | 9% | 22% |
| In debt | 61% | 39% | 28% | 53% | 50% | 19% | 24% |

At enrollment, the model gives a false alarm for 56% of the older students who did not drop out. This is the main reason not to use that estimate on individuals. The gaps are smaller after the first year, though they do not disappear. There were only 85 international students, so it is hard to tell how reliable their figures are.
