# Personalised Medical Assistance

I used this project to learn how a decision tree makes a prediction. The command-line program asks yes or no questions, matches the answers to one of six fictional symptom patterns and prints the decisions that led to that result.

One thing to try is to compare the questions you answered with the shorter list printed at the end. The program collects 13 features, but the tree only follows the branches it needs for that example.

**Use fictional answers only.** This is a programming exercise with no clinical validation. Never use it for diagnosis, treatment or triage.

## Run the example

I tested with Python 3.12.14 and pandas 3.0.1. From this directory in PowerShell, with Python on PATH, run the following.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_sample_data.py
python medical_assistant.py train
python medical_assistant.py chat
python -m unittest discover -s tests -v
```

On macOS or Linux use `source .venv/bin/activate` for activation. The generator writes `data/sample_patients.csv`. Training writes the tree and evaluation to `artifacts/decision_tree.json` and `artifacts/evaluation.json`. Running those steps again replaces their outputs. The tests use temporary directories.

## How I trained the tree

I used Python for the splitting logic and pandas to check the data. The generator creates examples from a table of symptom probabilities for each category. I remove duplicate rows and leave the sample ID out of the model.

I split the data so each category has the same share in the training and test sets. For missing values, I use the most common answer for that symptom in the training set. This way, the test answers can't influence how I fill the gaps.

At each branch, the tree looks for the yes or no question that best separates the categories. It measures that improvement using Gini impurity. I limited the depth to six and required at least three examples on each side of a split.

## How well did it work?

With seed 42, the generator produced 606 rows. Removing six duplicates left 600 examples with 17 missing symptom values. I used 450 examples for training and held back 150 for testing.

| Method | Correct answers out of 150 |
|---|---:|
| Always pick the same category | 25 |
| Decision tree | 119 (79.33%) |

The [training script](medical_assistant.py) also reports precision, recall, F1 and a confusion matrix. The most important limitation is that the same rules generated both sets. Two different IDs can even have identical answers. The result tells me how well the tree learned those rules.

Four workflow tests passed. They cover training and prediction, out-of-range values, nonnumeric inputs and early exit on a warning response. The warning prompts are hard-coded and incomplete.

## A separate experiment with public data

I also wanted to try the same algorithm on data I hadn't generated. I used the UCI Dermatology dataset for a separate experiment. The chat never loads these records or the trees trained on them.

With the environment above, run `python benchmark.py` to download the public archive in memory. For an offline run, use `python benchmark.py --zip path/to/dermatology.zip`. The script verifies the data file digest and prints only aggregate metrics. No individual records or trained clinical model are published.

The aim was to predict which of six labels each record already had. I selected the first 11 clinical fields and excluded age (eight missing values) and the 22 microscopy variables. Each ordinal field becomes binary threshold flags so the existing Gini tree can split it. Identical input vectors stay together in the same fold. The baseline uses the most frequent label in each training fold.

| Five-fold evaluation | Result |
|---|---:|
| Records evaluated once each | 366 |
| Majority baseline | 30.60% |
| Decision tree accuracy | 85.52% |
| Macro F1 | 0.8318 |

[Aggregate report](benchmark.json) includes the full confusion matrix and class scores. Three additional tests cover grouping, metric calculations and rejection of an unexpected archive. This is a small historical benchmark with clinician-recorded features and no external validation. It does not evaluate the chat or establish performance on self-reported symptoms. Do not use either experiment for care decisions.

Dataset by Ilter, N. & Guvenir, H. (1998). [Dermatology](https://doi.org/10.24432/C5FK5P), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I selected a subset of fields, encoded them as binary features and grouped identical inputs for evaluation.
