# Personalised Medical Assistance

This is a command-line exercise in decision trees. It asks yes/no questions and returns the closest of six **synthetic symptom patterns**. It has no clinical validation. Use fictional answers only. Never use the result for diagnosis, treatment or triage.

The synthetic chat now shows the yes/no splits that led to each category. A separate offline experiment tests the same tree algorithm on a public dataset. The chat never loads this second dataset or its fitted trees.

## Run locally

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

## How it works

The generator samples 13 binary features using a probability table for each label. I use pandas to validate the input and remove exact duplicate rows. A sample ID distinguishes examples but never becomes a feature.

After a stratified split, the training mode fills each missing feature in both sets. This keeps holdout information out of imputation. The tree tries each binary split and chooses the largest reduction in weighted Gini impurity. It stops at depth six or when no useful split leaves at least three examples on each side.

## Local results

The seeded run (42) produced 606 rows, including six deliberate duplicates and 17 missing symptom values after deduplication. The tree trained on 450 examples and classified **119 of 150** holdout examples correctly (79.33%). A constant guess would get 25 of 150 correct because the six classes are balanced. The JSON report includes precision, recall, F1 and a confusion matrix with true labels on rows.

Four workflow tests passed, covering training and prediction, out-of-range values, nonnumeric inputs and early exit before prediction on a warning response.

The generator defines both the training and test populations. Different IDs can share the same pattern across the split. A single split says little about generalization beyond these rules. The warning prompts are hard-coded and incomplete.

## Separate experiment on UCI Dermatology

With the environment above, run `python benchmark.py` to download the public archive in memory. For an offline run, use `python benchmark.py --zip path/to/dermatology.zip`. The script verifies the data file digest and prints only aggregate metrics. No individual records or trained clinical model are published.

The task is to reproduce six existing dataset category labels. I selected the first 11 clinical fields and excluded age (eight missing values) and the 22 microscopy variables. Each ordinal field becomes binary threshold flags so the existing Gini tree can split it. Identical input vectors stay together in the same fold. The baseline uses the most frequent label in each training fold.

| Five-fold evaluation | Result |
|---|---:|
| Records evaluated once each | 366 |
| Majority baseline | 30.60% |
| Decision tree accuracy | 85.52% |
| Macro F1 | 0.8318 |

[Aggregate report](benchmark.json) includes the full confusion matrix and class scores. Three additional tests cover grouping, metric calculations and rejection of an unexpected archive. This is a small historical benchmark with clinician-recorded features and no external validation. It does not evaluate the chat or establish performance on self-reported symptoms. Do not use either experiment for care decisions.

Source: Ilter, N. & Guvenir, H. (1998). [Dermatology](https://doi.org/10.24432/C5FK5P), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The feature selection, binary encoding and grouped evaluation are new.

## Project history

Recovered from a local Python project with an existing generator and test suite. AI assistance was used for code review, stricter input checks, test isolation, warning flow, testing and documentation.

The grouped UCI evaluation and synthetic decision path were added later with AI assistance.
