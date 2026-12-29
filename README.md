# Breast cancer classification: a starter ML project

An end-to-end beginner project on a real dataset: the Wisconsin Diagnostic Breast Cancer data that ships with scikit-learn (569 patients, 30 measurements of cell nuclei from a biopsy image, 37% malignant). The goal is to classify tumors as malignant or benign.

It is deliberately small, and it covers the habits that matter more than the model: cross-validation instead of one lucky split, scaling inside a pipeline so nothing leaks from the test set, choosing metrics by the cost of each kind of error, and checking what the model relies on.

## What it does

1. Compares five models (logistic regression, k-NN, RBF SVM, random forest, gradient boosting) with stratified 5-fold cross-validation.
2. Fits the simplest strong one on a stratified train/test split and reports the confusion matrix.
3. Moves the decision threshold to favor recall, since missing a cancer is worse than a false alarm.
4. Looks at permutation importance.

## Results

5-fold cross-validation (malignant = positive class):

| Model                | AUC   | AUC std | Recall | Precision |
|----------------------|------:|--------:|-------:|----------:|
| Logistic regression  | 0.995 |   0.005 |  0.944 |     0.986 |
| k-nearest neighbours | 0.986 |   0.011 |  0.920 |     0.986 |
| SVM (RBF)            | 0.995 |   0.006 |  0.958 |     0.981 |
| Random forest        | 0.989 |   0.008 |  0.929 |     0.946 |
| Gradient boosting    | 0.992 |   0.006 |  0.943 |     0.966 |

- A scaled logistic regression is as good as anything else here. The differences between the top models are smaller than the fold-to-fold standard deviation, so I would not claim one beats another. When a simple model ties a complex one, the simple one is the better choice.
- On the held-out 143 patients, logistic regression has AUC 0.996. At the default 0.5 threshold it misses 4 of 53 malignant cases and raises 1 false alarm.
- Choosing the threshold on the training set for 98% recall (0.383) fixes only one of those misses on the test set: 3 of 53 are still missed. Hitting a recall target on training data does not guarantee it on new data. With 53 positives the test-set numbers are also noisy: one patient is almost 2 percentage points of recall. A real project would pick the threshold on out-of-fold predictions and report an interval.

![results](figures/results.png)

Permutation importance puts shape and texture measures (worst symmetry, worst texture, concavity) on top, but the scores are small and many of the 30 features are strongly correlated (radius, perimeter and area say nearly the same thing), so shuffling one at a time understates how much information each carries. It is a hint about what the model uses, not a ranking to trust.

## Layout

```
src/pipeline.py   data loading, candidate models, cross-validation, threshold helper
run.py            runs the whole comparison and saves the figure
tests/            data and helper checks
```

## Run

```
pip install -r requirements.txt
python run.py
pytest
```

## Limitations

A small, clean, well-studied dataset: near-perfect scores here say little about how a model would do on messy clinical data. There is no external validation set, no calibration check, and nothing in this project is medical advice.
