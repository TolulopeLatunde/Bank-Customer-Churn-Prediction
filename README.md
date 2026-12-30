# Bank customer churn prediction

I built this project to explore which customers might need retention outreach and how the choice of threshold changes who gets contacted.

## Reproducible benchmark
```sh
python -m pip install -r requirements.txt
python evaluate.py
python -m pytest -q
```
The default dataset is synthetic. Use `python evaluate.py --csv /path/to/data.csv --output real-metrics.json` only with a validated, appropriately licensed dataset containing binary target `churn`. Review feature availability and remove any identifiers or post-outcome variables before use.

## Methodology
Stratified 60/20/20 training, validation and test split; training-only preprocessing; class-weighted logistic regression; validation-only threshold selection; held-out precision, recall, average precision, ROC AUC and confusion matrix. Average precision should be interpreted relative to prevalence. Scores are not calibrated probabilities.

## Business scenario
The default illustrative cost ratio is five units per false negative and one per false positive. Change with `--fn-cost` and `--fp-cost`. Compare scenario cost with an all-negative policy. The costs are illustrative. An operational estimate would need real costs, team capacity and evidence that the intervention works.

## How the project developed
My first notebook explored customer characteristics and logistic regression. One experiment used training data for evaluation, so I added a separate benchmark with a held-out test split. The CSV's provenance and licence need verification before reuse. The synthetic benchmark shows how the evaluation works. A live decision system would also need temporal or group validation, fairness review and monitoring.
