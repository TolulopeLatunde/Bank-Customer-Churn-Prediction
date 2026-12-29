# Bank customer churn prediction

## Decision context
Prioritise customers for retention outreach while balancing missed churn and unnecessary contact. This is a portfolio study, not a deployed decision system.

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
The default illustrative cost ratio is five units per false negative and one per false positive. Change with `--fn-cost` and `--fp-cost`. Compare scenario cost with an all-negative policy. These are assumptions, not realised financial savings. Operational capacity, intervention effectiveness and real costs must be validated separately.

## Original work and limitations
The original notebook is retained as exploratory work. It explores customer characteristics and logistic regression; one experiment evaluates on training data. The existing CSV is preserved, but its provenance and licensing require verification before redistribution or use. The new benchmark does not validate historical results. Synthetic results are not evidence of real-world performance. Real deployment requires temporal/group validation, fairness review, monitoring and appropriate governance.
