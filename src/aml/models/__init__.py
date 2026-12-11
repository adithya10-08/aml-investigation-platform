"""Model training and inference (Phases 3-4, written by you).

Planned modules:
  split.py    - time-based train/val/test split
  train.py    - LogisticRegression, RandomForest, XGBoost, IsolationForest; log runs to MLflow
  evaluate.py - PR-AUC, recall/precision at a fixed alert budget, confusion matrix
  explain.py  - SHAP values -> top-k reason codes stored in alerts.reasons
  score.py    - batch-score transactions and write the alerts table
"""
