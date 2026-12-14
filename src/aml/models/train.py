"""Train and compare models on a time-based split.

    python -m aml.models.train            # uses data/processed/features.parquet

Experiments (all evaluated on the same held-out, later-in-time test period):
  logreg            Logistic Regression, class_weight=balanced (linear baseline)
  random_forest     Random Forest, class_weight=balanced_subsample
  xgboost           XGBoost, scale_pos_weight = negatives/positives
  xgboost_smote     XGBoost on SMOTE-oversampled training data (is SMOTE worth it?)
  xgboost_no_graph  XGBoost without graph features (ablation: do graph features help?)
  isolation_forest  unsupervised anomaly score (no labels used)

The deployed model is the best tree model by VALIDATION PR-AUC (tree models can be
explained exactly with SHAP). Its threshold is chosen on validation, never on test.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from aml.features.build import feature_columns
from aml.models.evaluate import best_f1_threshold, evaluate

ARTIFACTS = Path("artifacts")


DEVICE = "cpu"


def _xgb(pos_weight: float, seed: int, **params) -> XGBClassifier:
    base = dict(device=DEVICE, n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
                eval_metric="aucpr", n_jobs=-1, random_state=seed)
    base.update(params)
    return XGBClassifier(scale_pos_weight=pos_weight, **base)


def tune_xgb(X, y, Xv, yv, pos_weight, n_iter, seed) -> dict:
    """Small random search on validation PR-AUC."""
    rng = np.random.default_rng(seed)
    best, best_score = {}, -1.0
    for _ in range(n_iter):
        params = dict(max_depth=int(rng.choice([4, 6, 8, 10])),
                      learning_rate=float(rng.choice([0.03, 0.05, 0.1])),
                      n_estimators=int(rng.choice([300, 500, 800])),
                      min_child_weight=int(rng.choice([1, 5, 10])),
                      subsample=float(rng.choice([0.7, 0.8, 1.0])))
        m = _xgb(pos_weight, seed, **params).fit(X, y)
        s = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
        print(f"  tune {params} -> val PR-AUC {s:.4f}")
        if s > best_score:
            best, best_score = params, s
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    ap.add_argument("--tune", type=int, default=6, help="random-search iterations for XGBoost")
    ap.add_argument("--budget", type=float, default=0.002,
                    help="alert budget: fraction of transactions investigators can review")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help='"cuda" to train XGBoost on an NVIDIA GPU')
    ap.add_argument("--skip", nargs="*", default=[], help="experiments to skip")
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device

    df = pl.read_parquet(args.features)
    cols = feature_columns(df)
    cols_ng = feature_columns(df, include_graph=False)
    parts = {s: df.filter(pl.col("split") == s) for s in ("train", "val", "test")}
    y = {s: parts[s]["is_laundering"].cast(pl.Int8).to_numpy() for s in parts}
    X = {s: parts[s].select(cols).to_numpy().astype(np.float32) for s in parts}
    pos_weight = float((y["train"] == 0).sum() / max(1, y["train"].sum()))
    print(f"train {len(y['train']):,} / val {len(y['val']):,} / test {len(y['test']):,} rows; "
          f"positives {y['train'].sum():,} / {y['val'].sum():,} / {y['test'].sum():,}")

    results, models = {}, {}

    def record(name, model, score_fn, cols_used):
        t = time.time()
        sv, st = score_fn("val"), score_fn("test")
        thr = best_f1_threshold(y["val"], sv)
        results[name] = {"val": evaluate(y["val"], sv, thr, args.budget),
                         "test": evaluate(y["test"], st, thr, args.budget)}
        models[name] = (model, cols_used, thr)
        r = results[name]["test"]
        print(f"{name:18s} test PR-AUC {r['pr_auc']:.4f}  ROC-AUC {r['roc_auc']:.4f}  "
              f"F1 {r['f1']:.4f}  ({time.time() - t:.0f}s scoring)")

    def run(name, build):
        if name in args.skip:
            return
        t = time.time()
        print(f"training {name} ...")
        build()
        print(f"  {name} done in {time.time() - t:.0f}s")

    def logreg():
        m = make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000)).fit(X["train"], y["train"])
        record("logreg", m, lambda s: m.predict_proba(X[s])[:, 1], cols)

    def rf():
        m = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=5,
                                   max_samples=0.3, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=args.seed).fit(X["train"], y["train"])
        record("random_forest", m, lambda s: m.predict_proba(X[s])[:, 1], cols)

    best_params: dict = {}

    def xgb():
        nonlocal best_params
        if args.tune:
            best_params = tune_xgb(X["train"], y["train"], X["val"], y["val"],
                                   pos_weight, args.tune, args.seed)
        m = _xgb(pos_weight, args.seed, **best_params).fit(X["train"], y["train"])
        record("xgboost", m, lambda s: m.predict_proba(X[s])[:, 1], cols)

    def xgb_smote():
        from imblearn.over_sampling import SMOTE
        Xs, ys = SMOTE(sampling_strategy=0.1, random_state=args.seed).fit_resample(
            X["train"], y["train"])
        m = _xgb(1.0, args.seed, **best_params).fit(Xs, ys)
        record("xgboost_smote", m, lambda s: m.predict_proba(X[s])[:, 1], cols)

    def xgb_no_graph():
        Xn = {s: parts[s].select(cols_ng).to_numpy().astype(np.float32) for s in parts}
        m = _xgb(pos_weight, args.seed, **best_params).fit(Xn["train"], y["train"])
        record("xgboost_no_graph", m, lambda s: m.predict_proba(Xn[s])[:, 1], cols_ng)

    def iforest():
        m = IsolationForest(n_estimators=200, max_samples=min(256 * 64, len(y["train"])),
                            random_state=args.seed, n_jobs=-1).fit(X["train"])
        record("isolation_forest", m, lambda s: -m.score_samples(X[s]), cols)

    for name, fn in [("logreg", logreg), ("random_forest", rf), ("xgboost", xgb),
                     ("xgboost_smote", xgb_smote), ("xgboost_no_graph", xgb_no_graph),
                     ("isolation_forest", iforest)]:
        run(name, fn)

    tree_models = [n for n in ("xgboost", "random_forest", "xgboost_smote") if n in results]
    chosen = max(tree_models, key=lambda n: results[n]["val"]["pr_auc"])
    model, used_cols, thr = models[chosen]
    ARTIFACTS.mkdir(exist_ok=True)
    version = f"{chosen}-{time.strftime('%Y%m%d-%H%M%S')}"
    joblib.dump({"model": model, "features": used_cols, "threshold": thr, "version": version,
                 "name": chosen}, ARTIFACTS / "model.joblib")
    report = {"chosen_model": chosen, "version": version, "xgb_params": best_params,
              "alert_budget": args.budget, "n_features": len(cols), "results": results,
              "dataset_rows": {s: int(len(y[s])) for s in y},
              "positives": {s: int(y[s].sum()) for s in y}}
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2))
    (ARTIFACTS / "metrics.md").write_text(metrics_markdown(report))
    print(f"\nChosen model: {chosen} (by validation PR-AUC). Saved to artifacts/.")
    print(metrics_markdown(report))


def metrics_markdown(report: dict) -> str:
    b = report["alert_budget"]
    lines = [
        f"Test period results (threshold chosen on validation; alert budget = top {b:.1%}).",
        f"Test rows: {report['dataset_rows']['test']:,}, laundering: "
        f"{report['positives']['test']:,}.",
        "",
        f"| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Precision@{b:g} | Recall@{b:g} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in report["results"].items():
        t = r["test"]
        mark = " (chosen)" if name == report["chosen_model"] else ""
        lines.append(
            f"| {name}{mark} | {t['pr_auc']:.4f} | {t['roc_auc']:.4f} | {t['precision']:.4f} | "
            f"{t['recall']:.4f} | {t['f1']:.4f} | {t[f'precision_at_{b:g}']:.4f} | "
            f"{t[f'recall_at_{b:g}']:.4f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
