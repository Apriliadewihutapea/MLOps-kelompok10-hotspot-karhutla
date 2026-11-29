"""Training + experiment tracking (K2) + pendaftaran registry (K3).

Menjalankan >= 10 run MLflow dengan 4 algoritma:
  baseline persistensi (1) · Logistic Regression (3) · Random Forest (2) · LightGBM + Optuna (1 parent + N nested)
Model terbaik (val PR-AUC) didaftarkan ke registry; menjadi @champion bila lolos ambang promosi
(params.yaml -> promotion), selain itu @challenger.

    MLFLOW_TRACKING_URI=http://localhost:5000 python -m src.models.train
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..data.config import PROCESSED, ROOT, load_params
from ..features.preprocess import make_preprocessor, split_xy
from .baseline import PersistenceClassifier
from .evaluate import best_threshold, metrics, save_plots
from .registry import CHALLENGER, get_alias, promote, setup

# Tipe yang diizinkan saat model diserialisasi dengan skops (format default MLflow 3, lebih aman dari pickle)
TRUSTED_TYPES = [
    "collections.OrderedDict", "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMClassifier",
    "sklearn.tree._tree.Tree", "src.models.baseline.PersistenceClassifier",
]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_splits(data_dir: Path = PROCESSED) -> dict[str, pd.DataFrame]:
    return {s: pd.read_parquet(data_dir / f"{s}.parquet") for s in ["train", "val", "test"]}


def data_tags(data_dir: Path = PROCESSED) -> dict[str, str]:
    meta = json.loads((data_dir / "metadata.json").read_text())
    tags = {"data.dataset_sha256": meta["dataset_sha256"], "git.commit": git_commit()}
    tags.update({f"data.{k}_sha256": v["sha256"] for k, v in meta["files"].items()})
    return tags


def lgbm(params: dict, seed: int) -> Pipeline:
    clf = lgb.LGBMClassifier(**params, random_state=seed, n_jobs=-1, verbose=-1)
    return Pipeline([("prep", make_preprocessor(scale=False)), ("model", clf)])


def evaluate_and_log(pipe, data: dict, p: dict, tag_dir: Path, log_model: bool = True) -> dict:
    """Fit, pilih ambang di val, log metrik train/val/test + plot + model ke run MLflow aktif."""
    Xtr, ytr = split_xy(data["train"])
    pipe.fit(Xtr, ytr)
    probas = {s: pipe.predict_proba(split_xy(d)[0])[:, 1] for s, d in data.items()}
    ys = {s: split_xy(d)[1] for s, d in data.items()}
    thr = best_threshold(ys["val"], probas["val"], p["train"]["min_recall"])
    m = {"threshold": thr}
    for s in data:
        m.update(metrics(ys[s], probas[s], thr, prefix=f"{s}_"))
    mlflow.log_metrics(m)
    for path in save_plots(ys["val"], probas["val"], thr, tag_dir, "val"):
        mlflow.log_artifact(str(path), "plots")
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        names = pipe.named_steps["prep"].get_feature_names_out()
        fi = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
        mlflow.log_text(fi.to_string(), "feature_importance.txt")
    if log_model:
        info = mlflow.sklearn.log_model(pipe, name="model", input_example=split_xy(data["val"])[0].head(3),
                                        skops_trusted_types=TRUSTED_TYPES)
        m["model_uri"] = info.model_uri
    return m


def run_candidate(name: str, pipe, params_to_log: dict, data, p, tags, tmp: Path) -> dict:
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({**tags, "algorithm": name.split("-")[0]})
        mlflow.log_params(params_to_log)
        m = evaluate_and_log(pipe, data, p, tmp / name)
        print(f"[train] {name:<28} val_pr_auc={m['val_pr_auc']:.3f} val_f1={m['val_f1']:.3f}")
        return {"name": name, "run_id": run.info.run_id, **m}


def tune_lightgbm(data, p, tags, tmp: Path) -> dict:
    seed = p["split"]["random_state"]
    Xtr, ytr = split_xy(data["train"])
    Xva, yva = split_xy(data["val"])

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.set_tags({**tags, "algorithm": "lightgbm"})
            mlflow.log_params(params)
            pipe = lgbm(params, seed).fit(Xtr, ytr)
            m = metrics(yva, pipe.predict_proba(Xva)[:, 1], 0.5, prefix="val_")
            mlflow.log_metrics(m)
        return m["val_pr_auc"]

    with mlflow.start_run(run_name="lightgbm-optuna") as parent:
        mlflow.set_tags({**tags, "algorithm": "lightgbm", "tuning": "optuna"})
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=p["train"]["optuna_trials"])
        best = {**study.best_params, "subsample_freq": 1}
        mlflow.log_params(best)
        mlflow.log_metric("optuna_best_val_pr_auc", study.best_value)
        m = evaluate_and_log(lgbm(best, seed), data, p, tmp / "lightgbm")
        print(f"[train] {'lightgbm-optuna':<28} val_pr_auc={m['val_pr_auc']:.3f} val_f1={m['val_f1']:.3f}")
        return {"name": "lightgbm-optuna", "run_id": parent.info.run_id, **m}


def register_best(results: list[dict], p: dict, client, name: str) -> dict:
    key = p["train"]["select_metric"]
    best = max(results, key=lambda r: r[key])
    mv = mlflow.register_model(best["model_uri"], name)
    client.set_model_version_tag(name, mv.version, "threshold", str(best["threshold"]))
    client.set_model_version_tag(name, mv.version, "candidate", best["name"])
    pr = p["promotion"]
    passed = best["test_f1"] >= pr["min_test_f1"] and best["test_recall"] >= pr["min_test_recall"]
    has_champion = get_alias(client, name, "champion") is not None
    if passed and not has_champion:
        promote(client, name, mv.version)
    else:
        client.set_registered_model_alias(name, CHALLENGER, mv.version)
        why = "sudah ada champion (pakai retrain/promote)" if passed else "belum lolos ambang promosi"
        print(f"[train] v{mv.version} -> @{CHALLENGER} ({why})")
    return {"best": best["name"], "version": mv.version, "passed_promotion_gate": passed}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=PROCESSED)
    ap.add_argument("--trials", type=int, default=None, help="timpa jumlah trial Optuna (mis. 3 untuk uji cepat)")
    args = ap.parse_args(argv)
    p = load_params()
    if args.trials:
        p["train"]["optuna_trials"] = args.trials
    client, model_name = setup(p)
    mlflow.set_experiment(p["train"]["experiment"])
    data, tags, seed = load_splits(args.data_dir), data_tags(args.data_dir), p["split"]["random_state"]
    results = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        results.append(run_candidate("baseline-persistence", Pipeline([("model", PersistenceClassifier())]),
                                     {"rule": "hs_lag1 > 0"}, data, p, tags, tmp))
        for C in p["train"]["logreg_C"]:
            pipe = Pipeline([("prep", make_preprocessor(True)),
                             ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=3000))])
            results.append(run_candidate(f"logreg-C{C}", pipe, {"C": C, "class_weight": "balanced"},
                                         data, p, tags, tmp))
        for i, cfg in enumerate(p["train"]["rf_configs"]):
            rf = RandomForestClassifier(**cfg, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
            pipe = Pipeline([("prep", make_preprocessor(False)), ("model", rf)])
            results.append(run_candidate(f"randomforest-{i + 1}", pipe, cfg, data, p, tags, tmp))
        results.append(tune_lightgbm(data, p, tags, tmp))
    summary = {"candidates": results, **register_best(results, p, client, model_name)}
    out = ROOT / "reports" / "train_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(results)[["name", "val_pr_auc", "val_f1", "val_recall", "test_f1", "test_recall"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
