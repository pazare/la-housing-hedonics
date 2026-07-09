"""Overnight driver: the full technique sweep + causal ML on top of the baseline pipeline.

Runs (each stage guarded and saved incrementally so a long run never loses progress):
  0. the baseline pipeline (figures/tables/results.json),
  1. the hyperparameter-tuned nested-CV sweep across ~10 learners (random + spatial),
  2. a stacked super-learner evaluated under the same regimes,
  3. the chosen hyperparameters per learner,
  4. causal Double/Debiased ML treatment effects,
  5. partial-dependence panels for the top drivers.

Writes tables/results_full.json, tables/*.tex, figures/*, and extends tables/macros.tex.
Run with the isolated env:  .venv/bin/python -m la_housing.pipeline_full
"""
from __future__ import annotations

import json
import time
import warnings

from sklearn.model_selection import cross_val_predict

from . import tables
from .config import TABLES_DIR, feature_spec
from .data.load import load_modeling_frame
from .models import causal, tuning
from .models.evaluation import pooled_scores
from .viz import figures as F

warnings.filterwarnings("ignore")

RESULTS_FULL = TABLES_DIR / "results_full.json"


def _save(obj):
    RESULTS_FULL.write_text(json.dumps(obj, indent=2, default=str))


def _extend_macros(full: dict) -> None:
    """Append advanced-analysis macros to tables/macros.tex."""
    lines = ["% --- advanced analysis (pipeline_full) ---"]

    def cmd(n, v):
        lines.append(rf"\newcommand{{\{n}}}{{{v}}}")

    tuned = full.get("tuned", [])
    if tuned:
        rnd = [t for t in tuned if t["cv"] == "random"]
        if rnd:
            best = max(rnd, key=lambda t: t["r2_mean"])
            spt = next((t for t in tuned if t["cv"] == "spatial" and t["model"] == best["model"]), None)
            cmd("BestTunedModel", best["model"])
            cmd("BestTunedRandomRtwo", f"{best['r2_mean']:.3f}")
            if spt:
                cmd("BestTunedSpatialRtwo", f"{spt['r2_mean']:.3f}")
    coast = next((c for c in full.get("causal", []) if "coast" in c["treatment"].lower()
                  and c.get("pct_effect") is not None), None)
    if coast:
        cmd("CoastDMLpct", f"{coast['pct_effect']:+.1f}\\%")
        cmd("CoastDMLtheta", f"{coast['theta']:.3f}")
        cmd("CoastDMLci", f"[{coast['ci_low']:.2f}, {coast['ci_high']:.2f}]")
    with open(TABLES_DIR / "macros.tex", "a") as fh:
        fh.write("\n" + "\n".join(lines) + "\n")


def main() -> dict:
    t0 = time.time()
    ds = load_modeling_frame()
    spec = feature_spec(include_location=True)
    full: dict = {"n_homes": ds.n}
    _save(full)

    # 0. Baseline pipeline (reuse) --------------------------------------------
    print("[0] baseline pipeline ...")
    try:
        from . import pipeline as base
        base.main()
        full["baseline"] = json.loads((TABLES_DIR / "results.json").read_text())
        _save(full)
    except Exception as e:
        print("  baseline failed:", e)

    # 1. Tuned nested-CV sweep (incremental) ----------------------------------
    print("[1] tuned technique sweep (nested CV) ...")
    tuned_rows: list[dict] = []

    def on_row(row):
        tuned_rows.append(row)
        full["tuned"] = tuned_rows
        _save(full)

    try:
        tuning.nested_cv(ds, spec, n_iter=24, inner_cv=3, outer_splits=5, on_row=on_row)
    except Exception as e:
        print("  tuned sweep failed:", e)

    # 2. Stacked super-learner under both regimes -----------------------------
    print("[2] stacked super-learner ...")
    try:
        stack = tuning.build_stack(ds, spec)
        X, y = ds.frame[spec.all], ds.y.to_numpy()
        for regime, plan in tuning.outer_plans(ds, n_splits=5).items():
            oof = cross_val_predict(stack, X, y, cv=plan.splitter, groups=plan.groups, n_jobs=1)
            s = pooled_scores(y, oof, groups=plan.groups)
            tuned_rows.append({"model": "Stacked ensemble", "cv": regime,
                               "r2_mean": s["r2"], "r2_sd": s["r2_se"],
                               "rmse_mean": s["rmse"],
                               "n_folds": plan.splitter.get_n_splits(X, y, plan.groups)})
            print(f"  stack [{regime}] R2={s['r2']:+.3f}")
        full["tuned"] = tuned_rows
        _save(full)
    except Exception as e:
        print("  stacking failed:", e)

    if tuned_rows:
        import pandas as pd
        tdf = pd.DataFrame(tuned_rows)
        tables.write_tuned_comparison(tdf)
        F.fig_tuned_comparison(tdf)

    # 3. Chosen hyperparameters ----------------------------------------------
    print("[3] best hyperparameters ...")
    try:
        hp = tuning.best_hyperparameters(ds, spec, n_iter=30, inner_cv=5)
        full["hyperparameters"] = hp.to_dict("records")
        tables.write_hyperparameters(hp)
        _save(full)
    except Exception as e:
        print("  hyperparameters failed:", e)

    # 4. Causal Double ML -----------------------------------------------------
    print("[4] causal Double ML ...")
    try:
        _, cres = causal.run_causal(ds)
        full["causal"] = [{"treatment": r.treatment, "theta": r.theta, "se": r.se,
                           "ci_low": r.ci_low, "ci_high": r.ci_high, "naive": r.naive,
                           "ols_adjusted": r.ols_adjusted, "pct_effect": r.pct_effect,
                           "n_treated": r.n_treated} for r in cres]
        tables.write_causal(cres)
        F.fig_causal(cres)
        # Estimand robustness: coastal premium under progressively richer control sets.
        rob = causal.coast_robustness(ds)
        tables.write_coast_robustness(rob)
        full["coast_robustness"] = rob.to_dict("records")
        _save(full)
    except Exception as e:
        print("  causal failed:", e)

    # 5. Partial dependence (stacked ensemble) --------------------------------
    print("[5] partial dependence ...")
    try:
        stack = tuning.build_stack(ds, spec)
        Xf, yf = ds.frame[spec.all], ds.y.to_numpy()
        stack.fit(Xf, yf)
        feats = [f for f in ["miles_from_coast", "median_income",
                             "top_1000_restaurants_3miles", "livingArea"] if f in Xf.columns]
        F.fig_partial_dependence(stack, Xf, feats)
    except Exception as e:
        print("  partial dependence failed:", e)

    _extend_macros(full)
    full["runtime_min"] = round((time.time() - t0) / 60, 1)
    _save(full)
    print(f"\n[done] full pipeline in {full['runtime_min']} min -> {RESULTS_FULL}")
    return full


if __name__ == "__main__":
    main()
