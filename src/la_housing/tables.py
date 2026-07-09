"""Write analysis results as standalone booktabs LaTeX tables the paper ``\\input``s.

Keeping every number in a generated ``.tex`` file means the manuscript can never drift
from the code: ``make analysis`` regenerates the tables, ``make paper`` typesets them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import TABLES_DIR
from .labels import pretty

_ESC = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}


def _esc(s) -> str:
    s = str(s)
    for k, v in _ESC.items():
        s = s.replace(k, v)
    return s


def booktabs(
    df: pd.DataFrame,
    caption: str,
    label: str,
    filename: str,
    align: str | None = None,
    note: str | None = None,
    resize: bool = False,
) -> Path:
    cols = list(df.columns)
    align = align or ("l" + "r" * (len(cols) - 1))
    # Column headers are author-controlled and may contain intentional LaTeX/math
    # ($R^2$, \%); leave them raw. Body cells are data-derived, so escape them.
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
    ]
    if resize:  # scale wide tables to the text width
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines += [
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(str(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_esc(v) for v in row.tolist()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if resize:
        lines.append(r"}")
    if note:
        lines.append(rf"\par\smallskip\footnotesize\emph{{Note.}} {note}")
    lines.append(r"\end{table}")
    path = TABLES_DIR / filename
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_model_comparison(res_random: pd.DataFrame, res_spatial: pd.DataFrame) -> Path:
    r = res_random.set_index("model")
    s = res_spatial.set_index("model")
    out = pd.DataFrame(
        {
            "Model": r.index,
            "$R^2$ random": [
                f"{_fmt(r.loc[m, 'r2_mean'])} ({_fmt(r.loc[m, 'r2_sd'], 2)})" for m in r.index
            ],
            "$R^2$ spatial": [
                f"{_fmt(s.loc[m, 'r2_mean'])} ({_fmt(s.loc[m, 'r2_sd'], 2)})"
                if m in s.index
                else "--"
                for m in r.index
            ],
            "RMSE random": [_fmt(r.loc[m, "rmse_mean"]) for m in r.index],
            "MAE random": [_fmt(r.loc[m, "mae_mean"]) for m in r.index],
        }
    )
    return booktabs(
        out,
        "Out-of-sample performance under a unified cross-validation protocol. "
        "Identical folds score every model; parentheses hold block-aware bootstrap "
        "standard errors of the pooled out-of-fold $R^2$.",
        "tab:models",
        "model_comparison.tex",
        note="The target reads $\\log$(price per square foot). Random and spatial-block folds share the same data; "
        "the gap measures skill attributable to spatial interpolation.",
    )


def write_hedonic(coef_table: pd.DataFrame, k: int = 15) -> Path:
    tbl = coef_table[coef_table.term != "const"].copy()
    tbl = tbl.reindex(tbl.coef.abs().sort_values(ascending=False).index).head(k)
    out = pd.DataFrame(
        {
            "Attribute": tbl.term.map(pretty),
            "Std. coef.": tbl.coef.map(lambda v: _fmt(v)),
            "95\\% CI": [
                f"[{_fmt(a, 2)}, {_fmt(b, 2)}]"
                for a, b in zip(tbl.ci_low, tbl.ci_high, strict=False)
            ],
            "$p$": tbl.p.map(lambda v: "<0.001" if v < 1e-3 else _fmt(v, 3)),
        }
    )
    return booktabs(
        out,
        "Largest standardized associations with log price per square foot "
        "(OLS with HC3 robust standard errors).",
        "tab:hedonic",
        "hedonic.tex",
        note="Associative rather than causal. Coefficients apply to standardized predictors, so magnitudes compare directly.",
    )


def write_vif(vif: pd.DataFrame, k: int = 12) -> Path:
    out = vif.head(k).copy()
    out["feature"] = out["feature"].map(pretty)
    out["VIF"] = out["VIF"].map(lambda v: _fmt(v, 2))
    out.columns = ["Feature", "VIF"]
    return booktabs(
        out,
        "Variance-inflation factors for numeric predictors (largest shown).",
        "tab:vif",
        "vif.tex",
        note="VIF $>$ 10 signals collinearity; the two school-count radii approach redundancy.",
    )


def write_cluster_profile(profile: pd.DataFrame) -> Path:
    out = profile.copy()
    for c in out.columns:
        if c != "cluster":
            out[c] = out[c].map(lambda v: _fmt(v, 2))
    out = out.rename(
        columns={
            "cluster": "Cluster",
            "mean_log_ppsf": "Mean log ppsf",
            "median_income": "Median income",
            "violent_crime_per_person": "Viol. crime/person",
            "density_per_mi2": "Density/mi$^2$",
            "school_count": "Schools",
            "miles_from_coast": "Coast (mi)",
            "livingArea": "Living area",
            "yearBuilt": "Year built",
        }
    )
    return booktabs(
        out,
        "k-means cluster profiles (feature means).",
        "tab:clusters",
        "cluster_profile.tex",
        resize=True,
    )


def write_tuned_comparison(tuned_df: pd.DataFrame) -> Path:
    rnd = tuned_df[tuned_df.cv == "random"].set_index("model")
    spt = tuned_df[tuned_df.cv == "spatial"].set_index("model")
    order = rnd["r2_mean"].sort_values(ascending=False).index
    out = pd.DataFrame({
        "Learner": order,
        "$R^2$ random": [f"{_fmt(rnd.loc[m, 'r2_mean'])} ({_fmt(rnd.loc[m, 'r2_sd'], 2)})" for m in order],
        "$R^2$ spatial": [f"{_fmt(spt.loc[m, 'r2_mean'])} ({_fmt(spt.loc[m, 'r2_sd'], 2)})"
                          if m in spt.index else "--" for m in order],
        "RMSE random": [_fmt(rnd.loc[m, "rmse_mean"]) for m in order],
    })
    return booktabs(
        out, "Hyperparameter-tuned learners under nested cross-validation. An inner "
             "randomized search tunes each learner on every outer training fold; the "
             "held-out outer folds supply the reported $R^2$ (pooled, with block-aware "
             "bootstrap standard errors in parentheses).",
        "tab:tuned", "tuned_comparison.tex",
        note="Tuning explores elastic-net penalties, kernel/tree/boosting depths and rates, and "
             "network widths. The random-vs-spatial gap persists after tuning.")


def write_causal(results) -> Path:
    def pct(r):  # bare % here; booktabs _esc adds the backslash
        return f"{r.pct_effect:+.1f}%" if r.pct_effect is not None else "--"
    out = pd.DataFrame({
        "Treatment": [r.treatment for r in results],
        "$n$ treated": [(str(r.n_treated) if r.n_treated is not None else "--") for r in results],
        "Naive": [_fmt(r.naive) for r in results],
        "OLS-adj.": [_fmt(r.ols_adjusted) for r in results],
        "Double ML": [_fmt(r.theta) for r in results],
        "95\\% CI": [f"[{_fmt(r.ci_low, 2)}, {_fmt(r.ci_high, 2)}]" for r in results],
        "Effect": [pct(r) for r in results],
    })
    return booktabs(
        out, "Treatment effects on log price per square foot: naive difference, "
             "linear-adjusted OLS, and cross-fitted Double/Debiased ML.",
        "tab:causal", "causal.tex",
        note="Double ML uses random cross-fitting with gradient-boosted nuisances "
             "(Chernozhukov et al. 2018); a spatial block bootstrap supplies the 95\\% CIs. "
             "``Effect'' gives the implied percentage change for a binary treatment. These "
             "estimates adjust for confounding yet remain observational --- causal only under "
             "ignorability given the controls --- and the coastal treatment rests on a modest "
             "$n$ treated.")


def write_coast_robustness(df) -> Path:
    out = pd.DataFrame({
        "Control set": df["Control set"],
        "Double ML $\\theta$": df["Double ML"].map(lambda v: _fmt(v, 3)),
        "95\\% CI": [f"[{_fmt(a, 2)}, {_fmt(b, 2)}]" for a, b in zip(df.ci_low, df.ci_high, strict=False)],
        "Effect": df["pct"].map(lambda v: f"{v:+.1f}%"),  # _esc adds the backslash
    })
    return booktabs(
        out, "Coastal-premium Double ML under progressively richer control sets.",
        "tab:coast_robust", "coast_robustness.tex",
        note="Structural-only approximates the total premium; adding amenities and city fixed "
             "effects isolates the direct effect net of the channels coastal location works through.")


def write_hyperparameters(hp: pd.DataFrame) -> Path:
    out = pd.DataFrame({
        "Learner": hp["model"],
        "CV RMSE": hp["cv_rmse"].map(lambda v: _fmt(v, 3)),
        "Selected hyperparameters": hp["params"],
    })
    return booktabs(out, "Hyperparameters selected by inner cross-validation (full sample).",
                    "tab:hyper", "hyperparameters.tex", align="llp{8.2cm}")


def write_data_dictionary(dd: pd.DataFrame) -> Path:
    out = dd.rename(
        columns={
            "variable": "Variable",
            "dtype": "Type",
            "n_missing": "Missing",
            "n_unique": "Unique",
            "example": "Example",
        }
    )
    return booktabs(
        out,
        "Data dictionary for the analysis table.",
        "tab:datadict",
        "data_dictionary.tex",
        align="llrrl",
    )
