"""All publication figures. Each function saves a vector PDF (for LaTeX) + PNG preview
and returns the PDF path. Forms are chosen by the data's job; color follows the validated
palette (sequential blue for magnitude, blue-red diverging for signed residuals/effects).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import FIGURES_DIR
from ..labels import pretty
from . import theme as T


def _save(fig, name: str) -> Path:
    fig.tight_layout()
    pdf = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(FIGURES_DIR / f"{name}.png")
    plt.close(fig)
    return pdf


def fig_target_distribution(ds, name="fig_target_distribution") -> Path:
    T.apply_theme()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    pps = ds.frame["pricePerSquareFoot"]
    ax[0].hist(pps, bins=80, color=T.SEQ_BLUE[3], edgecolor="white", linewidth=0.3)
    ax[0].set_title("Price per square foot (raw)")
    ax[0].set_xlabel("USD / sqft")
    ax[0].set_ylabel("Listings")
    ax[0].annotate(
        "heavy right tail",
        xy=(0.6, 0.6),
        xycoords="axes fraction",
        color=T.INK_SECONDARY,
        fontsize=10,
    )
    y = ds.y
    ax[1].hist(y, bins=80, density=True, color=T.SEQ_BLUE[2], edgecolor="white", linewidth=0.3)
    y.plot.kde(ax=ax[1], color=T.NEG, linewidth=2)
    ax[1].set_title("log(price per square foot) — modeling target")
    ax[1].set_xlabel("log USD / sqft")
    ax[1].set_ylabel("Density")
    ax[1].set_xlim(y.min(), y.max())
    return _save(fig, name)


def fig_correlation(ds, cols, name="fig_correlation") -> Path:
    T.apply_theme()
    corr = ds.frame[cols].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    im = ax.imshow(corr, cmap=T.DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    ax.set_title("Correlations among numeric attributes")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    return _save(fig, name)


def fig_hedonic_coefs(coef_table, k=18, name="fig_hedonic_coefs") -> Path:
    T.apply_theme()
    tbl = coef_table[coef_table.term != "const"].copy()
    tbl = tbl.reindex(tbl.coef.abs().sort_values(ascending=False).index).head(k)
    tbl = tbl.sort_values("coef")
    tbl["label"] = tbl.term.map(pretty)
    colors = [T.POS if c > 0 else T.NEG for c in tbl.coef]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.barh(
        tbl.label,
        tbl.coef,
        color=colors,
        height=0.66,
        xerr=(tbl.coef - tbl.ci_low).abs(),
        error_kw=dict(ecolor=T.INK_SECONDARY, lw=1),
    )
    ax.axvline(0, color=T.INK, linewidth=0.8)
    ax.set_title("Standardized hedonic associations with log price/sqft")
    ax.set_xlabel("Standardized coefficient (95% HC3 CI)")
    ax.tick_params(axis="y", labelsize=8)
    return _save(fig, name)


def fig_model_comparison(res_random, res_spatial, name="fig_model_comparison") -> Path:
    T.apply_theme()
    m = (
        res_random[["model", "r2_mean", "r2_sd"]]
        .rename(columns={"r2_mean": "random", "r2_sd": "random_sd"})
        .merge(
            res_spatial[["model", "r2_mean", "r2_sd"]].rename(
                columns={"r2_mean": "spatial", "r2_sd": "spatial_sd"}
            ),
            on="model",
        )
    )
    m = m[m.model != "Baseline (mean)"].sort_values("random", ascending=True)
    y = np.arange(len(m))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ax.barh(
        y + h / 2,
        m["random"],
        height=h,
        color=T.CATEGORICAL[0],
        label="Random CV",
        xerr=m["random_sd"],
        error_kw=dict(ecolor=T.INK_SECONDARY, lw=0.8),
    )
    ax.barh(
        y - h / 2,
        m["spatial"],
        height=h,
        color=T.CATEGORICAL[2],
        label="Spatial-block CV",
        xerr=m["spatial_sd"],
        error_kw=dict(ecolor=T.INK_SECONDARY, lw=0.8),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(m.model)
    ax.set_xlabel("Out-of-sample $R^2$")
    ax.set_title("Predictive skill: random vs. spatially honest cross-validation")
    ax.legend(loc="lower right")
    return _save(fig, name)


def _draw_tracts(ax, tract_polys) -> None:
    """Draw census-tract polygons as a light geographic basemap (context, no tiles/keys)."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPoly
    patches = []
    for poly in tract_polys:
        try:
            patches.append(MplPoly(np.asarray(poly.exterior.coords), closed=True))
        except Exception:
            continue
    if patches:
        pc = PatchCollection(patches, facecolor="#f2f1ee", edgecolor="#d7d5cf",
                             linewidths=0.3, zorder=0)
        ax.add_collection(pc)


def fig_spatial_value(coords, values, title, cbar_label, name, cmap=None, diverging=False,
                      tract_polys=None) -> Path:
    T.apply_theme()
    cmap = cmap or (T.DIV_CMAP if diverging else T.SEQ_CMAP)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    if tract_polys:
        _draw_tracts(ax, tract_polys)
    if diverging:
        vmax = np.nanpercentile(np.abs(values), 98)
        kw = dict(vmin=-vmax, vmax=vmax)
    else:
        kw = dict(vmin=np.nanpercentile(values, 2), vmax=np.nanpercentile(values, 98))
    sc = ax.scatter(
        coords[:, 0], coords[:, 1], c=values, cmap=cmap, s=9, alpha=0.85, edgecolors="none",
        zorder=2, **kw
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    return _save(fig, name)


def fig_importance(importance_df, k=15, name="fig_importance") -> Path:
    T.apply_theme()
    d = importance_df.head(k).sort_values("importance")
    d = d.assign(label=d.feature.map(pretty))
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.barh(
        d.label,
        d.importance,
        color=T.SEQ_BLUE[3],
        height=0.68,
        xerr=d.get("std"),
        error_kw=dict(ecolor=T.INK_SECONDARY, lw=0.8),
    )
    ax.set_title("Permutation importance (Random Forest, held-out)")
    ax.set_xlabel("Mean increase in prediction error")
    ax.tick_params(axis="y", labelsize=9)
    return _save(fig, name)


def fig_cluster(ds, cluster_result, name="fig_cluster") -> Path:
    T.apply_theme()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.2))
    scan = cluster_result.scan
    ax[0].plot(scan.k, scan.silhouette, "-o", color=T.CATEGORICAL[0], linewidth=2)
    ax[0].scatter(
        [cluster_result.k],
        [cluster_result.silhouette],
        s=120,
        facecolor="none",
        edgecolor=T.NEG,
        linewidth=2,
        zorder=5,
    )
    ax[0].set_title("Silhouette by number of clusters")
    ax[0].set_xlabel("k")
    ax[0].set_ylabel("Silhouette score")
    coords = ds.coords
    for c in range(cluster_result.k):
        mask = cluster_result.labels == c
        ax[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=8,
            color=T.CATEGORICAL[c % len(T.CATEGORICAL)],
            label=f"Cluster {c}",
            alpha=0.8,
        )
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].set_title(f"Geographic clusters (k={cluster_result.k})")
    ax[1].set_xlabel("Longitude")
    ax[1].set_ylabel("Latitude")
    ax[1].legend(loc="lower left", fontsize=8, ncol=2)
    return _save(fig, name)


def fig_confusion(class_result, name="fig_confusion") -> Path:
    T.apply_theme()
    cm = class_result.confusion
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(cmn, cmap=T.SEQ_CMAP, vmin=0, vmax=1)
    labels = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted quartile")
    ax.set_ylabel("True quartile")
    ax.set_title(f"{class_result.model}: price-quartile confusion (row-normalized)")
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{cmn[i, j]:.2f}",
                ha="center",
                va="center",
                color=T.INK if cmn[i, j] < 0.55 else "white",
                fontsize=9,
            )
    ax.grid(False)
    return _save(fig, name)


def fig_spatial_spectrum(spectrum_df, name="fig_spatial_spectrum") -> Path:
    """Spatial R^2 vs the fraction of the map held out (larger = stricter extrapolation)."""
    T.apply_theme()
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    for i, (model, g) in enumerate(spectrum_df.groupby("model")):
        g = g.sort_values("held_out_frac")
        ax.plot(g.held_out_frac, g.r2_mean, "-o", color=T.CATEGORICAL[i % len(T.CATEGORICAL)],
                linewidth=2, label=model)
    ax.axhline(0, color=T.INK, lw=0.8, ls="--")
    ax.set_xlabel("Fraction of the county held out per fold (leave-one-block-out)")
    ax.set_ylabel("Out-of-sample $R^2$")
    ax.set_title("Spatial optimism: skill falls as the held-out region grows")
    ax.legend(loc="upper right")
    return _save(fig, name)


def fig_tuned_comparison(tuned_df, name="fig_tuned_comparison") -> Path:
    """Tuned nested-CV R^2 by learner, random vs spatial (from the technique sweep)."""
    rnd = tuned_df[tuned_df.cv == "random"][["model", "r2_mean", "r2_sd"]]
    spt = tuned_df[tuned_df.cv == "spatial"][["model", "r2_mean", "r2_sd"]]
    return fig_model_comparison(rnd, spt, name=name)


def fig_causal(results, name="fig_causal") -> Path:
    """Coefficient (forest) plot: naive vs OLS-adjusted vs Double ML, with 95% CIs."""
    T.apply_theme()
    binary = [r for r in results if r.pct_effect is not None]
    y = np.arange(len(binary))
    fig, ax = plt.subplots(figsize=(8.6, 0.9 * len(binary) + 1.6))
    for r, yi in zip(binary, y, strict=False):
        ax.plot([r.naive], [yi + 0.22], "o", color=T.INK_SECONDARY, ms=7)
        ax.plot([r.ols_adjusted], [yi], "s", color=T.CATEGORICAL[4], ms=7)
        ax.plot([r.theta], [yi - 0.22], "D", color=T.CATEGORICAL[0], ms=8)
        ax.plot([r.ci_low, r.ci_high], [yi - 0.22, yi - 0.22], "-", color=T.CATEGORICAL[0], lw=2.2)
    ax.axvline(0, color=T.INK, lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r.treatment for r in binary])
    ax.set_xlabel("Effect on log price/sqft")
    ax.set_title("From association to causal estimate: naive vs. adjusted vs. Double ML")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=T.INK_SECONDARY, label="Naive difference", ms=8),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=T.CATEGORICAL[4], label="OLS-adjusted", ms=8),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=T.CATEGORICAL[0], label="Double ML (95% CI)", ms=8),
    ]
    ax.legend(handles=handles, loc="best")
    return _save(fig, name)


def fig_partial_dependence(model, X, features, name="fig_partial_dependence") -> Path:
    """Partial-dependence panels for the most important continuous features."""
    from sklearn.inspection import PartialDependenceDisplay
    T.apply_theme()
    # PDP grids over float values; cast integer-typed feature columns to float so the grid
    # assignment does not clash with pandas' strict int dtype.
    X = X.copy()
    for f in features:
        X[f] = X[f].astype(float)
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4))
    PartialDependenceDisplay.from_estimator(
        model, X, features, ax=axes, line_kw={"color": T.CATEGORICAL[0], "linewidth": 2})
    for ax, f in zip(np.atleast_1d(axes), features, strict=False):
        ax.set_title(pretty(f), fontsize=10)
    fig.suptitle("Partial dependence of log price/sqft (stacked ensemble)", x=0.02, ha="left")
    return _save(fig, name)


def fig_location_value(with_city, without_city, name="fig_location_value") -> Path:
    """R^2 with vs without the coarse city identifier — 'how much power we lose'."""
    T.apply_theme()
    order = with_city[with_city.model != "Baseline (mean)"].sort_values("r2_mean").model.tolist()
    a = with_city.set_index("model").reindex(order)
    b = without_city.set_index("model").reindex(order)
    y = np.arange(len(order))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh(y + h / 2, a.r2_mean, height=h, color=T.CATEGORICAL[0], label="With city")
    ax.barh(y - h / 2, b.r2_mean, height=h, color=T.CATEGORICAL[4], label="Without city")
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Out-of-sample $R^2$ (random CV)")
    ax.set_title("Value of the neighborhood identifier")
    ax.legend(loc="lower right")
    return _save(fig, name)
