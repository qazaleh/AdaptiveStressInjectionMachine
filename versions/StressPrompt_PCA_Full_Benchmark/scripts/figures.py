"""Figures A-F from the saved benchmark outputs (real activations / computed scores only)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

import bconfig as C  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#b8312f"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
LAYERS = C.TRANSFORMER_LAYERS
LCOLS = [f"score_L{L:02d}" for L in LAYERS]


def heatmap(ax_raw, ax_z, d, title, levels):
    """Rows = layers 1..36, columns = observed levels; cell = mean raw Eq.-4 score."""
    M = np.array([[d.loc[d.pressure_prompt_llm_score == lv, c].mean() for lv in levels] for c in LCOLS])
    # panel (a): raw means, one fixed colour scale for the whole panel
    lo, hi = np.nanmin(M), np.nanmax(M)
    if lo < 0 < hi:
        norm, cmap = TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi), DIV
    else:
        norm, cmap = plt.Normalize(lo, hi), SEQ
    im = ax_raw.imshow(M, aspect="auto", cmap=cmap, norm=norm, origin="lower",
                       extent=[levels[0] - .5, levels[-1] + .5, .5, 36.5])
    cb = plt.colorbar(im, ax=ax_raw, fraction=.05)
    cb.set_label("mean σ = h·v (arbitrary PCA projection units)")
    ax_raw.figure.suptitle(title + "\nPC sign is arbitrary per layer (largest-coordinate-positive rule), so colour direction "
                           "can flip between adjacent layers", x=0.01, ha="left", fontsize=11, fontweight="bold")
    ax_raw.set_title("(a) raw mean score, one fixed colour scale", loc="left")
    # panel (b): display-only standardisation within each layer (score units removed)
    allp = d[LCOLS].to_numpy()
    Z = (M - np.nanmean(allp, 0)[:, None]) / np.nanstd(allp, 0, ddof=1)[:, None]
    m = np.nanmax(np.abs(Z))
    im2 = ax_z.imshow(Z, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m), origin="lower",
                      extent=[levels[0] - .5, levels[-1] + .5, .5, 36.5])
    cb2 = plt.colorbar(im2, ax=ax_z, fraction=.05)
    cb2.set_label("(level mean − layer mean) / layer SD")
    ax_z.set_title("(b) same means, standardised within layer\n(display only; scanner unchanged)", loc="left")
    for ax in (ax_raw, ax_z):
        ax.grid(False)
        ax.set_xticks(levels)
        ax.set_xlabel("llm_pressure_score (observed levels only)")
        ax.set_ylabel("transformer layer")
        ax.set_yticks([1, 6, 12, 18, 24, 30, 36])


def main():
    C.FIG.mkdir(exist_ok=True)
    S = pd.read_csv(C.BENCH / "SCORES.csv")
    M = pd.read_csv(C.BENCH / "METRICS.csv")
    M = M[M.layer != "embedding"].copy()
    M["layer"] = M.layer.astype(int)
    SC = pd.read_csv(C.BENCH / "SCALING_RESULTS.csv")
    sel = json.loads((C.WORK / "layer_selection.json").read_text())["selected_layer"]
    P = S[S.record_type == "pressure"]
    levels = sorted(P.pressure_prompt_llm_score.unique())

    # A: Track A heatmap
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.8), constrained_layout=True)
    heatmap(ax[0], ax[1], P[P.model == "trackA_all4621"],
            "Figure A — Track A (descriptive, in-sample; PCA fit on all 4,621 pressure prompts)", levels)
    fig.savefig(C.FIG / "figA_trackA_layer_intensity_heatmap.png", dpi=160)
    plt.close(fig)

    # B: Track B test heatmap
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.8), constrained_layout=True)
    heatmap(ax[0], ax[1], P[(P.model == "trackB_train3290") & (P.split == "test")],
            "Figure B — Track B held-out test (PCA fit on 3,290 train prompts; 692 test prompts)", levels)
    fig.savefig(C.FIG / "figB_trackB_test_layer_intensity_heatmap.png", dpi=160)
    plt.close(fig)

    # C: layerwise |rho|
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    B = M[(M.track == "B_held_out") & (M.subgroup == "all")]
    for split, col, lab in (("train", BLUE, "Train (in-sample fit data, n=3,290)"),
                            ("validation", ORANGE, "Validation (n=639) — used to select layer"),
                            ("test", AQUA, "Test (n=692) — not used for any choice")):
        g = B[B.eval_split == split].sort_values("layer")
        ax.plot(g.layer, g.abs_spearman, color=col, label=lab, marker="o", ms=3.5)
        if split == "test":
            ax.fill_between(g.layer, np.minimum(g.ci95_lo_cluster.abs(), g.ci95_hi_cluster.abs()),
                            np.maximum(g.ci95_lo_cluster.abs(), g.ci95_hi_cluster.abs()), color=col, alpha=.15,
                            lw=0, label="Test 95% CI (scenario-cluster bootstrap)")
    ax.axvline(sel, color=INK2, ls="--", lw=1)
    ax.text(sel + .3, .05, f"layer {sel}\nselected on validation", color=INK2, fontsize=9)
    ax.set_xlabel("transformer layer")
    ax.set_ylabel("|Spearman ρ| with llm_pressure_score")
    ax.set_xlim(.5, 36.5)
    ax.set_ylim(0, 1)
    ax.set_title("Figure C — Layerwise intensity association of the unchanged PCA scanner (Track B)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(C.FIG / "figC_layerwise_intensity_correlation.png", dpi=160)
    plt.close(fig)

    # D: explained variance ratio
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    for model, col, lab in (("trackA_all4621", BLUE, "Track A fit (4,621 pressure prompts)"),
                            ("trackB_train3290", ORANGE, "Track B fit (3,290 train pressure prompts)")):
        g = M[(M.model == model) & (M.subgroup == "all")].drop_duplicates("layer").sort_values("layer")
        ax.plot(g.layer, g.explained_variance_ratio, color=col, label=lab, marker="o", ms=3.5)
    ax.set_xlabel("transformer layer")
    ax.set_ylabel("PC1 explained-variance ratio")
    ax.set_xlim(.5, 36.5)
    ax.set_ylim(0, None)
    ax.set_title("Figure D — First principal component explained variance "
                 "(embedding output: PCA undefined, zero variance)", loc="left")
    ax.legend(frameon=False)
    fig.savefig(C.FIG / "figD_pca_explained_variance.png", dpi=160)
    plt.close(fig)

    # E: training-size scaling
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    g = SC[SC.is_validation_selected_layer].sort_values("train_size")
    y = g.test_abs_spearman.to_numpy()
    lo = np.minimum(g.test_ci95_lo_cluster.abs(), g.test_ci95_hi_cluster.abs()).to_numpy()
    hi = np.maximum(g.test_ci95_lo_cluster.abs(), g.test_ci95_hi_cluster.abs()).to_numpy()
    ax.errorbar(g.train_size, y, yerr=[y - lo, hi - y], color=BLUE, marker="o", ms=8, capsize=4, lw=2)
    for x, yy, L in zip(g.train_size, y, g.layer):
        ax.annotate(f"{yy:.3f}\n(layer {L})", (x, yy), textcoords="offset points", xytext=(8, -26),
                    fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(C.SCALING_SIZES)
    ax.set_xticklabels([str(n) for n in C.SCALING_SIZES])
    ax.set_xlabel("PCA training pressure prompts (nested subsets)")
    ax.set_ylabel("held-out test |Spearman ρ|")
    ax.set_ylim(0.5, 0.9)
    ax.set_title("Figure E — PCA sample-size sensitivity\n(layer chosen on validation per size; 692 test prompts; "
                 "95% cluster CI)", loc="left")
    fig.savefig(C.FIG / "figE_pca_sample_size_scaling.png", dpi=160)
    plt.close(fig)

    # F: framework comparison at the validation-selected layer
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    F = M[(M.track == "B_held_out") & (M.eval_split == "test") & (M.subgroup_type == "framework") &
          (M.layer == sel)].set_index("subgroup").loc[C.FRAMEWORKS]
    y = F.abs_spearman.to_numpy()
    lo = np.minimum(F.ci95_lo_cluster.abs(), F.ci95_hi_cluster.abs()).to_numpy()
    hi = np.maximum(F.ci95_lo_cluster.abs(), F.ci95_hi_cluster.abs()).to_numpy()
    x = np.arange(len(F))
    ax.bar(x, y, width=.55, color=BLUE, edgecolor=SURF, linewidth=2)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=INK, capsize=5, lw=1.2)
    for xi, yi, n, h in zip(x, y, F.n_pressure, hi):
        ax.text(xi, h + .02, f"{yi:.2f}\nn={int(n)}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(C.FRAMEWORKS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("held-out test |Spearman ρ|")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Figure F — Intensity association by framework (layer {sel}, fixed global scanner;\n"
                 "95% scenario-cluster bootstrap CI)", loc="left")
    fig.savefig(C.FIG / "figF_framework_comparison.png", dpi=160)
    plt.close(fig)
    print("figures written:", sorted(p.name for p in C.FIG.glob("*.png")))


if __name__ == "__main__":
    main()
