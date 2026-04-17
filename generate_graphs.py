"""
generate_graphs.py  — Smart Media Organizer
============================================
Reads evaluation_results/evaluation_data.json produced by evaluate_thresholds.py
and generates 7 publication-ready PNG graphs for an ML report.

Usage:
    python generate_graphs.py
"""

import json, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
CKPT_FILE = "evaluation_results/evaluation_data.json"
OUT_DIR   = "evaluation_results"

THRESHOLDS       = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
AESTHETIC_CUTOFF = 7.0

# ── STYLE ─────────────────────────────────────────────────────────────────────
DARK_BG   = "#0D1117"
PANEL_BG  = "#161B22"
ACCENT    = "#7C6AF7"       # purple
ACCENT2   = "#F0B429"       # amber
ACCENT3   = "#3BCF8E"       # emerald
ACCENT4   = "#F06292"       # pink
ACCENT5   = "#4FC3F7"       # sky
TEXT_CLR  = "#CDD9E5"
GRID_CLR  = "#21262D"
SPINE_CLR = "#30363D"
CAT_PALETTE = [ACCENT, ACCENT3, ACCENT2, ACCENT4, ACCENT5, "#9E9E9E"]

def style(fig, axes):
    fig.patch.set_facecolor(DARK_BG)
    if not hasattr(axes, '__iter__'):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_CLR, labelsize=10)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        ax.title.set_color(TEXT_CLR)
        for sp in ax.spines.values():
            sp.set_edgecolor(SPINE_CLR)
        ax.grid(True, color=GRID_CLR, lw=0.6, ls='--', alpha=0.7)

def save(fig, name):
    out = Path(OUT_DIR) / name
    fig.savefig(out, dpi=160, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"  ✓  {out}")

# ── DATA LOADING ──────────────────────────────────────────────────────────────
def load_data():
    p = Path(CKPT_FILE)
    if not p.exists():
        print(f"[FATAL] Checkpoint not found: {CKPT_FILE}")
        print("        Run  python evaluate_thresholds.py  first.")
        sys.exit(1)
    with open(p) as f:
        data = json.load(f)
    records = data.get("records", [])
    if not records:
        print("[FATAL] evaluation_data.json contains 0 records.")
        print("        The inference step produced no output.")
        sys.exit(1)
    return records, data

# ── THRESHOLD STATS ───────────────────────────────────────────────────────────
def compute_stats(records, thresholds, categories):
    stats = []
    for thr in thresholds:
        cat_counts   = defaultdict(int)
        n_classified = 0
        n_uncertain  = 0
        n_best       = sum(1 for r in records if r["is_best"])
        for r in records:
            if r["raw_confidence"] >= thr:
                cat_counts[r["best_category"]] += 1
                n_classified += 1
            else:
                cat_counts["_UNCERTAIN"] += 1
                n_uncertain += 1
        n = len(records)
        stats.append(dict(
            threshold    = thr,
            n_total      = n,
            n_classified = n_classified,
            n_uncertain  = n_uncertain,
            n_best       = n_best,
            pct_cl       = 100.0 * n_classified / max(n, 1),
            pct_un       = 100.0 * n_uncertain  / max(n, 1),
            pct_best     = 100.0 * n_best       / max(n, 1),
            cat_counts   = dict(cat_counts),
        ))
    return stats

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 1 — Threshold Sensitivity
# ══════════════════════════════════════════════════════════════════════════════
def g1_threshold_sensitivity(stats):
    thrs = [s["threshold"] for s in stats]
    pct_cl   = [s["pct_cl"]   for s in stats]
    pct_un   = [s["pct_un"]   for s in stats]
    pct_best = [s["pct_best"] for s in stats]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    style(fig, ax)

    kw = dict(linewidth=2.5, markersize=8)
    ax.plot(thrs, pct_cl,   color=ACCENT3, marker='o', label="Classified (%)",  **kw)
    ax.plot(thrs, pct_un,   color=ACCENT2, marker='s', label="Uncertain (%)",   **kw)
    ax.plot(thrs, pct_best, color=ACCENT,  marker='^', label="Best-take (AES ≥ 7)",**kw)

    for s in stats:
        ax.annotate(f"{s['pct_cl']:.0f}%",
                    (s["threshold"], s["pct_cl"]),
                    xytext=(0, 10), textcoords="offset points",
                    color=ACCENT3, fontsize=8, ha='center', fontweight='bold')

    ax.set_xlabel("Confidence Threshold (τ)", fontsize=12, labelpad=8)
    ax.set_ylabel("Images (%)", fontsize=12, labelpad=8)
    ax.set_title("Classification Rate vs Confidence Threshold", fontsize=14, pad=14, fontweight='bold')
    ax.set_xticks(thrs)
    ax.set_xticklabels([f"{t:.2f}" for t in thrs], rotation=30, ha='right')
    ax.set_ylim(-5, 115)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%d%%'))
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=SPINE_CLR,
              labelcolor=TEXT_CLR, fontsize=10, loc='center right')
    fig.tight_layout()
    save(fig, "01_threshold_sensitivity.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 2 — Confidence Score Distribution (Histogram)
# ══════════════════════════════════════════════════════════════════════════════
def g2_confidence_histogram(records):
    confs  = [r["raw_confidence"] for r in records]
    n_bins = max(15, min(40, len(confs) // 3))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    style(fig, ax)

    grad_cmap = LinearSegmentedColormap.from_list("gc", [ACCENT, ACCENT3])
    norm      = plt.Normalize(min(confs), max(confs))
    counts, bins, patches = ax.hist(confs, bins=n_bins, edgecolor=DARK_BG, lw=0.6)
    for patch, left in zip(patches, bins[:-1]):
        patch.set_facecolor(grad_cmap(norm(left)))
        patch.set_alpha(0.90)

    mean_c, med_c, std_c = np.mean(confs), np.median(confs), np.std(confs)
    ylim = ax.get_ylim()[1]

    for thr, col, label in [(0.50, ACCENT2, "τ=0.50"),
                             (0.60, ACCENT4, "τ=0.60"),
                             (0.70, ACCENT5, "τ=0.70")]:
        ax.axvline(thr, color=col, lw=1.8, ls='--', alpha=0.9)
        ax.text(thr + 0.005, ylim * 0.93, label, color=col, fontsize=9, va='top')

    ax.axvline(mean_c, color='white', lw=1.5, ls=':', alpha=0.8, label=f"Mean={mean_c:.3f}")
    ax.axvline(med_c,  color=ACCENT2, lw=1.2, ls=(0,(3,1,1,1)), alpha=0.7, label=f"Median={med_c:.3f}")

    stats_txt = (f"n = {len(confs)}\nμ = {mean_c:.3f}"
                 f"\nσ = {std_c:.3f}\nMin = {min(confs):.3f}"
                 f"\nMax = {max(confs):.3f}")
    ax.text(0.02, 0.97, stats_txt, transform=ax.transAxes,
            color=TEXT_CLR, fontsize=9.5, va='top', family='monospace',
            bbox=dict(facecolor=PANEL_BG, edgecolor=SPINE_CLR, boxstyle='round,pad=0.5'))

    ax.set_xlabel("CLIP Softmax Confidence (Best Category)", fontsize=12, labelpad=8)
    ax.set_ylabel("# Images", fontsize=12, labelpad=8)
    ax.set_title("Distribution of CLIP Confidence Scores", fontsize=14, pad=14, fontweight='bold')
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=SPINE_CLR,
              labelcolor=TEXT_CLR, fontsize=10)
    fig.tight_layout()
    save(fig, "02_confidence_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 3 — Category Distribution Bar Chart (stacked) at key thresholds
# ══════════════════════════════════════════════════════════════════════════════
def g3_category_bars(stats, categories):
    key_thrs = [s for s in stats if s["threshold"] in {0.40, 0.50, 0.60, 0.70, 0.80}]
    all_cats = categories + ["_UNCERTAIN"]
    x        = np.arange(len(key_thrs))
    width    = 0.14
    colors   = CAT_PALETTE[:len(all_cats)]

    fig, ax = plt.subplots(figsize=(13, 6))
    style(fig, ax)

    for k, (cat, col) in enumerate(zip(all_cats, colors)):
        vals = [s["cat_counts"].get(cat, 0) for s in key_thrs]
        offset = (k - len(all_cats)/2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, color=col, alpha=0.88,
                      edgecolor=DARK_BG, lw=0.5, label=cat)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                        str(v), ha='center', va='bottom',
                        color=TEXT_CLR, fontsize=7.5, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([f"τ={s['threshold']:.2f}" for s in key_thrs], fontsize=11)
    ax.set_xlabel("Confidence Threshold", fontsize=12, labelpad=8)
    ax.set_ylabel("# Images", fontsize=12, labelpad=8)
    ax.set_title("Category Distribution at Key Thresholds", fontsize=14, pad=14, fontweight='bold')
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=SPINE_CLR,
              labelcolor=TEXT_CLR, fontsize=9.5, ncol=2, loc='upper right')
    fig.tight_layout()
    save(fig, "03_category_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 4 — Category Heatmap across all thresholds
# ══════════════════════════════════════════════════════════════════════════════
def g4_category_heatmap(stats, categories):
    thrs     = [s["threshold"] for s in stats]
    all_cats = categories + ["_UNCERTAIN"]
    matrix   = np.zeros((len(all_cats), len(thrs)), dtype=float)

    for j, s in enumerate(stats):
        for i, cat in enumerate(all_cats):
            matrix[i, j] = s["cat_counts"].get(cat, 0)

    fig, ax = plt.subplots(figsize=(13, 6))
    style(fig, ax)

    cmap = LinearSegmentedColormap.from_list("hm", [PANEL_BG, ACCENT, ACCENT3])
    im = ax.imshow(matrix, aspect='auto', cmap=cmap, interpolation='nearest')

    ax.set_xticks(range(len(thrs)))
    ax.set_xticklabels([f"{t:.2f}" for t in thrs], color=TEXT_CLR, fontsize=10)
    ax.set_yticks(range(len(all_cats)))
    ax.set_yticklabels(all_cats, color=TEXT_CLR, fontsize=10)
    ax.set_xlabel("Confidence Threshold (τ)", fontsize=12, labelpad=8)
    ax.set_ylabel("Category", fontsize=12, labelpad=8)
    ax.set_title("Category Count Heatmap Across All Thresholds", fontsize=14, pad=14, fontweight='bold')

    for i in range(len(all_cats)):
        for j in range(len(thrs)):
            v = int(matrix[i, j])
            if v > 0:
                ax.text(j, i, str(v), ha='center', va='center',
                        color='white', fontsize=9, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, pad=0.015, shrink=0.85)
    cbar.set_label("# Images", color=TEXT_CLR, fontsize=10)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_CLR)
    cbar.outline.set_edgecolor(SPINE_CLR)

    fig.tight_layout()
    save(fig, "04_category_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 5 — Aesthetic Score Distribution
# ══════════════════════════════════════════════════════════════════════════════
def g5_aesthetic_distribution(records):
    scores = [r["aesthetic_score"] for r in records]
    best   = [s for s in scores if s >= AESTHETIC_CUTOFF]
    n_bins = max(12, min(30, len(scores) // 3))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    style(fig, ax)

    ax.hist(scores, bins=n_bins, color=ACCENT, alpha=0.80,
            edgecolor=DARK_BG, lw=0.5, label="All images")
    if best:
        ax.hist(best, bins=n_bins, color=ACCENT3, alpha=0.75,
                edgecolor=DARK_BG, lw=0.5, label=f"Best-take (≥ {AESTHETIC_CUTOFF})")

    ax.axvline(AESTHETIC_CUTOFF, color=ACCENT2, lw=2.2, ls='--',
               label=f"Best-take cutoff ({AESTHETIC_CUTOFF})")
    mean_s = np.mean(scores)
    ax.axvline(mean_s, color='white', lw=1.5, ls=':', label=f"Mean = {mean_s:.2f}")

    pct_best = 100.0 * len(best) / max(len(scores), 1)
    ax.text(0.97, 0.96, f"Best-take: {len(best)} / {len(scores)}\n({pct_best:.1f}%)",
            transform=ax.transAxes, color=ACCENT3, fontsize=10.5,
            ha='right', va='top', fontweight='bold',
            bbox=dict(facecolor=PANEL_BG, edgecolor=ACCENT3, boxstyle='round,pad=0.5'))

    ax.set_xlabel("Aesthetic Score (0 – 10)", fontsize=12, labelpad=8)
    ax.set_ylabel("# Images", fontsize=12, labelpad=8)
    ax.set_title("Aesthetic Score Distribution & Best-Take Selection", fontsize=14, pad=14, fontweight='bold')
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=SPINE_CLR,
              labelcolor=TEXT_CLR, fontsize=10)
    fig.tight_layout()
    save(fig, "05_aesthetic_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 6 — Per-Image Confidence Strip (sorted)
# ══════════════════════════════════════════════════════════════════════════════
def g6_confidence_strip(records, categories):
    sorted_recs = sorted(records, key=lambda r: r["raw_confidence"])
    confs = [r["raw_confidence"] for r in sorted_recs]

    cat_color_map = {cat: col for cat, col in zip(categories, CAT_PALETTE)}
    cat_color_map["_UNCERTAIN"] = "#777777"

    fig, ax = plt.subplots(figsize=(13, 5))
    style(fig, ax)

    # Shade regions by threshold bands
    for thr, alpha in [(0.80, 0.04), (0.70, 0.04), (0.60, 0.04), (0.50, 0.04)]:
        pct = sum(1 for c in confs if c < thr) / max(len(confs), 1)
        ax.axhspan(0, thr, color=ACCENT2, alpha=alpha)

    # Plot dots coloured by predicted category at τ=0.60
    for i, (rec, conf) in enumerate(zip(sorted_recs, confs)):
        cat_key = rec["best_category"] if conf >= 0.60 else "_UNCERTAIN"
        col = cat_color_map.get(cat_key, ACCENT)
        ax.scatter(i, conf, color=col, s=14, alpha=0.85, linewidths=0)

    # Threshold horizontal lines
    for thr, col, label in [(0.50, ACCENT2, "τ=0.50"),
                             (0.60, ACCENT4, "τ=0.60"),
                             (0.70, ACCENT5, "τ=0.70")]:
        ax.axhline(thr, color=col, lw=1.5, ls='--', alpha=0.85)
        pct = 100.0 * sum(1 for c in confs if c < thr) / max(len(confs), 1)
        ax.text(len(confs) * 0.01, thr + 0.012,
                f"{label}  ({pct:.0f}% below)", color=col, fontsize=8.5)

    # Legend
    legend_els = [mpatches.Patch(facecolor=cat_color_map.get(c, ACCENT), label=c)
                  for c in list(categories) + ["_UNCERTAIN"]]
    ax.legend(handles=legend_els, loc='lower right', frameon=True,
              facecolor=PANEL_BG, edgecolor=SPINE_CLR, labelcolor=TEXT_CLR,
              fontsize=8.5, ncol=2)

    ax.set_xlabel("Image Index (sorted by confidence ↑)", fontsize=12, labelpad=8)
    ax.set_ylabel("CLIP Confidence Score", fontsize=12, labelpad=8)
    ax.set_title("Per-Image CLIP Confidence — Sorted & Coloured by Category (τ=0.60)",
                 fontsize=13, pad=14, fontweight='bold')
    ax.set_xlim(-2, len(confs) + 1)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    save(fig, "06_per_image_confidence_strip.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 7 — Inference Time per Category (Box plot)
# ══════════════════════════════════════════════════════════════════════════════
def g7_inference_time(records, categories):
    cat_times = defaultdict(list)
    for r in records:
        cat_times[r["best_category"]].append(r["inference_ms"])

    cats  = [c for c in (list(categories) + ["_UNCERTAIN"]) if c in cat_times]
    times = [cat_times[c] for c in cats]

    if not cats:
        print("  [SKIP] No data for inference-time plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    style(fig, axes)

    # Left: box plot
    ax = axes[0]
    bp = ax.boxplot(times, patch_artist=True, notch=False,
                    medianprops=dict(color=ACCENT2, lw=2.2),
                    whiskerprops=dict(color=SPINE_CLR, lw=1.2),
                    capprops=dict(color=SPINE_CLR, lw=1.2),
                    flierprops=dict(marker='o', color=ACCENT2, alpha=0.4, ms=4))

    colors = CAT_PALETTE[:len(cats)]
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    overall_mean = np.mean([r["inference_ms"] for r in records])
    ax.axhline(overall_mean, color='white', lw=1.4, ls=':', alpha=0.8)
    ax.text(len(cats) + 0.2, overall_mean + 0.5, f"Overall mean\n{overall_mean:.0f}ms",
            color='white', fontsize=8.5)

    ax.set_xticklabels(cats, rotation=25, ha='right', color=TEXT_CLR, fontsize=9.5)
    ax.set_ylabel("Inference Time (ms)", fontsize=11, labelpad=8)
    ax.set_title("Inference Time per Category", fontsize=12, pad=12, fontweight='bold')

    # Right: bar chart of mean inference time with error bars
    ax2 = axes[1]
    means = [np.mean(t) for t in times]
    stds  = [np.std(t) for t in times]
    xpos  = np.arange(len(cats))
    bars  = ax2.bar(xpos, means, color=colors, alpha=0.85, edgecolor=DARK_BG, lw=0.5)
    ax2.errorbar(xpos, means, yerr=stds, fmt='none', color='white', capsize=4, lw=1.5)

    for bar, m, s in zip(bars, means, stds):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stds)*0.05,
                 f"{m:.0f}ms", ha='center', va='bottom',
                 color=TEXT_CLR, fontsize=8.5, fontweight='bold')

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(cats, rotation=25, ha='right', color=TEXT_CLR, fontsize=9.5)
    ax2.set_ylabel("Mean Inference Time (ms)", fontsize=11, labelpad=8)
    ax2.set_title("Mean ± Std Inference Time", fontsize=12, pad=12, fontweight='bold')

    fig.suptitle("Model Inference Speed Analysis", fontsize=14,
                 color=TEXT_CLR, fontweight='bold', y=1.01)
    fig.tight_layout()
    save(fig, "07_inference_time.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 8 — Summary Stats Table
# ══════════════════════════════════════════════════════════════════════════════
def g8_summary_table(records, stats):
    n      = len(records)
    confs  = [r["raw_confidence"]  for r in records]
    scores = [r["aesthetic_score"] for r in records]
    inf_ms = [r["inference_ms"]    for r in records]
    n_best = sum(r["is_best"] for r in records)

    # Find threshold closest to 70% classified
    t70 = min(stats, key=lambda s: abs(s["pct_cl"] - 70))
    s60 = next((s for s in stats if s["threshold"] == 0.60), stats[6])

    # Category breakdown at τ=0.60
    cat_breakdown = s60["cat_counts"]
    cats_sorted   = sorted(cat_breakdown.items(), key=lambda x: -x[1])

    rows = [
        ["Metric",                          "Value"],
        ["Total images processed",          str(n)],
        ["CLIP model",                      "ViT-B/32 (zero-shot CLIP)"],
        ["Classification categories",       f"{len(set(r['best_category'] for r in records))} active"],
        ["─── Confidence Scores ───",       "─────────────────"],
        ["Mean confidence",                 f"{np.mean(confs):.4f}"],
        ["Median confidence",               f"{np.median(confs):.4f}"],
        ["Std deviation",                   f"{np.std(confs):.4f}"],
        ["Min / Max",                       f"{min(confs):.4f}  /  {max(confs):.4f}"],
        ["─── Threshold @ τ=0.60 ───",      "─────────────────"],
        ["Classified",                      f"{s60['n_classified']} / {n}  ({s60['pct_cl']:.1f}%)"],
        ["Uncertain",                       f"{s60['n_uncertain']}  ({s60['pct_un']:.1f}%)"],
        ["─── Aesthetic Scoring ───",       "─────────────────"],
        ["Mean aesthetic score",            f"{np.mean(scores):.3f}  / 10"],
        ["Best-take images (score ≥ 7)",    f"{n_best}  ({100*n_best/max(n,1):.1f}%)"],
        ["─── Performance ───",             "─────────────────"],
        ["Mean inference time",             f"{np.mean(inf_ms):.1f} ms / image"],
        ["Std inference time",              f"{np.std(inf_ms):.1f} ms"],
        ["Fastest / Slowest",               f"{min(inf_ms):.0f}ms  /  {max(inf_ms):.0f}ms"],
        ["Recommended threshold",           f"τ = {t70['threshold']:.2f}  (≈ 70% classified)"],
    ]

    fig, ax = plt.subplots(figsize=(9, len(rows) * 0.50 + 1.5))
    style(fig, ax)
    ax.axis('off')

    tbl = ax.table(cellText=rows[1:], colLabels=rows[0],
                   loc='center', cellLoc='left')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1, 1.55)

    header_clr   = ACCENT
    section_clr  = "#1E2535"
    even_clr     = "#1A1D27"
    odd_clr      = PANEL_BG

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor(SPINE_CLR)
        cell.set_linewidth(0.7)
        txt = cell.get_text().get_text()
        if row == 0:
            cell.set_facecolor(header_clr)
            cell.get_text().set_color('white')
            cell.get_text().set_fontweight('bold')
            cell.get_text().set_fontsize(11)
        elif "───" in txt:
            cell.set_facecolor(section_clr)
            cell.get_text().set_color(ACCENT3)
            cell.get_text().set_fontweight('bold')
        elif row % 2 == 0:
            cell.set_facecolor(even_clr)
            cell.get_text().set_color(TEXT_CLR)
        else:
            cell.set_facecolor(odd_clr)
            cell.get_text().set_color(TEXT_CLR)

    ax.set_title("Smart Media Organizer — Evaluation Summary",
                 color=TEXT_CLR, fontsize=13, pad=18, fontweight='bold')
    fig.tight_layout()
    save(fig, "08_evaluation_summary.png")

# ══════════════════════════════════════════════════════════════════════════════
# GRAPH 9 — Confidence vs Aesthetic Score scatter
# ══════════════════════════════════════════════════════════════════════════════
def g9_conf_vs_aesthetic(records, categories):
    confs  = [r["raw_confidence"]  for r in records]
    scores = [r["aesthetic_score"] for r in records]
    cats   = [r["best_category"]   for r in records]
    bests  = [r["is_best"]         for r in records]

    cat_color_map = {cat: col for cat, col in zip(categories, CAT_PALETTE)}
    cat_color_map["_UNCERTAIN"] = "#777777"
    colors = [cat_color_map.get(c, "#aaa") for c in cats]

    fig, ax = plt.subplots(figsize=(11, 6))
    style(fig, ax)

    # Normal dots
    not_best_idx = [i for i, b in enumerate(bests) if not b]
    best_idx     = [i for i, b in enumerate(bests) if b]

    ax.scatter([confs[i] for i in not_best_idx],
               [scores[i] for i in not_best_idx],
               c=[colors[i] for i in not_best_idx],
               s=30, alpha=0.65, linewidths=0, label="Normal")
    if best_idx:
        ax.scatter([confs[i] for i in best_idx],
                   [scores[i] for i in best_idx],
                   c=[colors[i] for i in best_idx],
                   s=65, alpha=0.95, marker='*', linewidths=0.4,
                   edgecolors='white', label="Best-take ★")

    ax.axhline(AESTHETIC_CUTOFF, color=ACCENT2, lw=1.8, ls='--', alpha=0.8,
               label=f"Best-take cutoff ({AESTHETIC_CUTOFF})")
    ax.axvline(0.60, color=ACCENT4, lw=1.8, ls='--', alpha=0.8, label="τ=0.60")

    # Category legend
    cat_patches = [mpatches.Patch(facecolor=cat_color_map.get(c, ACCENT), label=c)
                   for c in list(categories) + ["_UNCERTAIN"]
                   if c in cat_color_map]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + cat_patches,
              loc='lower right', frameon=True,
              facecolor=PANEL_BG, edgecolor=SPINE_CLR,
              labelcolor=TEXT_CLR, fontsize=8.5, ncol=2)

    # Correlation
    if len(confs) > 2:
        corr = np.corrcoef(confs, scores)[0, 1]
        ax.text(0.02, 0.97, f"Pearson r = {corr:.3f}",
                transform=ax.transAxes, color=TEXT_CLR, fontsize=10,
                va='top', family='monospace',
                bbox=dict(facecolor=PANEL_BG, edgecolor=SPINE_CLR, boxstyle='round,pad=0.4'))

    ax.set_xlabel("CLIP Confidence Score", fontsize=12, labelpad=8)
    ax.set_ylabel("Aesthetic Score (0 – 10)", fontsize=12, labelpad=8)
    ax.set_title("CLIP Confidence vs Aesthetic Score\n(★ = Best-take, coloured by category)",
                 fontsize=13, pad=14, fontweight='bold')
    fig.tight_layout()
    save(fig, "09_confidence_vs_aesthetic.png")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Smart Media Organizer — Graph Generator (Step 2/2)")
    print("=" * 60)

    records, data = load_data()
    categories = data.get("categories", [
        "Stage performance", "Crowd shot", "Portrait", "Landscape", "Architecture"
    ])
    thresholds = data.get("thresholds", THRESHOLDS)

    print(f"  Loaded {len(records)} image records from checkpoint")
    print(f"  Categories: {categories}")
    confs = [r["raw_confidence"] for r in records]
    print(f"  Confidence: min={min(confs):.3f}  max={max(confs):.3f}  mean={np.mean(confs):.3f}")
    print(f"  Generating 9 graphs into {OUT_DIR}/\n")

    stats = compute_stats(records, thresholds, categories)

    g1_threshold_sensitivity(stats)
    g2_confidence_histogram(records)
    g3_category_bars(stats, categories)
    g4_category_heatmap(stats, categories)
    g5_aesthetic_distribution(records)
    g6_confidence_strip(records, categories)
    g7_inference_time(records, categories)
    g8_summary_table(records, stats)
    g9_conf_vs_aesthetic(records, categories)

    print(f"\n✅  All 9 graphs saved to  {OUT_DIR}/")
    print("    Files ready for your ML report.\n")

    # Print a quick stats summary to terminal too
    print("── Quick Summary ──────────────────────────────────────")
    print(f"  Images      : {len(records)}")
    print(f"  Mean conf   : {np.mean(confs):.3f}  ± {np.std(confs):.3f}")
    print(f"  Best-takes  : {sum(r['is_best'] for r in records)} / {len(records)}")
    s60 = next((s for s in stats if s['threshold'] == 0.60), stats[6])
    print(f"  @ τ=0.60    : {s60['n_classified']} classified, {s60['n_uncertain']} uncertain")
    print("────────────────────────────────────────────────────────\n")
