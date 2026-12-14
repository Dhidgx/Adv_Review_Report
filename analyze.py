"""
analyze.py - Part D: tables and figures from the measurements.

Run after experiments.py, from the same folder:
    python analyze.py            reads results.csv
    python analyze.py --quick    reads results_quick.csv
Needs numpy and matplotlib:   python -m pip install matplotlib

Writes
    figures/fig1_time_random.png        running time vs n, fitted theory curves
    figures/fig2_symbols_vs_paper.png   S(n) divided by the paper's leading term
    figures/fig3_cost_per_comparison.png  S/K (symbols per key comparison)
    figures/fig4_input_orders.png       random vs sorted vs reverse input (M2)
    tables.txt                          every table printed below
"""

import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib import font_manager                   # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
import numpy as np                                    # noqa: E402

import theory as T                                    # noqa: E402

SOURCE_P = {"M2": 0.5, "B0.9": 0.9}
SOURCE_TITLE = {"M2": "Source M2: unbiased binary (h = 0.693)",
                "B0.9": "Source B0.9: biased binary, p = 0.9 (h = 0.325)"}
ALG_LABEL = {"quicksort": "QuickSort", "quicksort_rp": "QuickSort, random pivot",
             "insertion": "InsertionSort", "bubble": "BubbleSort",
             "timsort": "Timsort (counted)", "builtin": "Built-in sort (C)"}
# categorical slots in fixed order (validated palette); built-in = muted context
ALG_COLOR = {"quicksort": "#257de0", "insertion": "#f47230", "bubble": "#00b894",
             "timsort": "#f2a600", "builtin": "#9a9a9a"}
ALG_MARKER = {"quicksort": "o", "insertion": "s", "bubble": "^",
              "timsort": "D", "builtin": "v"}
SRC_COLOR = {"M2": "#257de0", "B0.9": "#f47230"}
SRC_MARKER = {"M2": "o", "B0.9": "s"}
ORDER_COLOR = {"random": "#257de0", "sorted": "#f47230", "reverse": "#00b894"}
ORDER_MARKER = {"random": "o", "sorted": "s", "reverse": "^"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

LN = math.log
SHAPES = {"n ln^2 n": lambda n: n * LN(n) ** 2, "n^2 ln n": lambda n: n * n * LN(n),
          "n^2": lambda n: float(n) * n, "n ln n": lambda n: n * LN(n),
          "n": lambda n: float(n)}
LOCAL_SLOPE = {"n ln^2 n": lambda n: 1 + 2 / LN(n), "n^2 ln n": lambda n: 2 + 1 / LN(n),
               "n^2": lambda n: 2.0, "n ln n": lambda n: 1 + 1 / LN(n),
               "n": lambda n: 1.0}
PRETTY = {"n ln^2 n": "n ln\u00b2n", "n^2 ln n": "n\u00b2 ln n", "n^2": "n\u00b2",
          "n ln n": "n ln n", "n": "n"}


def time_shape(alg, order):
    """Growth of the running time predicted in Part C (time = Theta(n + S))."""
    if alg == "builtin":                      # C code, near-constant-cost comparisons
        return "n ln n" if order == "random" else "n"
    if alg == "quicksort_rp" or order == "random" and alg in ("quicksort", "timsort"):
        return "n ln^2 n"
    if alg == "quicksort":                    # first pivot on sorted/reverse input
        return "n^2"
    if alg == "timsort":                      # one run: n - 1 neighbour comparisons
        return "n ln n"
    if alg == "insertion":
        return {"random": "n^2", "sorted": "n ln n", "reverse": "n^2"}[order]
    return {"random": "n^2 ln n", "sorted": "n^2 ln n", "reverse": "n^2"}[order]


# ---------------------------------------------------------------------------
# Loading and aggregating
# ---------------------------------------------------------------------------
def load(path):
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            groups[(row["source"], row["order"], row["algorithm"],
                    int(row["n"]))].append(row)
    stats, problems = {}, 0
    for key, rows in groups.items():
        t = np.array([float(r["seconds"]) for r in rows])
        e = {"runs": len(rows), "t_mean": t.mean(),
             "t_std": t.std(ddof=1) if len(t) > 1 else 0.0}
        if rows[0]["key_comparisons"]:
            k = np.array([float(r["key_comparisons"]) for r in rows])
            s = np.array([float(r["symbol_comparisons"]) for r in rows])
            r_ = s / k
            se = (lambda x: x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0)
            e.update(k_mean=k.mean(), s_mean=s.mean(), s_se=se(s),
                     ratio=r_.mean(), ratio_se=se(r_))
            problems += sum(int(r["exhausted"]) for r in rows)
        problems += sum(r["sorted_ok"] != "True" for r in rows)
        stats[key] = e
    return stats, problems


def series(stats, source, order, alg):
    return sorted((n, e) for (s, o, a, n), e in stats.items()
                  if (s, o, a) == (source, order, alg))


def fit(points, shape):
    """Fit T ~ c*f(n) in log space on the three largest n.
    Returns c, measured log-log slope, theory slope, max deviation (n >= 1000)."""
    top = points[-3:]
    c = math.exp(np.mean([LN(t) - LN(SHAPES[shape](n)) for n, t in top]))
    if len(top) >= 2:
        slope = np.polyfit([LN(n) for n, _ in top], [LN(t) for _, t in top], 1)[0]
    else:
        slope = float("nan")
    n_mid = math.exp(np.mean([LN(n) for n, _ in top]))
    big = [(n, t) for n, t in points if n >= 1000] or points
    dev = max(abs(t / (c * SHAPES[shape](n)) - 1) for n, t in big)
    return c, slope, LOCAL_SLOPE[shape](n_mid), dev


_EXACT = {}


def exact_S(alg, n, source):
    """Exact mean symbol comparisons (theory.py), random input order."""
    p = SOURCE_P[source]
    if (n, p) not in _EXACT:
        _EXACT[(n, p)] = T.exact_symbol_comparisons(n, p)
    return _EXACT[(n, p)]["quicksort" if alg == "quicksort_rp" else alg]


def exact_S_order(alg, order, n, source):
    """Exact mean S for an input order, where a closed form is known."""
    p = SOURCE_P[source]
    if alg == "quicksort_rp" or order == "random" and alg in T.ALGS:
        return exact_S(alg, n, source)
    if (alg, order) in (("quicksort", "sorted"), ("quicksort", "reverse"),
                        ("insertion", "reverse"), ("bubble", "reverse")):
        return T.exact_every_pair_once(n, p)
    if (alg, order) in (("insertion", "sorted"), ("timsort", "sorted"),
                        ("timsort", "reverse")):
        return T.exact_adjacent_pairs(n, p)
    return None


def exact_K_order(alg, order, n):
    if alg == "quicksort_rp" or order == "random" and alg in T.ALGS:
        return T.key_comparisons("quicksort" if alg == "quicksort_rp" else alg, n)
    if (alg, order) in (("quicksort", "sorted"), ("quicksort", "reverse"),
                        ("insertion", "reverse"), ("bubble", "sorted"),
                        ("bubble", "reverse")):
        return n * (n - 1) / 2.0
    if (alg, order) in (("insertion", "sorted"), ("timsort", "sorted"),
                        ("timsort", "reverse")):
        return n - 1.0
    return None


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)

    def save(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def fmt_s(x):
    return "%.3g" % x


def tables(stats, out):
    algs = ["quicksort", "insertion", "bubble", "timsort", "builtin"]
    out("TABLE 1. Running time in seconds, random input order "
        "(mean +- standard deviation over the runs)")
    for source in SOURCE_P:
        ns = sorted({n for (s, o, a, n) in stats if s == source and o == "random"})
        if not ns:
            continue
        out("  " + SOURCE_TITLE[source])
        out("  %7s" % "n" + "".join("%22s" % ALG_LABEL[a][:20] for a in algs))
        for n in ns:
            cells = []
            for a in algs:
                e = stats.get((source, "random", a, n))
                cells.append("%22s" % ("" if e is None else "%s +- %s"
                                       % (fmt_s(e["t_mean"]), fmt_s(e["t_std"]))))
            out("  %7d" % n + "".join(cells))
    out()

    out("TABLE 2. Running time vs its theoretical shape (fit T = c*f(n) on the 3 "
        "largest n)")
    out("  %-5s %-7s %-24s %-9s %10s %8s %8s %8s"
        % ("src", "order", "algorithm", "f(n)", "c", "slope", "theory", "dev"))
    for (source, order) in sorted({(s, o) for (s, o, a, n) in stats}):
        for alg in ["quicksort", "quicksort_rp", "insertion", "bubble", "timsort",
                    "builtin"]:
            pts = [(n, e["t_mean"]) for n, e in series(stats, source, order, alg)]
            if len(pts) < 2:
                continue
            shape = time_shape(alg, order)
            c, slope, th, dev = fit(pts, shape)
            out("  %-5s %-7s %-24s %-9s %10.3g %8.3f %8.3f %7.1f%%"
                % (source, order, ALG_LABEL[alg], shape, c, slope, th, 100 * dev))
    out("  slope = measured log-log slope on the 3 largest n; theory = slope of "
        "f(n) there; dev = largest |T/fit - 1| for n >= 1000")
    out()

    out("TABLE 3. Comparison counts vs exact theory, random input order")
    out("  exact E[K]: Part C formulas; exact E[S]: theory.py (prefix method, "
        "checked against the paper's Prop. 7 in Part E); lead = paper's Table 3 "
        "leading term")
    out("  %-5s %-13s %7s %4s %13s %8s %14s %14s %8s %6s %9s %9s"
        % ("src", "algorithm", "n", "runs", "mean K", "dK", "mean S", "exact E[S]",
           "dS", "z", "S/lead", "E[S]/lead"))
    for source in SOURCE_P:
        for alg in ["quicksort", "insertion", "bubble"]:
            for n, e in series(stats, source, "random", alg):
                ek = T.key_comparisons(alg, n)
                es = exact_S(alg, n, source)
                lead = T.leading_term(alg, n, SOURCE_P[source])
                z = (e["s_mean"] - es) / e["s_se"] if e["s_se"] > 0 else float("nan")
                out("  %-5s %-13s %7d %4d %13.0f %7.2f%% %14.0f %14.0f %7.2f%% %6.2f "
                    "%9.3f %9.3f"
                    % (source, ALG_LABEL[alg], n, e["runs"], e["k_mean"],
                       100 * (e["k_mean"] / ek - 1), e["s_mean"], es,
                       100 * (e["s_mean"] / es - 1), z, e["s_mean"] / lead,
                       es / lead))
    out("  dK, dS = measured mean vs exact mean; z = (mean S - exact)/standard "
        "error, |z| < 3 means consistent")
    out()

    out("TABLE 4. Input order (source M2): mean time, counts and exact theory "
        "where a formula is known")
    out("  %-24s %-8s %7s %11s %13s %13s %14s %8s"
        % ("algorithm", "order", "n", "time (s)", "mean K", "mean S", "exact E[S]",
           "dS"))
    for alg in ["quicksort", "quicksort_rp", "insertion", "bubble", "timsort",
                "builtin"]:
        for order in ["random", "sorted", "reverse"]:
            pts = series(stats, "M2", order, alg)
            if not pts:
                continue
            for n, e in [p for p in pts if p[0] in (3000, pts[-1][0])]:
                if "s_mean" not in e:
                    out("  %-24s %-8s %7d %11.3g" % (ALG_LABEL[alg], order, n,
                                                    e["t_mean"]))
                    continue
                es = exact_S_order(alg, order, n, "M2")
                out("  %-24s %-8s %7d %11.3g %13.0f %13.0f %14s %8s"
                    % (ALG_LABEL[alg], order, n, e["t_mean"], e["k_mean"],
                       e["s_mean"], "-" if es is None else "%.0f" % es,
                       "-" if es is None else "%.2f%%" % (100 * (e["s_mean"] / es - 1))))
    out()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial",
                             "DejaVu Sans") if f in names), "sans-serif")
    plt.rcParams.update({
        "font.family": font, "font.size": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlesize": 9.5, "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def count_ticks(x, _pos):
    if x >= 1000:
        return "%gK" % (x / 1000)
    return "%g" % x


def time_ticks(x, _pos):
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("\u00b5s", 1e-6)):
        if x >= scale * 0.999:
            return "%g %s" % (round(x / scale, 3), unit)
    return "%g s" % x


def log_x(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(count_ticks))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(False, which="minor")
    ax.set_xlabel("input size n (log scale)")


def heading(fig, title, subtitle):
    fig.text(0.0, 1.0, title, ha="left", va="bottom", fontsize=11.5,
             fontweight="bold", color=INK, transform=fig.transFigure)
    fig.text(0.0, 0.985, subtitle, ha="left", va="top", fontsize=9, color=INK2,
             transform=fig.transFigure)


def dot(ax, xs, ys, err, color, marker, z=3):
    ax.errorbar(xs, ys, yerr=err, fmt=marker, color=color, ms=6.5, mec="white",
                mew=1.1, elinewidth=1.0, capsize=0, zorder=z)


def handle(color, marker, label, line=True):
    return Line2D([0], [0], color=color, marker=marker, ms=6.5, mec="white",
                  mew=1.1, lw=1.6 if line else 0, label=label)


def fig1(stats, path):
    algs = ["quicksort", "insertion", "bubble", "timsort", "builtin"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, source in zip(axes, SOURCE_P):
        for alg in algs:
            pts = series(stats, source, "random", alg)
            if len(pts) < 2:
                continue
            ns = np.array([n for n, _ in pts], float)
            tm = np.array([e["t_mean"] for _, e in pts])
            sd = np.array([e["t_std"] for _, e in pts])
            shape = time_shape(alg, "random")
            c = fit(list(zip(ns, tm)), shape)[0]
            xs = np.geomspace(ns.min(), ns.max(), 80)
            ax.plot(xs, [c * SHAPES[shape](x) for x in xs], color=ALG_COLOR[alg],
                    lw=1.6, zorder=2, solid_capstyle="round")
            dot(ax, ns, tm, np.minimum(sd, tm * 0.95), ALG_COLOR[alg], ALG_MARKER[alg])
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(time_ticks))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(False, which="minor")
        log_x(ax)
        ax.set_title(SOURCE_TITLE[source])
    axes[0].set_ylabel("running time of one sort (log scale)")
    handles = [handle(ALG_COLOR[a], ALG_MARKER[a], "%s, fit c\u00b7%s"
                      % (ALG_LABEL[a], PRETTY[time_shape(a, "random")])) for a in algs]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.955),
               ncol=3, handlelength=2.2, columnspacing=1.6)
    heading(fig, "Running time vs input size, random input order",
            "Dots: mean of the runs (bars: standard deviation). Lines: theoretical "
            "shape from Part C with one constant c fitted on the 3 largest n.")
    fig.subplots_adjust(top=0.78, wspace=0.08)
    fig.savefig(path)
    plt.close(fig)


def fig2(stats, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, alg in zip(axes, ["quicksort", "insertion", "bubble"]):
        lo, hi = 1.0, 1.0
        for source in SOURCE_P:
            pts = series(stats, source, "random", alg)
            if not pts:
                continue
            p = SOURCE_P[source]
            ns = np.array([n for n, _ in pts], float)
            lead = np.array([T.leading_term(alg, int(n), p) for n in ns])
            ratio = np.array([e["s_mean"] for _, e in pts]) / lead
            err = np.array([e["s_se"] for _, e in pts]) / lead
            xs = np.unique(np.geomspace(ns.min(), ns.max(), 18).astype(int))
            ex = [exact_S(alg, int(x), source) / T.leading_term(alg, int(x), p)
                  for x in xs]
            ax.plot(xs, ex, color=SRC_COLOR[source], lw=1.6, zorder=2)
            dot(ax, ns, ratio, err, SRC_COLOR[source], SRC_MARKER[source])
            lo, hi = min(lo, ratio.min(), min(ex)), max(hi, ratio.max(), max(ex))
        ax.axhline(1.0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        above = hi - 1.0 < 1.0 - lo          # data mostly below 1 -> label above
        ax.text(0.02, 1.0, "paper's leading term", transform=ax.get_yaxis_transform(),
                ha="left", va="bottom" if above else "top", fontsize=8, color=INK2)
        pad = 0.1 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        log_x(ax)
        ax.set_title(ALG_LABEL[alg] + "\nleading term "
                     + {"quicksort": "(1/h) n ln\u00b2n", "insertion": "(c/4) n\u00b2",
                        "bubble": "(1/4h) n\u00b2 ln n"}[alg])
    axes[0].set_ylabel("symbol comparisons \u00f7 leading term")
    handles = [handle(SRC_COLOR[s], SRC_MARKER[s], "%s: measured mean (dots), exact "
                      "mean from theory (line)" % s) for s in SOURCE_P]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.955),
               ncol=2, handlelength=2.2)
    heading(fig, "Symbol comparisons S(n) relative to the paper's leading term "
            "(Table 3)",
            "A ratio tending to 1 confirms the leading term. Bars: standard error "
            "of the mean. Lines: exact mean from theory.py (checked against the "
            "paper's exact formula in Part E).")
    fig.subplots_adjust(top=0.74, wspace=0.22)
    fig.savefig(path)
    plt.close(fig)


def fig3(stats, path):
    algs = ["quicksort", "insertion", "bubble", "timsort"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, source in zip(axes, SOURCE_P):
        k = T.source_constants(SOURCE_P[source])
        all_n = []
        for alg in algs:
            pts = series(stats, source, "random", alg)
            if not pts:
                continue
            ns = np.array([n for n, _ in pts], float)
            all_n += list(ns)
            if alg in T.ALGS:
                xs = np.unique(np.geomspace(ns.min(), ns.max(), 18).astype(int))
                ex = [exact_S(alg, int(x), source) / T.key_comparisons(alg, int(x))
                      for x in xs]
                ax.plot(xs, ex, color=ALG_COLOR[alg], lw=1.6, zorder=2)
            dot(ax, ns, [e["ratio"] for _, e in pts], [e["ratio_se"] for _, e in pts],
                ALG_COLOR[alg], ALG_MARKER[alg])
        if not all_n:
            continue
        xs = np.geomspace(min(all_n), max(all_n), 50)
        ax.plot(xs, np.log(xs) / (2 * k["h"]), color=INK2, lw=1.2, ls=(0, (6, 4)),
                zorder=1)
        ax.axhline(k["c"], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.text(0.98, k["c"], "c(S) = %.2f" % k["c"], fontsize=8, color=INK2,
                va="top", ha="right", transform=ax.get_yaxis_transform())
        log_x(ax)
        ax.set_ylim(bottom=0)
        ax.set_title(SOURCE_TITLE[source])
    axes[0].set_ylabel("symbol comparisons per key comparison, S/K")
    axes[1].set_ylabel("")
    handles = [handle(ALG_COLOR[a], ALG_MARKER[a], ALG_LABEL[a]
                      + (": measured (dots), exact (line)" if a in T.ALGS
                         else ": measured")) for a in algs]
    handles.append(Line2D([0], [0], color=INK2, lw=1.2, ls=(0, (6, 4)),
                          label="paper's limits: ln n/2h (QuickSort, BubbleSort), "
                                "c(S) (InsertionSort)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.955),
               ncol=2, handlelength=2.2, columnspacing=1.6)
    heading(fig, "Cost of one key comparison, in symbols",
            "Paper's Discussion: S/K grows like ln n/(2h) for QuickSort and "
            "BubbleSort (not robust) but stays constant for InsertionSort (robust).")
    fig.subplots_adjust(top=0.72, wspace=0.16)
    fig.savefig(path)
    plt.close(fig)


def fig4(stats, path):
    algs = ["quicksort", "quicksort_rp", "insertion", "bubble", "timsort"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    all_n = [n for (s, o, a, n) in stats if s == "M2"]
    for ax, alg in zip(axes.flat, algs):
        ends = []
        for order in ["random", "sorted", "reverse"]:
            pts = series(stats, "M2", order, alg)
            if len(pts) < 2:
                continue
            ns = np.array([n for n, _ in pts], float)
            tm = np.array([e["t_mean"] for _, e in pts])
            shape = time_shape(alg, order)
            c = fit(list(zip(ns, tm)), shape)[0]
            xs = np.geomspace(ns.min(), ns.max(), 60)
            ax.plot(xs, [c * SHAPES[shape](x) for x in xs], color=ORDER_COLOR[order],
                    lw=1.6, zorder=2)
            dot(ax, ns, tm, None, ORDER_COLOR[order], ORDER_MARKER[order])
            ends.append((xs[-1], c * SHAPES[shape](xs[-1]), PRETTY[shape]))
        # direct labels: name the fitted shape at each line end (merge duplicates)
        ends.sort(key=lambda e: e[1])
        placed = []
        for x, y, text in ends:
            if placed and abs(LN(y) - LN(placed[-1][1])) < 0.35 * LN(10) \
                    and abs(LN(x) - LN(placed[-1][0])) < 0.2:
                if text == placed[-1][2]:
                    continue
                y = placed[-1][1] * 10 ** 0.35
            ax.text(x * 1.45, y, text, fontsize=8, color=INK2, va="center")
            placed.append((x, y, text))
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(time_ticks))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(False, which="minor")
        log_x(ax)
        if all_n:
            ax.set_xlim(min(all_n) / 1.5, max(all_n) * 6)
        ax.set_title(ALG_LABEL[alg])
    for ax in axes[0]:
        ax.set_xlabel("")
    for ax in axes[:, 0]:
        ax.set_ylabel("running time (log scale)")
    key = axes.flat[5]
    key.axis("off")
    handles = [handle(ORDER_COLOR[o], ORDER_MARKER[o], o + " input") for o in
               ["random", "sorted", "reverse"]]
    key.legend(handles=handles, loc="upper left", handlelength=2.2,
               title="Input order", title_fontsize=9, alignment="left")
    key.text(0.0, 0.42, "Each line is the theoretical shape\nfrom Part C, fitted with one\n"
             "constant on the 3 largest n and\nnamed at its right end.\n\n"
             "Quadratic cases stop at\nn = 3000 (sorted, reverse)\nor 10 000 (random).",
             transform=key.transAxes, va="top", fontsize=8.5, color=INK2)
    heading(fig, "Input order changes the cost (source M2)",
            "Dots: mean running time of the runs. Same word sets in every order, "
            "only their arrival order differs.")
    fig.subplots_adjust(top=0.88, hspace=0.32, wspace=0.18)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    path = "results_quick.csv" if args.quick else "results.csv"
    stats, problems = load(path)
    out = Report()
    runs = sorted({e["runs"] for e in stats.values()})
    out("Read %s: %d (source, order, algorithm, n) groups, runs per group: %s. "
        "Problems (unsorted output or exhausted words): %d"
        % (path, len(stats), runs, problems))
    out()
    tables(stats, out)
    os.makedirs("figures", exist_ok=True)
    style()
    fig1(stats, os.path.join("figures", "fig1_time_random.png"))
    fig2(stats, os.path.join("figures", "fig2_symbols_vs_paper.png"))
    fig3(stats, os.path.join("figures", "fig3_cost_per_comparison.png"))
    fig4(stats, os.path.join("figures", "fig4_input_orders.png"))
    out.save("tables.txt")
    print("Saved 4 figures in the 'figures' folder and all tables in tables.txt")


if __name__ == "__main__":
    main()
