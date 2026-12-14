"""
part_e_checks.py - Part E: the paper's claims against our results.

Run from the project folder, after experiments.py (it reads results.csv):
    python part_e_checks.py
Needs numpy (installed together with matplotlib). Prints everything and saves
part_e.txt. Takes well under a minute and about 200 MB of memory.

 [E1] The paper's main claims vs our measurements and the exact theory
 [E2] Running time = a*K + b*S: one cost model per implementation
 [E3] Baselines at the largest sizes, and the paper's lower bound for any sort
 [E4] Input order: best and worst cases change under the symbol cost
 [E5] The paper's own formulas, checked with exact arithmetic and simulation
"""

import csv
import math
import random
from collections import defaultdict
from fractions import Fraction

import numpy as np

import theory as T
from realistic_sorting import (MemorylessSource, SymbolComparator, bubble_sort,
                               insertion_sort, safe_word_length)

SOURCE_P = {"M2": 0.5, "B0.9": 0.9}
SOURCE_F = {"M2": Fraction(1, 2), "B0.9": Fraction(9, 10)}
LABEL = {"quicksort": "QuickSort", "quicksort_rp": "QuickSort, random pivot",
         "insertion": "InsertionSort", "bubble": "BubbleSort",
         "timsort": "Timsort (counted)", "builtin": "Built-in sort (C)"}
LINES = []


def out(text=""):
    print(text)
    LINES.append(text)


def load_runs(path="results.csv"):
    """(source, order, algorithm, n) -> list of (seconds, K, S); K, S None for builtin."""
    runs = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = float(r["key_comparisons"]) if r["key_comparisons"] else None
            s = float(r["symbol_comparisons"]) if r["symbol_comparisons"] else None
            runs[(r["source"], r["order"], r["algorithm"], int(r["n"]))].append(
                (float(r["seconds"]), k, s))
    return runs


def mean(values):
    return sum(values) / len(values)


def sd(values):
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


_EXACT = {}


def exact(alg, n, source):
    key = (n, SOURCE_P[source])
    if key not in _EXACT:
        _EXACT[key] = T.exact_symbol_comparisons(n, SOURCE_P[source])
    return _EXACT[key]["quicksort" if alg == "quicksort_rp" else alg]


def sizes(runs, source, order, alg):
    return sorted(n for (s, o, a, n) in runs if (s, o, a) == (source, order, alg))


# ---------------------------------------------------------------------------
def e1_main_claims(runs):
    out("[E1] The paper's main claims (Table 3, Discussion), random input order")
    out("  S/lead = symbol comparisons divided by the paper's leading term; it "
        "should tend to 1 as n grows")
    out("  %-14s %-5s %7s %9s %9s %11s %9s %18s"
        % ("algorithm", "src", "max n", "S/lead", "exact", "exact 1e6", "S/K",
           "paper's S/K limit"))
    for alg in T.ALGS:
        for src, p in SOURCE_P.items():
            ns = sizes(runs, src, "random", alg)
            n = ns[-1]
            rows = runs[(src, "random", alg, n)]
            s_mean = mean([r[2] for r in rows])
            k_mean = mean([r[1] for r in rows])
            lead = T.leading_term(alg, n, p)
            k = T.source_constants(p)
            limit = ("c(S) = %.2f" % k["c"] if alg == "insertion"
                     else "ln n/2h = %.2f" % (math.log(n) / (2 * k["h"])))
            out("  %-14s %-5s %7d %9.3f %9.3f %11.3f %9.2f %18s"
                % (LABEL[alg], src, n, s_mean / lead, exact(alg, n, src) / lead,
                   exact(alg, 10 ** 6, src) / T.leading_term(alg, 10 ** 6, p),
                   s_mean / k_mean, limit))
    out()
    out("  Effect of the source: S(B0.9) / S(M2) at the same n")
    out("  %-14s %7s %9s %9s   %s" % ("algorithm", "n", "measured", "exact",
                                     "paper's leading terms predict"))
    hm, hb = (T.source_constants(SOURCE_P[s])["h"] for s in ("M2", "B0.9"))
    cm, cb = (T.source_constants(SOURCE_P[s])["c"] for s in ("M2", "B0.9"))
    for alg in T.ALGS:
        n = max(set(sizes(runs, "M2", "random", alg))
                & set(sizes(runs, "B0.9", "random", alg)))
        meas = (mean([r[2] for r in runs[("B0.9", "random", alg, n)]])
                / mean([r[2] for r in runs[("M2", "random", alg, n)]]))
        ex = exact(alg, n, "B0.9") / exact(alg, n, "M2")
        pred = ("c(B0.9)/c(M2) = %.3f" % (cb / cm) if alg == "insertion"
                else "h(M2)/h(B0.9) = %.3f" % (hm / hb))
        out("  %-14s %7d %9.3f %9.3f   %s" % (LABEL[alg], n, meas, ex, pred))
    out()
    zs = []
    for (src, order, alg, n), rows in runs.items():
        if order == "random" and alg in T.ALGS and len(rows) > 1:
            s = [r[2] for r in rows]
            zs.append((mean(s) - exact(alg, n, src)) / (sd(s) / math.sqrt(len(s))))
    out("  Measured mean S vs exact mean, all %d (source, algorithm, n) groups: "
        "largest |z| = %.2f, groups with |z| > 3: %d"
        % (len(zs), max(abs(z) for z in zs), sum(abs(z) > 3 for z in zs)))
    out()


# ---------------------------------------------------------------------------
def e2_time_model(runs):
    out("[E2] Running time = a*K + b*S, fitted on every run with n >= 1000 "
        "(all sources and orders)")
    out("  a = cost of one key comparison (call overhead), b = cost of one symbol "
        "comparison, on this computer")
    out("  %-24s %8s %8s %6s %13s" % ("algorithm", "a (ns)", "b (ns)", "runs",
                                      "median |err|"))
    models = {}
    for alg in ["quicksort", "quicksort_rp", "insertion", "bubble", "timsort"]:
        data = [(t, k, s) for (src, order, a_, n), rows in runs.items()
                if a_ == alg and n >= 1000 for (t, k, s) in rows]
        t = np.array([d[0] for d in data])
        k = np.array([d[1] for d in data])
        s = np.array([d[2] for d in data])
        # least squares on relative error: minimise sum((a*K + b*S)/T - 1)^2
        (a, b), *_ = np.linalg.lstsq(np.column_stack([k / t, s / t]),
                                     np.ones(len(t)), rcond=None)
        err = np.abs((a * k + b * s) / t - 1)
        models[alg] = (a, b)
        out("  %-24s %8.0f %8.1f %6d %12.1f%%"
            % (LABEL[alg], a * 1e9, b * 1e9, len(t), 100 * np.median(err)))
    a, b = models["quicksort"]
    n = sizes(runs, "M2", "random", "quicksort")[-1]
    rows = runs[("M2", "random", "quicksort", n)]
    k_m, s_m, t_m = (mean([r[i] for r in rows]) for i in (1, 2, 0))
    out("  QuickSort, M2, n = %d: a*K = %.2f s + b*S = %.2f s = %.2f s "
        "(measured %.2f s): symbol work is %.0f%% of the time"
        % (n, a * k_m, b * s_m, a * k_m + b * s_m, t_m,
           100 * b * s_m / (a * k_m + b * s_m)))
    out("  Local log-log slope on the 3 largest n (random order, M2):")
    out("  %-14s %8s %8s %12s %10s" % ("algorithm", "K only", "S only",
                                       "a*K + b*S", "measured"))
    for alg in T.ALGS:
        ns = sizes(runs, "M2", "random", alg)[-3:]
        a, b = models[alg]
        k = [mean([r[1] for r in runs[("M2", "random", alg, n)]]) for n in ns]
        s = [mean([r[2] for r in runs[("M2", "random", alg, n)]]) for n in ns]
        tm = [mean([r[0] for r in runs[("M2", "random", alg, n)]]) for n in ns]
        x = np.log(ns)

        def slope(y):
            return np.polyfit(x, np.log(y), 1)[0]
        out("  %-14s %8.3f %8.3f %12.3f %10.3f"
            % (LABEL[alg], slope(k), slope(s),
               slope([a * ki + b * si for ki, si in zip(k, s)]), slope(tm)))
    out()


# ---------------------------------------------------------------------------
def e3_baselines(runs):
    out("[E3] Baselines, random order, source M2. S0 = (1/(2h)) n ln^2 n is the "
        "paper's asymptotic lower bound for any sorting algorithm")
    h = T.source_constants(0.5)["h"]
    for n in (10000, 100000):
        out("  n = %d" % n)
        out("  %-24s %10s %12s %14s %8s" % ("algorithm", "time (s)", "mean K",
                                            "mean S", "S/S0"))
        s0 = n * math.log(n) ** 2 / (2 * h)
        for alg in ["quicksort", "quicksort_rp", "insertion", "bubble", "timsort",
                    "builtin"]:
            rows = runs.get(("M2", "random", alg, n))
            if not rows:
                continue
            t = mean([r[0] for r in rows])
            if rows[0][1] is None:
                out("  %-24s %10.4f" % (LABEL[alg], t))
                continue
            k, s = mean([r[1] for r in rows]), mean([r[2] for r in rows])
            out("  %-24s %10.4f %12.0f %14.0f %8.2f" % (LABEL[alg], t, k, s, s / s0))
    t_qs = mean([r[0] for r in runs[("M2", "random", "quicksort", 100000)]])
    t_c = mean([r[0] for r in runs[("M2", "random", "builtin", 100000)]])
    out("  The C built-in sort is %.0fx faster than our Python QuickSort at "
        "n = 100000" % (t_qs / t_c))
    out()


# ---------------------------------------------------------------------------
def e4_orders(runs):
    out("[E4] Input order, source M2")

    def m(order, alg, n, i):
        return mean([r[i] for r in runs[("M2", order, alg, n)]])
    n = 3000
    out("  QuickSort, first pivot, n = %d: sorted %.3f s, reverse %.3f s, "
        "random %.3f s (%.0fx slower when sorted)"
        % (n, m("sorted", "quicksort", n, 0), m("reverse", "quicksort", n, 0),
           m("random", "quicksort", n, 0),
           m("sorted", "quicksort", n, 0) / m("random", "quicksort", n, 0)))
    out("  QuickSort, random pivot, n = %d: sorted %.3f s, reverse %.3f s, "
        "random %.3f s" % (n, m("sorted", "quicksort_rp", n, 0),
                           m("reverse", "quicksort_rp", n, 0),
                           m("random", "quicksort_rp", n, 0)))
    out("  BubbleSort, n = %d: sorted (no swaps) S = %.0f, %.2f s; reverse "
        "(every pair swapped) S = %.0f, %.2f s; sorted costs %.1fx the symbols"
        % (n, m("sorted", "bubble", n, 2), m("sorted", "bubble", n, 0),
           m("reverse", "bubble", n, 2), m("reverse", "bubble", n, 0),
           m("sorted", "bubble", n, 2) / m("reverse", "bubble", n, 2)))
    n = sizes(runs, "M2", "sorted", "insertion")[-1]
    out("  InsertionSort on sorted input (best case, K = n - 1), n = %d: "
        "S/K = %.2f, log2 n = %.2f" % (n, m("sorted", "insertion", n, 2)
                                       / m("sorted", "insertion", n, 1),
                                       math.log2(n)))
    out()


# ---------------------------------------------------------------------------
def e5_paper_formulas():
    out("[E5] The paper's own formulas")
    rng = random.Random(2026)
    out("  (a) Mean cost of comparing two random words (n = 2), simulated with "
        "200000 pairs per source")
    for src, p in SOURCE_P.items():
        probs = [p, 1 - p]
        words = MemorylessSource(probs).words(400000, safe_word_length(probs, 2, 1e-9),
                                              rng)
        cmp = SymbolComparator()
        for i in range(0, len(words), 2):
            cmp.less(words[i], words[i + 1])
        lam2 = T.source_constants(p)["c"]
        out("      %-5s measured %.4f | c(S) = Lambda(2) = %.4f (Prop. 9) | Prop. 7 "
            "as printed gives Lambda(2)/2 = %.4f"
            % (src, cmp.symbol_comparisons / cmp.key_comparisons, lam2, lam2 / 2))
    out("  (b) n = 5 words, 50000 simulated runs per case, mean S vs Prop. 7")
    for src, p in SOURCE_P.items():
        probs = [p, 1 - p]
        length = safe_word_length(probs, 5, 1e-9)
        for alg, sort in (("insertion", insertion_sort), ("bubble", bubble_sort)):
            total = 0
            for _ in range(50000):
                cmp = SymbolComparator()
                sort(MemorylessSource(probs).words(5, length, rng), cmp)
                total += cmp.symbol_comparisons
            printed = float(T.paper_exact_formula(alg, 5, SOURCE_F[src]))
            fixed = float(T.paper_exact_formula(alg, 5, SOURCE_F[src], head=Fraction(1)))
            out("      %-5s %-13s measured %8.3f | printed %8.3f | with "
                "C(n,2)*Lambda(2) %8.3f" % (src, LABEL[alg], total / 50000,
                                             printed, fixed))
    out("  (c) Prop. 7 against our exact prefix method, exact rationals, n = 2..40 "
        "(largest relative difference)")
    for alg in T.ALGS:
        worst_printed = worst_fixed = 0.0
        for src in SOURCE_P:
            for n in range(2, 41):
                ours = exact(alg, n, src)
                pr = float(T.paper_exact_formula(alg, n, SOURCE_F[src]))
                fx = float(T.paper_exact_formula(alg, n, SOURCE_F[src],
                                                 head=Fraction(1)))
                worst_printed = max(worst_printed, abs(pr / ours - 1))
                worst_fixed = max(worst_fixed, abs(fx / ours - 1))
        note = "(QuickSort has no such first term)" if alg == "quicksort" else ""
        out("      %-14s as printed: %.1e   with C(n,2)*Lambda(2): %.1e %s"
            % (LABEL[alg], worst_printed, worst_fixed, note))
    out("  (d) Exact mean minus the expansion to second order (Theorem 10, Table 3). "
        "A correct expansion leaves")
    out("      QuickSort: kappa2*n (a constant per n); InsertionSort: o(n); "
        "BubbleSort: o(n^2)")
    out("      d_printed = footnote 5; d_def = constant term of Lambda(s) at s = 1, "
        "the paper's own definition")
    for src, p in SOURCE_P.items():
        k = T.source_constants(p)
        h, c = k["h"], k["c"]
        out("      source %s: d_printed = %.4f, d_def = %.4f"
            % (src, k["d_printed"], k["d_definition"]))
        out("      %9s %14s %14s %17s %17s %15s %15s"
            % ("n", "QS d_printed", "QS d_def", "Ins kappa0-c/4", "Ins kappa0/2-c/4",
               "Bub d_printed", "Bub d_def"))
        out("      %9s %14s %14s %17s %17s %15s %15s"
            % ("", "(per n)", "(per n)", "(per n)", "(per n)", "(per n^2)",
               "(per n^2)"))
        for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
            e = {a: exact(a, n, src) for a in T.ALGS}
            ln = math.log(n)
            k0d = T.kappa0(h, k["d_definition"])
            ins_half = c / 4 * n * n + n * ln / h + (k0d / 2 - c / 4) * n
            out("      %9d %14.4f %14.4f %17.4f %17.4f %15.4f %15.4f"
                % (n,
                   (e["quicksort"] - T.second_order("quicksort", n, p, "d_printed")) / n,
                   (e["quicksort"] - T.second_order("quicksort", n, p, "d_definition")) / n,
                   (e["insertion"] - T.second_order("insertion", n, p, "d_definition")) / n,
                   (e["insertion"] - ins_half) / n,
                   (e["bubble"] - T.second_order("bubble", n, p, "d_printed")) / n ** 2,
                   (e["bubble"] - T.second_order("bubble", n, p, "d_definition")) / n ** 2))
    out()


def main():
    runs = load_runs()
    e1_main_claims(runs)
    e2_time_model(runs)
    e3_baselines(runs)
    e4_orders(runs)
    e5_paper_formulas()
    with open("part_e.txt", "w") as f:
        f.write("\n".join(LINES) + "\n")
    print("Saved part_e.txt")


if __name__ == "__main__":
    main()
