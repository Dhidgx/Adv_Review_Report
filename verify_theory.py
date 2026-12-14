"""
verify_theory.py - Part C: numerical checks of the theoretical analysis.

Run from the folder that contains realistic_sorting.py:
    python verify_theory.py

Standard library only. It checks:
  [1] best / average / worst key comparisons over ALL n! input orders (n <= 8)
      against the closed forms derived in Part C;
  [2] the QuickSort average-case recurrence, solved exactly, against the closed
      form 2(n+1)H_n - 4n and against the paper's Table 1 (sum of pi(i, j));
  [3] growth for large n (each ratio must tend to 1);
  [4] the symbol-comparison bounds K <= S <= L*K, on inputs that reach them.
"""

import itertools
import math
import random
from fractions import Fraction

from realistic_sorting import (SymbolComparator, bubble_sort, insertion_sort,
                               quicksort, table1_pi)


class KeyCounter:
    """Comparator for plain integer keys that only counts key comparisons."""

    def __init__(self):
        self.key_comparisons = 0

    def less(self, x, y):
        self.key_comparisons += 1
        return x < y


def harmonic(n):
    """Exact harmonic number H_n = 1 + 1/2 + ... + 1/n."""
    return sum((Fraction(1, k) for k in range(1, n + 1)), Fraction(0))


# --- closed forms derived in Part C (all exact) -----------------------------
def qs_best(n):
    """Balanced splits: sum of floor(log2 k), k = 1..n."""
    return sum(k.bit_length() - 1 for k in range(1, n + 1))


def qs_best_closed(n):
    """Same value in closed form: (n+1)*floor(lg n) - 2^(floor(lg n)+1) + 2."""
    if n < 1:
        return 0
    k = n.bit_length() - 1
    return (n + 1) * k - 2 ** (k + 1) + 2


def qs_avg(n):
    return 2 * (n + 1) * harmonic(n) - 4 * n


def ins_avg(n):
    return Fraction(n * (n - 1), 4) + n - harmonic(n)


def quadratic(n):
    return n * (n - 1) // 2


ALGOS = [
    # name, sort function, best, average, worst
    ("quicksort", lambda a, c: quicksort(a, c, pivot="first"),
     qs_best, qs_avg, quadratic),
    ("insertion", insertion_sort, lambda n: max(n - 1, 0), ins_avg, quadratic),
    ("bubble", bubble_sort, quadratic, quadratic, quadratic),
]


def check_1_brute_force(max_n=8):
    print("[1] Key comparisons over ALL n! input orders, measured (formula)")
    print("    quicksort: best = sum floor(log2 k), avg = 2(n+1)H_n - 4n, "
          "worst = n(n-1)/2")
    print("    insertion: best = n-1, avg = n(n-1)/4 + n - H_n, worst = n(n-1)/2")
    print("    bubble   : always n(n-1)/2")
    print("    %-10s%3s%16s%24s%16s%7s"
          % ("algorithm", "n", "best", "average", "worst", "match"))
    all_ok = True
    for name, sort, best, avg, worst in ALGOS:
        for n in range(1, max_n + 1):
            counts = []
            for perm in itertools.permutations(range(n)):
                cmp = KeyCounter()
                sort(list(perm), cmp)
                counts.append(cmp.key_comparisons)
            lo, hi = min(counts), max(counts)
            mean = Fraction(sum(counts), len(counts))
            ok = lo == best(n) and mean == avg(n) and hi == worst(n)
            all_ok = all_ok and ok
            print("    %-10s%3d%8d (%4d)%12.4f (%8.4f)%8d (%4d)%7s"
                  % (name, n, lo, best(n), float(mean), float(avg(n)),
                     hi, worst(n), "ok" if ok else "FAIL"))
    print("    all 24 rows match the formulas:", all_ok)


def check_2_recurrence(max_n=100):
    print("\n[2] QuickSort average case, n = 1..%d (exact fractions)" % max_n)
    # recurrence: C(0) = 0,  C(n) = (n - 1) + (2/n) * (C(0) + ... + C(n-1))
    c_values, prefix = [Fraction(0)], Fraction(0)
    for n in range(1, max_n + 1):
        prefix += c_values[n - 1]
        c_values.append(n - 1 + Fraction(2, n) * prefix)
    rec_eq_closed = all(c_values[n] == qs_avg(n) for n in range(1, max_n + 1))
    print("    recurrence == 2(n+1)H_n - 4n for every n:", rec_eq_closed)

    def table1_sum(name, n):
        return sum((table1_pi(name, i, j) for i in range(1, n + 1)
                    for j in range(i + 1, n + 1)), Fraction(0))

    print("    sum of Table 1 pi(i,j) == average formula for every n:")
    print("      quicksort :", all(table1_sum("quicksort", n) == qs_avg(n)
                                   for n in range(1, max_n + 1)))
    print("      insertion :", all(table1_sum("insertion", n) == ins_avg(n)
                                   for n in range(1, max_n + 1)))
    print("      bubble    :", all(table1_sum("bubble", n) == quadratic(n)
                                   for n in range(1, max_n + 1)))
    print("    best-case closed form == sum floor(log2 k) for n <= 2000:",
          all(qs_best_closed(n) == qs_best(n) for n in range(1, 2001)))
    print("    example: C(10) = %s = %.4f" % (c_values[10], float(c_values[10])))


def check_3_growth():
    print("\n[3] Growth for large n (every ratio tends to 1, slowly)")
    print("    %8s%18s%18s%18s%18s"
          % ("n", "QS best", "QS avg", "QS worst", "Ins avg"))
    print("    %8s%18s%18s%18s%18s"
          % ("", "/(n log2 n)", "/(2n ln n)", "/(n^2/2)", "/(n^2/4)"))
    euler_gamma = 0.5772156649015329
    for e in range(2, 10):
        n = 10 ** e
        h_n = math.log(n) + euler_gamma + 1 / (2 * n) - 1 / (12 * n * n)
        best = qs_best_closed(n)
        avg = 2 * (n + 1) * h_n - 4 * n
        ins = n * (n - 1) / 4 + n - h_n
        print("    10^%-5d%18.4f%18.4f%18.4f%18.4f"
              % (e, best / (n * math.log2(n)), avg / (2 * n * math.log(n)),
                 quadratic(n) / (n * n / 2), ins / (n * n / 4)))


def check_4_symbol_bounds():
    print("\n[4] Symbol comparisons S versus key comparisons K: K <= S <= L*K")
    sorts = [("quicksort", lambda a, c: quicksort(a, c, pivot="first")),
             ("insertion", insertion_sort), ("bubble", bubble_sort)]
    # (a) lower end: 26 words whose first letters all differ -> every
    #     comparison is decided by the first symbol, so S = K
    words = [chr(ord("a") + k) + "zzzzzzz" for k in range(26)]
    random.Random(5).shuffle(words)
    print("    (a) 26 words, all first letters different (L = 8), random order")
    for name, sort in sorts:
        cmp = SymbolComparator()
        sort(list(words), cmp)
        print("        %-10s K = %5d   S = %5d   S == K: %s"
              % (name, cmp.key_comparisons, cmp.symbol_comparisons,
                 cmp.symbol_comparisons == cmp.key_comparisons))
    # (b) upper end: 200 words of length L = 64 sharing a 56-symbol prefix,
    #     in each algorithm's worst input order -> S close to L*K
    n, length, shared = 200, 64, 56
    words = sorted("a" * shared + format(k, "08b").replace("0", "a")
                   .replace("1", "b") for k in range(n))
    print("    (b) %d words, L = %d, all sharing a %d-symbol prefix"
          % (n, length, shared))
    cases = [("quicksort", sorts[0][1], words, "sorted"),
             ("insertion", insertion_sort, words[::-1], "reverse"),
             ("bubble", bubble_sort, words[::-1], "reverse")]
    for name, sort, data, order in cases:
        cmp = SymbolComparator()
        sort(list(data), cmp)
        k, s = cmp.key_comparisons, cmp.symbol_comparisons
        print("        %-10s %-8s K = %6d   S = %8d   S/K = %5.2f   L*K = %8d"
              % (name, order, k, s, s / k, length * k))


if __name__ == "__main__":
    check_1_brute_force()
    check_2_recurrence()
    check_3_growth()
    check_4_symbol_bounds()
