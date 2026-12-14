# Counting Symbols, Not Keys

Code for the Analysis of Algorithms research-paper implementation assignment.

**Paper:** J. Clément, T. H. Nguyen Thi and B. Vallée, "A general framework for the realistic analysis of sorting and searching algorithms. Application to some popular algorithms", STACS 2013, LIPIcs, pp. 598–609, doi:10.4230/LIPIcs.STACS.2013.598.

**Author:** Mudassar Hussain (Reg. No. 2026(S)-MSCS-201), Department of Computer Science, University of Engineering and Technology (UET), Lahore

**Submitted to:** Dr. Abqa Javed

**Repository:** https://github.com/Dhidgx/Adv_Review_Report

```
git clone https://github.com/Dhidgx/Adv_Review_Report.git
cd Adv_Review_Report
```

The paper counts *symbol* comparisons: keys are words from a random source, and comparing two words costs γ + 1 symbol comparisons, where γ is the length of their common prefix. We implement QuickSort (the main algorithm), with InsertionSort and BubbleSort from the same paper as baselines plus Python's Timsort. We count key comparisons K and symbol comparisons S, then compare them with the paper's claims and with exact expected values.

## Requirements

- Python 3.8 or newer. We ran it with Python 3.14.2 on Windows 10 (Intel Core i5-10210U, 8 GB RAM), and checked it again with Python 3.13 on Linux.
- `realistic_sorting.py`, `test_realistic_sorting.py`, `verify_theory.py` and `experiments.py` need nothing beyond the standard library.
- `theory.py`, `analyze.py` and `part_e_checks.py` need numpy and matplotlib:

```
python -m pip install -r requirements.txt
```

Every script fits easily in 8 GB of RAM. In our checks, the largest experiment case (n = 100,000) peaked at about 50 MB and `part_e_checks.py` at about 200 MB.

## Files

| File | What it does | Report section |
|---|---|---|
| `realistic_sorting.py` | Word source, the symbol-by-symbol comparator `LESS`, QuickSort, InsertionSort, BubbleSort, counted Timsort, and the paper's Table 1 π(i, j) | 2 |
| `test_realistic_sorting.py` | 12 unit tests: edge cases, γ + 1 cost, and an exact check of π(i, j) for n ≤ 7 | 2 |
| `verify_theory.py` | Checks best, average and worst K over all n! inputs (n ≤ 8), the QuickSort recurrence and the symbol bounds K ≤ S ≤ L·K | 3 |
| `theory.py` | The paper's constants and leading terms, plus exact mean S(n) by prefix decomposition | 3, 5 |
| `experiments.py` | Timing and counting runs: writes `results.csv` and `system_info.txt` | 4 |
| `analyze.py` | Reads `results.csv` and writes `tables.txt` and `figures/` | 4 |
| `part_e_checks.py` | Claims vs results, the time model, baselines, input orders and the paper's formulas: writes `part_e.txt` | 5 |
| `results.csv`, `system_info.txt`, `tables.txt`, `part_e.txt`, `figures/` | Our own outputs, from the run in the report | 4, 5 |

## How to run

Run these from this folder, in this order:

```
python -m unittest -v test_realistic_sorting    # 12 tests, about 1 s
python realistic_sorting.py                     # small demo
python verify_theory.py                         # all checks print True
python experiments.py --quick                   # smoke test, a few seconds, writes results_quick.csv
python experiments.py                           # full plan, writes results.csv
python analyze.py                               # tables.txt and figures/
python part_e_checks.py                         # part_e.txt, under a minute
```

- **Our results are included.** `analyze.py` and `part_e_checks.py` run straight away on the included `results.csv`. Run on that file, they rebuild `tables.txt` and `part_e.txt` exactly.
- **To measure again,** rename or delete `results.csv` first. `experiments.py` appends each finished measurement at once and skips rows that are already there. You can stop it with Ctrl+C and start it again later.
- **Run time:** on our laptop the timed sorts alone add up to about 12 minutes, and the whole run takes longer.
- **Inputs are seeded.** The words for each (source, n, run) come from a fixed seed, so key and symbol counts repeat exactly on any machine; only the times change.

## Experiment plan

- **Sources.** M2 is an unbiased binary source (h = 0.693, c = 2). B0.9 is binary with P('a') = 0.9 (h = 0.325, c = 5.56).
- **Sizes.** n = 100, 300, 1,000, 3,000, 10,000, 30,000 and 100,000, with 5 runs each.
- **Caps.** Quadratic cases stop at 10,000 on random input (3,000 for BubbleSort on B0.9) and at 3,000 on sorted or reverse input.
- **Orders.** Random input for both sources, and sorted and reverse input for M2.
- **Word length.** Each word has length L chosen so that C(n, 2) · (p² + (1 − p)²)^L ≤ 10⁻⁶. In our run no comparison ever reached the end of a word.

## QuickSort: pseudocode lines and the code

`quicksort` in `realistic_sorting.py` uses Lomuto partitioning, with an explicit stack in place of recursion.

| Pseudocode | `realistic_sorting.py` lines |
|---|---|
| push (0, n − 1) | 135 |
| while the stack is not empty | 136 |
| (lo, hi) ← pop; if lo ≥ hi: continue | 137–139 |
| if pivot = random: swap A[lo] with a random key | 140–142 |
| p ← A[lo]; m ← lo | 143–144 |
| for k ← lo + 1 to hi | 146 |
| if LESS(A[k], p): m ← m + 1; swap A[m], A[k] | 147–149 |
| swap A[lo], A[m] (p reaches its final place) | 150 |
| push the larger part, then the smaller one | 152–157 |

`LESS` is lines 57–69. InsertionSort starts at line 161, BubbleSort at line 180 and the counted Timsort at line 210.

BubbleSort follows Sedgewick: n − 1 passes from the right, each moving the smallest key left, with no early exit. Only this version gives the paper's Table 1 exactly. We checked this: the common "largest to the right" version fails 12 of the 15 pairs for n = 6, and the early-exit version fails 4.
