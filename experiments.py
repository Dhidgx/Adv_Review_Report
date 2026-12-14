"""
experiments.py - Part D: running-time and cost measurements.

Run from the folder that contains realistic_sorting.py:
    python experiments.py            full plan (writes results.csv)
    python experiments.py --quick    small smoke test (writes results_quick.csv)

* Standard library only; peak memory stays far below 100 MB (n <= 100 000).
* Each finished measurement is appended to the CSV at once, so you can stop the
  run (Ctrl+C) at any time and start it again later: finished rows are skipped.
* For every (source, n, run) ONE set of words is generated (fixed seed) and
  every algorithm sorts its own copy of that same set, so they are compared on
  identical inputs. "sorted" and "reverse" reuse the M2 words in sorted order.
* Only the sort itself is timed (time.perf_counter), with the garbage
  collector paused, like Python's timeit module does.
"""

import argparse
import csv
import gc
import os
import platform
import random
import sys
import time
import zlib

from realistic_sorting import (MemorylessSource, SymbolComparator, bubble_sort,
                               insertion_sort, quicksort, safe_word_length,
                               timsort)

SOURCES = {"M2": [0.5, 0.5],          # unbiased binary source M_2 (paper p. 607)
           "B0.9": [0.9, 0.1]}        # binary source B_p, p = 0.9 (low entropy)
SIZES = [100, 300, 1000, 3000, 10000, 30000, 100000]
RUNS = 5

FAST = 100000      # largest n for the Theta(n log n)-type cases
SLOW = 3000        # largest n for cases that are quadratic in pure Python

# (source, input order, {algorithm: largest n}). The paper's model (random
# order) gets the widest ranges; sorted/reverse inputs cap quadratic cases at 3000.
CASES = [
    ("M2", "random", {"quicksort": FAST, "quicksort_rp": FAST,
                      "insertion": 10000, "bubble": 10000,
                      "timsort": FAST, "builtin": FAST}),
    ("B0.9", "random", {"quicksort": FAST, "insertion": 10000, "bubble": SLOW,
                        "timsort": FAST, "builtin": FAST}),
    ("M2", "sorted", {"quicksort": SLOW, "quicksort_rp": FAST,
                      "insertion": FAST, "bubble": SLOW,
                      "timsort": FAST, "builtin": FAST}),
    ("M2", "reverse", {"quicksort": SLOW, "quicksort_rp": FAST,
                       "insertion": SLOW, "bubble": SLOW,
                       "timsort": FAST, "builtin": FAST}),
]

FIELDS = ["source", "order", "algorithm", "n", "run", "seed", "word_length",
          "seconds", "key_comparisons", "symbol_comparisons", "exhausted",
          "sorted_ok"]


def run_algorithm(name, words, seed):
    """Sort a copy of words with one algorithm; return (seconds, comparator, result)."""
    a = list(words)
    cmp = SymbolComparator()
    gc.disable()
    t0 = time.perf_counter()
    if name == "quicksort":                     # the paper's version (first pivot)
        quicksort(a, cmp, pivot="first")
    elif name == "quicksort_rp":                # random pivot
        quicksort(a, cmp, pivot="random", rng=random.Random(seed + 1))
    elif name == "insertion":
        insertion_sort(a, cmp)
    elif name == "bubble":
        bubble_sort(a, cmp)
    elif name == "timsort":                     # built-in sort, comparisons counted
        timsort(a, cmp)
    elif name == "builtin":                     # built-in sort, native comparisons
        cmp = None
        a.sort()
    else:
        raise ValueError(name)
    seconds = time.perf_counter() - t0
    gc.enable()
    return seconds, cmp, a


def system_info():
    """Hardware/software description for the report's experimental setup."""
    lines = ["Python %s (%s)" % (platform.python_version(),
                                 platform.python_implementation()),
             "OS: %s" % platform.platform()]
    cpu, ram = platform.processor() or "unknown", None
    if sys.platform.startswith("win"):
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            ram = status.ullTotalPhys / 2 ** 30
        except (OSError, AttributeError):
            pass
    elif os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as f:
            ram = int(f.readline().split()[1]) / 2 ** 20
    lines.append("CPU: %s (%s logical cores)" % (cpu, os.cpu_count()))
    lines.append("RAM: %s" % ("%.1f GB" % ram if ram else "unknown"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="small smoke test: n <= 1000, 2 runs")
    args = parser.parse_args()
    sizes = [n for n in SIZES if n <= 1000] if args.quick else SIZES
    runs = 2 if args.quick else RUNS
    out_name = "results_quick.csv" if args.quick else "results.csv"

    info = system_info()
    print(info)
    with open("system_info.txt", "w") as f:
        f.write(info + "\n")

    done = set()
    if os.path.exists(out_name):
        with open(out_name, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["source"], row["order"], row["algorithm"],
                          int(row["n"]), int(row["run"])))
        print("Resuming: %d measurements already in %s" % (len(done), out_name))
    new_file = not os.path.exists(out_name)
    out = open(out_name, "a", newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    start = time.time()
    total_bad = 0
    for source, order, caps in CASES:
        probs = SOURCES[source]
        for n in sizes:
            todo = [alg for alg, cap in caps.items() if n <= cap]
            times = {alg: [] for alg in todo}
            for run in range(runs):
                pending = [alg for alg in todo
                           if (source, order, alg, n, run) not in done]
                if not pending:
                    continue
                seed = zlib.crc32(("%s|%d|%d" % (source, n, run)).encode())
                length = safe_word_length(probs, n)
                words = MemorylessSource(probs).words(n, length, random.Random(seed))
                if order == "sorted":
                    words.sort()
                elif order == "reverse":
                    words.sort(reverse=True)
                expected = sorted(words)
                for alg in pending:
                    seconds, cmp, result = run_algorithm(alg, words, seed)
                    ok = result == expected
                    total_bad += (not ok) + (cmp.exhausted if cmp else 0)
                    writer.writerow({
                        "source": source, "order": order, "algorithm": alg,
                        "n": n, "run": run, "seed": seed, "word_length": length,
                        "seconds": "%.6f" % seconds,
                        "key_comparisons": cmp.key_comparisons if cmp else "",
                        "symbol_comparisons": cmp.symbol_comparisons if cmp else "",
                        "exhausted": cmp.exhausted if cmp else "",
                        "sorted_ok": ok})
                    out.flush()
                    times[alg].append(seconds)
                if sum(t[-1] for t in times.values() if t) > 5:
                    print("      %s %s n=%d: run %d of %d done (%.1f min so far)"
                          % (source, order, n, run + 1, runs,
                             (time.time() - start) / 60))
            summary = "  ".join("%s %.3gs" % (alg, sum(t) / len(t))
                                for alg, t in times.items() if t)
            if summary:
                print("[%6.1f min] %-4s %-7s n=%-6d mean time: %s"
                      % ((time.time() - start) / 60, source, order, n, summary))
    out.close()
    print("Finished in %.1f min. Results in %s. Problems (unsorted output or "
          "exhausted words): %d" % ((time.time() - start) / 60, out_name, total_bad))


if __name__ == "__main__":
    main()
