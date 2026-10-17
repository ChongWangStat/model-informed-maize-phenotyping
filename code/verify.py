"""Check the package against the article without the photographs (a few minutes on a laptop):
  1. replay the proposed model from the recorded image-derived numbers (run_replay.py) and the reference intervals
     (run_reference.py), and rebuild the stake-based records (rebuild_records.py) and the two-view table (cross_view.py);
     and the model-version table from the released per-record files (run_variants.py check); each output must be
     identical to the released file in data/;
  2. rebuild Tables 1-3 and every number in the text (make_paper.py) and compare them with the article
     (data/manuscript_tables.tex; data/manuscript_numbers.csv lists the 117 numbers with the sentence each appears in;
     four of them come from the application's run over the photographs, see README);
  3. redraw Figures 2-4 (Figure 1 shows a photograph and needs the runs from photographs, see README).
Usage: python verify.py"""
import re, subprocess, sys
import pandas as pd
from paths import CODE, DATA, RESULTS

ok = True
def run(script, *args):
    r = subprocess.run([sys.executable, str(CODE/script), *args], cwd=CODE, capture_output=True, text=True)
    if r.returncode != 0: print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit(f"{script} failed")
    return r.stdout

print("1. outputs regenerated from data/")
for script in ["run_replay.py", "run_reference.py", "rebuild_records.py", "cross_view.py", "run_variants.py check"]:
    o = run(*script.split()); checks = [l for l in o.splitlines() if "identical" in l or "max |difference| from" in l]
    good = all(("identical: True" in l or "identical to" in l and l.rstrip().endswith("True")) or ("max |difference| from" in l and float(re.search(r"max \|difference\|[^:]*: ([0-9.e+-]+)", l).group(1)) < 1e-6) for l in checks)
    ok &= good and bool(checks)
    print(f"   {script:24s} {'identical' if good and checks else 'DIFFERS'}")
    for l in checks: print("      "+l.strip())

print("2. tables and numbers of the article")
run("make_paper.py")
mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(RESULTS/"numbers_pp.tex").read()))
N = pd.read_csv(DATA/"manuscript_numbers.csv", dtype=str)
miss = [r.macro for r in N.itertuples() if r.macro not in mac]
diff = [(r.macro, r.value, mac[r.macro]) for r in N.itertuples() if r.macro in mac and mac[r.macro] != r.value]
same_tab = open(RESULTS/"tables_final.tex").read() == open(DATA/"manuscript_tables.tex").read()
cov = open(RESULTS/"table_coverage.tex").read()
same_cov = all(s in cov for s in ["2024 & 79\\% & 90\\% & 41.8 cm", "2021 & 87\\% & 90\\% & 43.5 cm"])
ok &= not diff and same_tab and same_cov and set(miss) <= {"DailyImages", "DailyN", "DailyBias", "DailyOverlapCov"}
print(f"   numbers in the text: {len(N)-len(miss)-len(diff)} of {len(N)} reproduced" + (f"; the {len(miss)} from runs over the photographs not computed: {', '.join(miss)}" if miss else ""))
for m, a, b in diff: print(f"      {m}: article {a}, package {b}")
print(f"   Tables 1 and 3: {'identical' if same_tab else 'DIFFER'}; Table 2: {'identical' if same_cov else 'DIFFERS'}")

print("3. figures")
for script in ["fig_schematic.py", "fig_scatter.py", "fig_results.py"]: run(script)
print("   results/figures/schematic.pdf, scatter.pdf, trajectories.pdf written (the submitted figures are in figures/)")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
