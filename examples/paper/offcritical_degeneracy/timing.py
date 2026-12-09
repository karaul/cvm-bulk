"""CPU time (process time, one thread) of one state point by the three methods and the available kernels, on one core.
State: symmetric solution at beta J = 0.40, h = 0, cold start from the uncorrelated state."""
import json, os, sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from cvm_bulk import CVM, Lattice, rect
SQ = Lattice(2, "D4"); K = 0.40; rows = []
PLAN = {6: ["numpy", "c"], 7: ["numpy", "c"], 8: ["numpy", "c"], 9: ["numpy", "c"], 10: ["numpy", "c"]}
FULL_MAX, NAT_MAX = 8, 7
for n, engines in PLAN.items():
    row = {"n": n}
    for eng in engines:
        t0 = time.process_time(); M = CVM([rect(2, n)], SQ, engine=eng, verbose=False); row["unknowns"] = int(M.n_unknowns); row[f"tables_{eng}"] = time.process_time() - t0
        methods = ["newton"] + (["full"] if n <= FULL_MAX and eng == "c" else []) + (["natural"] if n <= NAT_MAX and eng == "c" else [])
        for meth in methods:
            t0 = time.process_time()
            try:
                r = M.solve(K, method=meth, verbose=False)
                row[f"{meth}_{eng}"] = time.process_time() - t0; row[f"{meth}_{eng}_res"] = float(r.residual); row[f"{meth}_{eng}_it"] = int(getattr(r, "iterations", 0)); row[f"{meth}_{eng}_cg"] = int(getattr(r, "n_cg", 0) or 0)
                row[f"{meth}_{eng}_bf"] = float(r.beta_f)
            except Exception as e:
                row[f"{meth}_{eng}"] = None; row[f"{meth}_{eng}_err"] = f"{type(e).__name__}: {e}"[:120]
            print(f"2x{n} ({row['unknowns']}) {eng:5s} {meth:7s}: " + (f"{row[f'{meth}_{eng}']:.2f} s, residual {row.get(f'{meth}_{eng}_res', 0):.0e}, iterations {row.get(f'{meth}_{eng}_it')}, CG {row.get(f'{meth}_{eng}_cg')}, beta f {row.get(f'{meth}_{eng}_bf'):.12f}" if row[f"{meth}_{eng}"] is not None else row[f"{meth}_{eng}_err"]) + f"   [tables {row[f'tables_{eng}']:.1f} s]", flush=True)
        del M
    rows.append(row); json.dump(rows, open("timing.json", "w"))
print("done")
