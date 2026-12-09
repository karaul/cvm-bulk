Binodal, region of degeneracy and isotherms inside the binodal (9 December 2026): figures "isoloss" (six panels) and
"degregion" (eight panels) of the paper.  Each script is run from this directory and writes its output here.

scan_isotherms.py   for one set (n = strip 2xn, k1s, 3x3, cross4): threshold beta_g by bisection, ends of the branch of the
                    isotherm that starts from the coexisting phase at a set of temperatures below it, binodal
                                                                                            -> scan_{case}.json/.log
arc_isotherm.py     isotherm by pseudo-arclength continuation (as ../offcritical_degeneracy/branches2.py, also for the
                    compact sets)                                                           -> arc_{case}_{ratio}.npy/.log
make_isofig.py      figure of the isotherms; reads the curves here and in ../offcritical_degeneracy
                                                                                            -> isofig.tex, isotherm_sections.json
make_fig.py         figure of the regions; reads scan_*.json, ../../out_degeneracy_strips.json, fixed_density_compact.json,
                    ../../out_degeneracy_newton.json (cross) and isotherm_sections.json     -> regionfig.tex
tg_fixed_density.py top of the region, T_g only, for large clusters (2x9, 4x4): loss at a fixed density at a few
                    densities around the top, Newton-Krylov; the file is written after every density and an
                    interrupted run is continued by the same command                        -> tg_{case}.json
colab_tg_cell.py    one Colab cell: unpacks cvm-bulk-0.4.1.zip and this archive from Drive, builds the kernel and runs
                    tg_fixed_density.py for 2x9 and 4x4 and scan_isotherms.py for 2x6 (two processes); results in
                    CVM_interface/paper_runs/tg_2026-12-09 on Drive
fixed_density_compact.json/.log   loss at a fixed density for K1s and 3x3 on the grid 0.05 in m:
                    python3 ../../run_degeneracy_newton.py k1+2x2 3x3 m=0.00,0.05,...,0.95 out=fixed_density_compact.json

Runs (O = 0.002,0.005,0.01,0.015,0.02,0.03,...,0.15,0.175,...,0.30,0.35,0.40):
  scan_isotherms.py 2|3|4|k1s dth=0.001 offs=O rmax=1.62        5 s, 19 s, 31 s, 8 s
  scan_isotherms.py 5|3x3     dth=0.002 offs=O rmax=1.62        143 s, 40 s
  scan_isotherms.py cross4    dth=0.004 offs=0.002,0.005,0.01,0.015,0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.125,0.15,0.20,0.25,0.30,0.40      632 s
  scan_isotherms.py 6         the same options                                                                                    1120 s
  scan_isotherms.py 6|cross4 extend=1 h0=0.2 rmax=1.56          binodal below 1.40 (1.36) beta_c, where the start in the field 0.5 fails
  arc_isotherm.py k1s 1.22|1.30 (also 1.20, 1.35);  4 1.20;  cross4 1.10 (77 s), 1.15 (47 s)
Wall times are for one of two cores of the cloud machine, partly shared with other jobs.

Step control.  A step in density is rejected when the correction of the corrector exceeds JUMP = 0.25 of the step of the
predictor, compared over the unknowns only (types 2..T).  The first version of the test (the one of
../../run_isotherm_branch.py) compared all types, the given magnetisation included, with JUMP = 1: for 2x2 it ended the
branch where the solution is regular, and for 2x3 it let the branch pass a narrow fold, so that the threshold depended on
the step (1.3122-1.3128); with the present test the threshold of 2x3 is 1.3120-1.3122 for dth = 0.005, 0.002, 0.0005.
For 2x4, 2x5, K1s, 3x3 and the cross the ends of the branch are the same with both tests (to 2e-4 in theta_A).
scan_2x6 was repeated with the present test on 9 December (14:13-14:36): the threshold and 21 of 23 ends are the same;
at 1.201 beta_c the branch now ends at theta_A = 0.046 (before 0.066), so that the end moves to the binodal between
1.191 and 1.201 beta_c, and at 1.411 beta_c it ends at 0.0157 (before it left the physical sheet).  At 1.46 and
1.56 beta_c the start fails.
2x7 (3213 unknowns): one branch that passes through took 1018 s with the assembled Jacobian; not computed.

T_g of 4x4 and 2x9 (9 December): not obtained; decision of the author: they are not put into the table and the figure
of the scaling, the text says that double precision is not enough.
  4x4 here (tg_4x4.json, tg_4x4.log; two cores, C kernel):          m = 0: 1.1930 beta_c (86 s);  0.2: 1.1658 (291 s);  0.4: 1.1616 (199 s)
  4x4 in Colab (tg_4x4_colab.json/.log; the same script and kernel): m = 0: 1.1930 (393 s);  0.2: 1.1584 (814 s);  0.4: 1.1672 (1179 s);
                                                                    0.6: 1.1720 (784 s);  0.8: no solution at the start; then stopped
  The smallest probability at the loss is 2e-16 at m = 0 (it falls to the rounding level along the path) and 1e-15 to 4e-15
  at the other densities; the values at m = 0.2 and 0.4 differ between the two computers by 0.005-0.007 beta_c.
  2x9 in Colab: tables 76 s (14 s here); no density finished in 50 minutes; stopped.  Colab is 4.6 times slower than the
  machine of this session on the identical run (4x4, m = 0).
  2x8, check of the value of the table: tg_2x8_m0.00.json, tg_2x8_m0.10.json (start at 1.04 K_c, step down to 5e-5):
  1.1295 at m = 0 and 1.1310 at m = 0.1, as in ../../out_degeneracy_strips.json (1.1295, 1.1309).
