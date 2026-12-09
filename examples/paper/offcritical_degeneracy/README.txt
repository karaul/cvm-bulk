Scripts of the calculations added to the paper on 8-9 December 2026 (strips 2xn away from the critical point,
crosses, overlap on the simple cubic lattice, timing, region of degeneracy).  Each script is run from this directory
and writes its output here.  Wall times are for one core of a 2.3 GHz Xeon.

crosses.py        critical points of the sets with crosses and of 4x4 without two opposite corners  -> crosses*.log
                  (rows of the table of critical points)
overlap3d.py      block 2x2x3 in three orientations against one orientation and the cube             -> overlap3d.log
offcrit.py        strips 2xn at a fixed beta J above (para) or below (ord) the critical point        -> offcrit_*.json/.log
                  usage: python3 offcrit.py para|ord K N [res_ok]
analyse_off.py    deviations from the exact solution and local exponents from offcrit_*.json
rowfields.py      effective fields of pairs of sites of one row against their separation
timing.py         CPU time of one state point: Newton-Krylov (NumPy and C kernels), assembled Jacobian,
timing10.py       natural iteration; strips 2x6 ... 2x9 and 2x10                                     -> timing*.json/.log
deg3d.py          block 2x2x3 in three orientations: where the solutions are lost                    -> deg3d.log
deg3d_thr.py      threshold above which the branch from the pure phase reaches zero field            -> deg3d_walk.log
branches2.py      isotherm of the strip 2xn inside the binodal by pseudo-arclength continuation      -> arc_2x{n}_{ratio}.npy
                  usage: python3 branches2.py n ratio [tol];  columns of the file: m, h/J, smallest probability,
                  components of the tangent in m and in the field
gen_iso.py        figure of the isotherms above and below the temperature of the loss of the solution -> isofig.tex
