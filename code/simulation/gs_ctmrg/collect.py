"""Collect the iCTMRG/BP energies (RESULT lines of the gs_ctm.jl logs) into a table, with Ref. 7 for comparison."""
import re, glob, sys
sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/code/figures')
import numpy as np
from ruby_data import REF_HS, REF_ES
rows = []
for f in sorted(glob.glob('/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/logs/ctm_*.log')):
    proj = 'full' if '_full_' in f else 'half'
    for line in open(f):
        m = re.match(r'RESULT state_h([\d.]+)_(\w+)_D(\d+)(?:_c8)?\.jls h = ([\d.]+) D = (\d+) χ = (\d+)(?: cell (\d+x\d+))? E_BP = (\S+) E_iCTMRG = (\S+) spread = (\S+) \((\S+) s\)', line)
        if m:
            h, seed, D, _, _, chi, cell, ebp, ectm, spread, t = m.groups()
            seed = seed + ('' if cell in (None, '1x1') else '@' + cell)
            rows.append((float(h), seed, int(D), int(chi), proj, float(ebp), float(ectm), float(spread), float(t)))
rows.sort()
ref = dict(zip(np.round(REF_HS, 3), REF_ES))
print(f"{'h':>5} {'seed':>7} {'D':>3} {'chi':>4} {'proj':>4} {'E_BP':>13} {'E_iCTMRG':>13} {'spread':>8} {'E_ref7':>13} {'iCTMRG-ref7':>12}")
for h, seed, D, chi, proj, ebp, ectm, spread, t in rows:
    r = ref.get(round(h, 3), np.nan)
    print(f"{h:5.2f} {seed:>7} {D:3d} {chi:4d} {proj:>4} {ebp:13.8f} {ectm:13.8f} {spread:8.1e} {r:13.8f} {ectm - r:12.2e}")
