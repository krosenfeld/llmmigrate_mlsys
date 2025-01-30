"""
Validate the diff calculation on demographics.py

Expected:
    original <-> final: 14 changes
    final <-> migrated_new1: 3 changes
"""

import sciris as sc
import project

# Set paths
f = sc.objdict()
file = 'demographics.py'
f.ori = 'original'
f.fin = 'final'
f.mig = 'migrated_new1'
for k,v in f.items(): f[k] = sc.path(v) / file

fo = project.Diff(f.fin, f.ori)
fm = project.Diff(f.fin, f.mig)
mo = project.Diff(f.mig, f.ori)

of = project.Diff(f.ori, f.fin)
mf = project.Diff(f.mig, f.fin)
om = project.Diff(f.ori, f.mig)
