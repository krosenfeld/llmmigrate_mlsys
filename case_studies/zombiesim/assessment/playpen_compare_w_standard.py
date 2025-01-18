import os
import toml
from pathlib import Path
import project

os.chdir(Path(__file__).parent)
CASE_STUDY_DIR = Path(__file__).resolve().parents[1]

v0 = '0.5.3'
v1 = '2.1.1'
method = 'aim-lc'
model = 'llama3-70b'
file = 'zombie.py'

d0 = project.Diff(CASE_STUDY_DIR / v0 / file, CASE_STUDY_DIR / v1 / 'mig-human' / file)
d1 = project.Diff(CASE_STUDY_DIR / v0 / file, CASE_STUDY_DIR / v1 / method / model / file)

for e0 in d0.diff_list:
    e1 = d1.get_diffs_by_lines(e0['lines'])
    project.logger(e0['diff'], color='blue')
    project.logger(e1, color='green')
    print("pause")
