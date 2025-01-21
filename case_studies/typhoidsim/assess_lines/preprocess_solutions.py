"""
Preprocess the solutions.
"""

import os
import toml
from pathlib import Path
import project
from collections import defaultdict
import polars as pl
import sciris as sc
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

os.chdir(sc.thisdir())
root_dir = Path(__file__).parents[1]

# load config
config = toml.load(root_dir / "migrate" / "migrate.toml")["config"]

# list of files
files = config["files"]

# filter = True
# for file in files:
#     # create reference diff
#     ref_diff = project.Diff(
#         root_dir / "1.0.3" / file, root_dir / "2.2.0" / "mig-human" / Path(file).name
#     )
#     filtered_diff_list = []
#     for e in tqdm(ref_diff.diff_list):
#         if filter and (project.ai.assess_diff(e["diff"], model="gpt-4o") == 1):
#             filtered_diff_list.append(e)

#     if len(filtered_diff_list) > 0:
#         print(f"Filtered {len(ref_diff.diff_list)} down to {len(filtered_diff_list)}")
#         ref_diff.diff_list = filtered_diff_list

#     project.write_jsonl(
#         root_dir
#         / "assess_lines"
#         / "data"
#         / f"ref_filtered_{Path(file).name.split('.')[0]}",
#         ref_diff.diff_list,
#     )

# check results
for file in files:
    project.logger('********************************', color='red')
    diff_list = project.read_jsonl(
        root_dir
        / "assess_lines"
        / "data"
        / f"ref_filtered_{Path(file).name.split('.')[0]}"
    )
    for i, diff in enumerate(diff_list):
        project.logger(f'{file}/{i}', color='yellow')
        project.logger(diff['diff'], color='green')
        project.logger('---------------------')
    input('Press enter to continue...')