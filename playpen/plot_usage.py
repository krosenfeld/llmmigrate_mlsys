import os
from pathlib import Path
import matplotlib.pyplot as plt
import sciris as sc
import seaborn as sns
import polars as pl
import pandas as pd
from tinydb import TinyDB, Query
from collections import defaultdict
import project

def latex_with_lines(df, *args, **kwargs):
    # https://stackoverflow.com/questions/37417611/pandas-to-latex-how-to-make-lines-in-tables
    kwargs['column_format'] = '|'.join([''] + ['l'] * df.index.nlevels
                                            + ['r'] * df.shape[1] + [''])
    res = df.style.format(precision=2).to_latex(*args, **kwargs)
    return res.replace('\\\\\n', '\\\\ \\hline\n')

methods = ["aim-nc", "aim-rc", "aim-lc"]
case_study_dict = {
    "typhoidsim": "TyphoidSim",
    "parcels_tutorials": "Parcels",
    "briefgpt": "BriefGPT",
}

# costs/1M tokens from https://openai.com/api/pricing/ (2025/01/28), not using cached pricing
cost_model = {
    "gpt-4o": {"input": 2.50, "output": 10.0},
    "gpt-4o-mini": {"input": 0.150, "output": 0.60},
    "o1": {"input": 15.0, "output": 60.0},
}


def parse_id(id):
    return {element.rsplit(".")[0]: element.rsplit(".")[1] for element in id.split("_")}


costs = defaultdict(list)
for case_study in case_study_dict.keys():
    with TinyDB(project.paths.root / "case_studies" / case_study / "ledger.json") as db:
        table = db.table("cost")
        for entry in table.all():
            entry_id = parse_id(entry["id"])
            costs['id'].append(entry["id"])
            costs["case_study"].append(case_study)
            for k, v in entry_id.items():
                costs[k].append(v)
            cols = list(entry.keys())
            cols.remove("id")
            for c in cols:
                costs[c].append(entry[c])

        # table = db.table('timing')

# Table with cost estimates

df_counts = pl.DataFrame(costs)
# filter for the methods we consider
df_counts = df_counts.filter(pl.col("method").is_in(methods))
# filter for the models we consiter
df_counts = df_counts.filter(pl.col("model").is_in(["gpt-4o-mini", "gpt-4o", "o1"]))
# TODO: filter for the models we consider
temp = df_counts.group_by(["case_study", "method", "model"]).len()
assert temp["len"].unique().max() == 10, (
    "Issue with the number of trials (expecting max 10)"
)
df_counts_totals = df_counts.group_by(["case_study", "method", "model"]).agg(
    (pl.sum("total"), pl.sum("prompt"), pl.sum("completion"), pl.len().alias("count"))
)
df_counts_totals = df_counts_totals.filter(pl.col("count") == 10)

# now translate to costs
df_cost = df_counts_totals[["model", "case_study", "method", "prompt", "completion"]]
df_cost = df_cost.with_columns(
    pl.struct(["model", "prompt", "completion"]).map_elements(
        lambda x: cost_model[x["model"]]["input"] * x["prompt"] / 1e6
        + cost_model[x["model"]]["output"] * x["completion"] / 1e6,
        return_dtype=pl.Float64,
    ).alias('cost')
)
df_cost = df_cost.sort(['model', 'case_study', 'method'])
df_cost = df_cost.with_columns(pl.struct(['case_study']).map_elements(lambda x: case_study_dict[x['case_study']], return_dtype=pl.Utf8).alias('case_study'))
# df_cost = df_cost.rename({"case_study": "Case Study", "model": "Model", "method": "Method", "prompt": "Prompt", "completion": "Completion", "cost": "Cost\\footnote{Does not include reasoning tokens for o1.} (USD)"})
df_cost = df_cost.rename({"case_study": "Case Study", "model": "Model", "method": "Method", "prompt": "Prompt", "completion": "Completion", "cost": "Cost (USD)"})

df = pd.DataFrame(df_cost.to_dict())
with open(project.paths.root / 'playpen' / 'cost_table.tex', 'w') as f:
    f.write(latex_with_lines(df))

print("pause")
