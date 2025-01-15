import json
import csv
import os
import sciris as sc
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
# increase resolution of figures
plt.rcParams['figure.dpi'] = 300

def load_data(files):
    sns.set_style('ticks')
    print("loading data")
    res = defaultdict(list)
    for file in files:
        # figure out meta-data
        stem = file.stem
        method = stem.split(":")[0]
        if method.startswith("aim"):
            model = stem.split(":")[1]
        else:
            model = 'human'

        # load the report
        with open(file, 'r') as f:
            coverage_json = json.load(f)

        summary = coverage_json['summary']
        try:            
            pass_pct = summary.get('passed', 0) / summary.get('total',0) * 100
        except ZeroDivisionError:
            pass_pct = 0
        print(f'{stem}: {pass_pct}')
        res['experiment'].append(stem)
        res['mmodel'].append(model)
        res['method'].append(method)        
        res['pass'].append(pass_pct)

    df = pd.DataFrame(res)    
    dfp = df.pivot(columns='mmodel', index='method', values='pass')
    cols = list(dfp.columns)
    cols.remove('human')
    dfp = dfp[cols + ['human']]
    ax = plt.gca()
    sns.heatmap(ax=ax, data=dfp, vmin=0, vmax=100, annot=True, cmap=sns.cubehelix_palette(as_cmap=True), fmt='0.0f')
    # rotate the x-axis labels
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("passing_heatmap.png")

if __name__ == "__main__":
    this_dir = Path(__file__).resolve().parent
    # load the data
    files = sc.getfilepaths( this_dir / "reports", pattern="*.json")
    load_data(files)
