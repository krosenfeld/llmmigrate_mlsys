import argparse
import pandas as pd
import polars as pl
import numpy as np
import seaborn as sns
import sciris as sc
import matplotlib.pyplot as plt
import aimigrate as aim
from collections import defaultdict
from pathlib import Path
import project

RESULT_DIR = Path(__file__).resolve().parent / 'compare_w_standard'

def calculate_score(df: pl.DataFrame, target_token="1") -> pl.DataFrame:
    df = df.with_columns((100*pl.col(f"prob_{target_token}")).alias("score"))
    return df

def calculate_probs(df: pl.DataFrame, num_tokens: int = None, token_options: list = ["1", "2"]) -> pl.DataFrame:
    """Calculate the probabilities of the target tokens"""
    if num_tokens is None:
        num_tokens = len(token_options)
    for token in token_options:
        df = df.with_columns(
            pl.struct([f'logprob_token_{i}' for i in range(num_tokens)] + [f'logprob_value_{i}' for i in range(num_tokens)]).
            map_elements(lambda s: {k:v for k,v in zip( [s['logprob_token_{i}'.format(i=i)] for i in range(num_tokens)], 
                                                [np.exp(s['logprob_value_{i}'.format(i=i)]) for i in range(num_tokens)] )}.get(token, 0.0), return_dtype=pl.Float32).alias(f'prob_{token}'),
        )
    # compute sum
    df = df.with_columns(
        pl.struct([f"prob_{token}" for token in token_options])
        .map_elements(lambda s: np.sum(list(s.values())), return_dtype=pl.Float32)
        .alias("sum")
    )    
    # and normalize
    for token in token_options:
        df = df.with_columns(
            (pl.col(f'prob_{token}') / pl.col('sum')).alias(f'prob_{token}')
        )
    return df

def load_results(
    files, num_logprobs:int = None, token_options: list = ["1", "2"], verbose:int=0
) -> pl.DataFrame:
    """Load results from the batch API result (jsonl) and return a polars DataFrame"""

    if num_logprobs is None:
        num_logprobs = len(token_options)

    res = defaultdict(list)
    for file in files:
        results = project.io.read_jsonl(file)
        for result in results:
            custom_id = project.ai.parse_custom_id(
                result["custom_id"], ignore_ids=["id"], fix_underscores=1
            )
            # skip over empty results
            if len(result["response"]["body"]["choices"][0]["logprobs"]["content"]) == 0:
                continue
            for key, value in custom_id.items():
                res[key].append(value)
            res["result"].append(
                result["response"]["body"]["choices"][0]["message"]["content"]
            )
            for ii, content in enumerate(
                result["response"]["body"]["choices"][0]["logprobs"]["content"]
            ):
                if content["token"].strip().lower() in token_options:
                    break
            for i in range(num_logprobs):
                res[f"logprob_token_{i}"].append(
                    result["response"]["body"]["choices"][0]["logprobs"]["content"][ii][
                        "top_logprobs"
                    ][i]["token"]
                    .strip()
                    .lower()
                )
                res[f"logprob_value_{i}"].append(
                    result["response"]["body"]["choices"][0]["logprobs"]["content"][ii][
                        "top_logprobs"
                    ][i]["logprob"]
                )
    res = pl.DataFrame(res)

    # filter by temperature
    if 't' in res.columns:
        print("Filtering by temperature")
        res = res.filter(pl.col("t") == 0.0)

    # create a logprob_flag whether atleast one of the tokens in in the token options
    res = res.with_columns(
        pl.struct([f"logprob_token_{i}" for i in range(num_logprobs)])
        .map_elements(
            lambda s: len(set(s.values()) - set(token_options)) < num_logprobs,
            return_dtype=pl.Boolean,
        )
        .alias("logprob_flag")
    )

    # filter to ensure that all tokens are in token_options set
    if ARGS.verbose:
        print(f"Filtering for completeness: {100*len(res.filter(pl.col('logprob_flag'))) / len(res)}")
    res = res.filter(pl.col("logprob_flag"))

    # calculate the probabilities of the target tokens
    res = calculate_probs(res, num_tokens=num_logprobs, token_options=token_options)

    return res

def analyze_compare_methods(dataset_filter=None, suffix=None):
    """ Analyze pairwise preference results """
    sns.set_theme(style="ticks")

    files = []
    for dataset in dataset_filter:
        files += sc.getfilelist(RESULT_DIR / "raw", f"{dataset}*.jsonl")

    # load results
    df = load_results(
        files,
        num_logprobs=2,
        token_options=["1", "2"],
        verbose=ARGS.verbose
    )

    # take the mean of the scores for the reverse order
    res = defaultdict(list)
    group_by = ["mmodel", "mmethod1", "mmethod2", "file", "id"]
    skip_cnt = 0
    for group_name, group in df.group_by(group_by):
        try:
            assert len(group) == 2, "Expected two rows in group"
            group0 = group.filter(pl.col("reverse") == 0)  # not reversed
            group1 = group.filter(pl.col("reverse") == 1)  # reversed
            group0 = calculate_score(group0, target_token="1")  # model 1 was first
            group1 = calculate_score(group1, target_token="2")  # model 2 was second
            for k, v in zip(group_by, group_name):
                res[k].append(v)
            # take the average scores
            res["score"].append((group0[0]["score"][0] + group1[0]["score"][0]) / 2)
        except AssertionError as e:
            skip_cnt += 1
        except Exception as e:
            raise
    print(f"Skipped {skip_cnt} rows")

    df = pl.DataFrame(res)

    # write for inspection
    inspect_file = (
        RESULT_DIR 
        / "processed"
        / "compare_methods.csv"
    )
    sc.makefilepath(inspect_file, makedirs=True)
    df[group_by].write_csv(inspect_file, float_precision=2)

    # individual recognition figure
    valid_models = [
        m for m in aim.chat.MODELS.keys() if m in df["mmodel"].unique().to_list()
    ]
    num_models = len(valid_models)
    nx = 3
    ny = int(np.ceil(num_models / nx))
    fig, axes = plt.subplots(ny, nx, figsize=(10,3.5*ny))
    for i, model_name in enumerate(valid_models):
        iy, ix = np.unravel_index(i, (ny, nx))
        group = pd.DataFrame(df.filter(pl.col("mmodel") == model_name).to_dict()) # use pandas for heatmap
        ax = axes[iy, ix]

        # Draw boxplot (distribution)
        sns.heatmap(
            data=group.groupby(['mmethod1', 'mmethod2'])['score'].mean().reset_index().pivot(index='mmethod2', columns='mmethod1', values='score'),
            ax=ax,
            vmin=0,
            vmax=100,
            annot=True,
            cmap=sns.diverging_palette(145, 300, s=60, as_cmap=True)
        )  

        ax.set_title(model_name)

    for ax in axes.flatten():
        ax.set_xlabel("Migration Method 1")
        ax.set_ylabel("Migration Method 2")

    plt.tight_layout()
    if suffix is None:
        suffix = ""
    fig.savefig(project.paths.figures / f"pairwise_preference{suffix}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", type=int, default=1, help="Verbosity level")
    ARGS = parser.parse_args()

    analyze_compare_methods(dataset_filter=["compare_methods"], suffix="_methods")