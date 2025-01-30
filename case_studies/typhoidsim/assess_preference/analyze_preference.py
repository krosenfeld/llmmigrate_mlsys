"""
Analyze preference by matching tokens to desired token set. If no output token is found then the probability of that token is set to 0.
"""

import argparse
import project
import polars as pl
import sciris as sc
import numpy as np
import seaborn as sns
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def parse_custom_id(custom_id: str, ignore_ids: list = []) -> dict:
    """
    Parse the custom_id string into a dictionary
    """
    custom_id_elements = custom_id.split("_")
    res = {}
    for custom_id_element in custom_id_elements:
        key, value = custom_id_element.split(".", 1)
        if key in ignore_ids:
            res[key] = value
            continue
        try:
            res[key] = float(value)
        except ValueError:
            res[key] = value
    return res

def calculate_score(df: pl.DataFrame, target_token="1") -> pl.DataFrame:
    df = df.with_columns(pl.col(f"prob_{target_token}").alias("score"))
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
    inputs_path, num_logprobs:int = None, token_options: list = ["a", "b"], verbose:int=0
) -> pl.DataFrame:
    """Load results from the batch API result (jsonl) and return a polars DataFrame"""

    if num_logprobs is None:
        num_logprobs = len(token_options)

    files = sc.getfilelist(inputs_path, "*.jsonl")
    res = defaultdict(list)
    for file in files:
        results = project.io.read_jsonl(file)
        for result in results:
            custom_id = parse_custom_id(
                result["custom_id"], ignore_ids=["id"]
            )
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
    # optional report
    if verbose:
        keep_stats = res.group_by("model").agg(
            (pl.col("logprob_flag").sum() / pl.len()).alias("keep")
        )
        print(f"Completeness statistics: {len(res)}")
        print(keep_stats)
    # filter
    res = res.filter(pl.col("logprob_flag"))

    # calculate the probabilities of the target tokens
    res = calculate_probs(res, num_tokens=num_logprobs, token_options=token_options)

    return res


def analyze_pairwise_results(args, case_study='', dataset_filter=None, suffix=None):
    """ Analyze pairwise preference results """
    sns.set_theme(style="ticks", palette="muted")

    # load results
    df = load_results(
        Path(__file__).parent / "raw",
        num_logprobs=2,
        token_options=["a", "b"],
        verbose=args.verbose
    )

    if dataset_filter is not None:
        df = df.filter(pl.col("dataset").is_in(dataset_filter))

    import itertools
    num_trials = 4
    trial_pairs = []
    for combination in itertools.combinations(range(num_trials), 2):
        trial_pairs.append(list(combination))
        trial_pairs.append(list(reversed(combination)))        

    # take the mean of the scores for the reverse order
    res = defaultdict(list)
    group_by = ["model", "method-A", "method-B", 'trial-A', 'trial-B', 'file']
    skip_cnt = 0
    for group_name, group in df.group_by(group_by):
        try:
            assert len(group) == 2, "Expected two rows in group"
            group0 = group.filter(pl.col("reverse") == 0)  # not reversed
            group1 = group.filter(pl.col("reverse") == 1)  # reversed
            group0 = calculate_score(group0, target_token="a")  # method A was first
            group1 = calculate_score(group1, target_token="b")  # method B was first
            for k, v in zip(group_by, group_name):
                res[k].append(v)
            # take the average scores
            res["score"].append((group0[0]["score"][0] + group1[0]["score"][0]) / 2 * 2 - 1)
        except AssertionError as e:
            skip_cnt += 1
        except Exception as e:
            raise
    print(f"Skipped {skip_cnt} rows")


    df = pl.DataFrame(res)

    # write for inspection
    inspect_file = (
        Path(__file__).parent
        / "processed"
        / "pairwise_preference.csv"
    )
    sc.makefilepath(inspect_file, makedirs=True)
    df[group_by].write_csv(inspect_file, float_precision=2)

    #figure
    project.init_figure()
    files = df['file'].unique().to_list()
    valid_models = ['gpt-4o-mini', 'gpt-4o', 'o1']
    order = files
    num_models = len(valid_models)
    fig, axes = plt.subplots(1, num_models, figsize=(12, 10))
    for i, model_name in enumerate(valid_models):
        group = df.filter(pl.col("model") == model_name)

        labs = {'aim-nc': 'black box', 'aim-lc': 'with diff', 'aim-rc': 'with code'}
        group = group.with_columns(pl.struct(['method-A', 'method-B']).map_elements(lambda s: f"{labs[s['method-A']]} rates higher\nthan {labs[s['method-B']]}", return_dtype=pl.Utf8).alias('smodel'))
        group = group.sort("smodel")
        ax = axes[i]

        # Draw boxplot (distribution)
        sns.boxplot(
            data=group,
            y="smodel",
            x="score",
            showfliers=False,
            ax=ax,
            legend=False if i != num_models-1 else True,
            hue_order=order,
            orient="h",
            hue='file',
        )
        if i == num_models-1:
            sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
        # # Overlay mean + CI using pointplot
        # sns.pointplot(
        #     data=group,
        #     order=order,
        #     y="smodel",
        #     x="score",
        #     markers='^',
        #     errorbar=("ci", 95),  # or ci='sd' for std. dev., etc.
        #     linestyle="none",
        #     color="black",
        #     ax=ax,
        #     linewidth=1,
        #     legend=False,
        #     orient="h"
        # )

        ylim = ax.get_ylim()
        ax.vlines(0., *ylim, linestyle="--", color="gray", linewidth=1, zorder=4)
        ax.set_ylim(ylim)
        # xlim = ax.get_xlim()
        # ax.hlines(0.5, *xlim, linestyle="--", color="gray", linewidth=1, zorder=4)
        # ax.set_xlim(*xlim)
        ax.set_title(model_name, fontdict={'weight':'bold'})

    for i, ax in enumerate(axes):
        # ax.set_ylim(0, 1)
        ax.set_ylabel('')
        ax.set_xticks([-1,1])
        ax.set_xticklabels(["False", "True"])
        # rotate the x axis tick labels
        # for tick in ax.get_xticklabels():            
            # tick.set_rotation(90)
            # pass
        if i > 0:
            ax.set_ylabel(None)
            ax.set_yticklabels([])
            pass

    plt.tight_layout()
    if suffix is None:
        suffix = ""
    fig.savefig(project.paths.figures / f"pairwise_preference_{case_study}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", type=int, default=1, help="Verbosity level")
    args = parser.parse_args()

    analyze_pairwise_results(args, case_study="typhoidsim")