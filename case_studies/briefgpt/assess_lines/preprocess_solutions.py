"""
Preprocess the solutions to remove changes in comments. User should also
check the results to make sure that the changes are related to changes in Starsim.
"""

import os
import toml
import argparse
from pathlib import Path
import project
import sciris as sc
from tqdm import tqdm

os.chdir(sc.thisdir())
root_dir = Path(__file__).parents[1]


def main():
    # load config
    config = toml.load(root_dir / "migrate_choice" / "migrate.toml")["config"]

    # list of files
    files = config["files"]

    filter = True
    for file in files:
        # create reference diff
        ref_diff = project.Diff(
            root_dir / "0.0.169" / file,
            root_dir / "0.3.14.choice" / "mig-human" / Path(file).name,
        )

        filtered_diff_list = []
        # this uses gpt-4o to make sure that the change is not just a formatting change
        for e in tqdm(ref_diff.diff_list):
            if filter and (project.ai.assess_diff(e["diff"], model="gpt-4o") == 1):
                filtered_diff_list.append(e)

        if len(filtered_diff_list) > 0:
            print(
                f"Filtered {len(ref_diff.diff_list)} down to {len(filtered_diff_list)}"
            )
            ref_diff.diff_list = filtered_diff_list

        project.write_jsonl(
            root_dir
            / "assess_lines"
            / "data"
            / f"ref_filtered_{Path(file).name.split('.')[0]}.jsonl",
            ref_diff.diff_list,
        )

    # check results
    for file in files:
        project.logger("********************************", color="red")
        diff_list = project.read_jsonl(
            root_dir
            / "assess_lines"
            / "data"
            / f"ref_filtered_{Path(file).name.split('.')[0]}.jsonl"
        )
        for i, diff in enumerate(diff_list):
            project.logger(f"{file}/{i}", color="yellow")
            project.logger(diff["diff"], color="green")
            project.logger("---------------------")
        input("Press enter to continue...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", type=int, default=1, help="Filter the diffs")
    args = parser.parse_args()
    if args.filter:
        main()
