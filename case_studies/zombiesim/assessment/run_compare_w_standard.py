"""
In this assessment we compare with a standard (e.g., the human solution) to determine how close the code snippets are to the desired solution.
"""
import os
import toml
import argparse
import sciris as sc
import project
from collections import defaultdict
from pathlib import Path
from openai import OpenAI

os.chdir(Path(__file__).parent)

RESULT_DIR = Path(__file__).resolve().parent / "compare_w_standard"

def create_batch_file(model, case_study_dir, standard_method, versions):

    with open(case_study_dir / 'migrate' / 'migrate.toml', 'r') as f:
        config = toml.load(f)['config']

    # get the file list of migrated files
    files = config['files']

    # models used for migration
    migration_models = config['models']

    # get the list of directories in "case_study_dir / versions['to']"
    migration_methods = [d.name for d in (case_study_dir / versions['to']).iterdir() if d.is_dir()]
    migration_methods.remove(standard_method)

    requests = defaultdict(list)
    # loop over the files to migrate
    for file in files:
        project.logger(file, color='blue')
        diff_standard = project.Diff(case_study_dir / versions['from'] / file, case_study_dir / versions['to'] / standard_method / file)
        # loop through the list of diffs in the standard solution per file
        for element in diff_standard.diff_list:
            flag = project.ai.assess_diff(element['diff'])
            if not flag:
                project.logger(element['diff'], color='red')
                continue
            else:
                project.logger(element['diff'], color='green')

            # first, for each method, compare the models
            for migration_method in migration_methods:
                # migration model 1 loop
                for i in range(len(migration_models)):
                    migration_model_1 = migration_models[i]
                    diff_1 = project.Diff(case_study_dir / versions['from'] / file, case_study_dir / versions['to'] / migration_method / migration_model_1 / file)            
                    # migration model 2 loop
                    for j in range(i+1, len(migration_models)):
                        migration_model_2 = migration_models[j]
                        diff_2 = project.Diff(case_study_dir / versions['from'] / file, case_study_dir / versions['to'] / migration_method / migration_model_2 / file)            
                        diff1 = diff_1.get_diffs_by_lines(element['lines'])
                        diff2 = diff_2.get_diffs_by_lines(element['lines'])
                        for reverse in [0, 1]:
                            custom_id = f"amodel.{model}_mmethod.{migration_method}_mmodel1.{migration_model_1}_mmodel2.{migration_model_2}_reverse.{reverse}_file.{file}_id.{element['id']}"
                            messages = project.ai.get_compare_prompt(element['diff'], diff1, diff2, reverse=reverse)
                            body = {
                                "model": project.ai.MODELS[model].rsplit(":")[1],
                                "messages": messages,
                                "temperature": 0.0,
                                "max_tokens": 10,
                                "logprobs": True,
                                "top_logprobs": 2,
                            }    
                            requests['compare_models'].append(
                                {
                                    "custom_id": custom_id,
                                    "method": "POST",
                                    "url": "/v1/chat/completions",
                                    "body": body,
                                }
                            )

            # second, for each model compare the methods
            for migration_model in migration_models:
                # migration method 1 loop
                for i in range(len(migration_methods)):
                    migration_method_1 = migration_methods[i]
                    # migration method 2 loop
                    for j in range(i+1, len(migration_methods)):
                        migration_method_2 = migration_methods[j]
                        diff_1 = project.Diff(case_study_dir / versions['from'] / file, case_study_dir / versions['to'] / migration_method_1 / migration_model / file)            
                        diff_2 = project.Diff(case_study_dir / versions['from'] / file, case_study_dir / versions['to'] / migration_method_2 / migration_model / file)            
                        # loop through the list of diffs in the standard solution per file
                        diff1 = diff_1.get_diffs_by_lines(element['lines'])
                        diff2 = diff_2.get_diffs_by_lines(element['lines'])
                        for reverse in [0, 1]:
                            custom_id = f"amodel.{model}_mmodel.{migration_model}_mmethod1.{migration_method_1}_mmethod2.{migration_method_2}_reverse.{reverse}_file.{file}_id.{element['id']}"
                            messages = project.ai.get_compare_prompt(element['diff'], diff1, diff2, reverse=reverse)
                            body = {
                                "model": project.ai.MODELS[model].rsplit(":")[1],
                                "messages": messages,
                                "temperature": 0.0,
                                "max_tokens": 10,
                                "logprobs": True,
                                "top_logprobs": 2,
                            }    
                            requests['compare_methods'].append(
                                {
                                    "custom_id": custom_id,
                                    "method": "POST",
                                    "url": "/v1/chat/completions",
                                    "body": body,
                                }
                            )

    batch_files = []
    for k,v in requests.items():
        batch_files.append(RESULT_DIR / "batch_files" / f"{k}_{model}.jsonl")
        project.io.write_jsonl(batch_files[-1], v)
        project.logger(f"Wrote {len(v)} requests to {batch_files[-1]}", color='yellow')

    return batch_files

def launch_batch_files(batch_files, client):

    # if not given a list of files, fetch all .jsonl from the batch_files directory
    if batch_files is None:
        batch_files = [
            Path(f) for f in sc.getfilelist(RESULT_DIR / "batch_files", "*.jsonl")
        ]

    batch_ids = []
    for batch_file in batch_files:
        stem = batch_file.stem

        batch_input_file = client.files.create(
            file=open(batch_file, "rb"), purpose="batch"
        )

        batch_input_file_id = batch_input_file.id

        bo = client.batches.create(
            input_file_id=batch_input_file_id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={
                "file_name": f"{stem}.jsonl",
                "description": f"Experiment {stem.split('_')[0]} using model {stem.split('_')[1]}",
            },
        )
        batch_ids.append(bo.id)

    # save the batch_ids to a file
    sc.savetext(RESULT_DIR / "batch_files" / "batch_ids.txt", "\n".join(batch_ids))

def fetch_batch_files(client):
    with open(RESULT_DIR / "batch_files" / "batch_ids.txt", "r") as f:
        batch_ids = f.readlines()

    for batch_id in batch_ids:
        batch_id = batch_id.strip()
        batch_job = client.batches.retrieve(batch_id)
        if batch_job.status == "completed":
            result = client.files.content(batch_job.output_file_id).content
            output_file = RESULT_DIR / "raw" / batch_job.metadata["file_name"]
            sc.makefilepath(filename=output_file, makedirs=True)
            with open(output_file, "wb") as f:
                f.write(result)
        else:
            project.logger(f"skipping {batch_id} because status is {batch_job.status}", color='red')

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default='gpt-4o', help="The model to use for assessment")
    parser.add_argument("--standard", default='mig-human', help="The standard method to compare")
    parser.add_argument("--launch", default=0, type=int, help="Launch the batch files")
    parser.add_argument("--fetch", default=1, type=int, help="Fetch the batch results")

    args = parser.parse_args()

    # project structure:
    # the directory for the case study
    case_study_dir = Path(__file__).parents[1]
    # standard to compare
    standard_method = args.standard
    # version info
    versions = {'from': '0.5.3', 'to': '2.1.1'}
    # create a dict with the project structure
    project_dict = {
        'case_study_dir': case_study_dir,
        'standard_method': standard_method,
        'versions': versions
    }
    
    client = OpenAI()

    if args.launch:
        # step 1: create the batch files
        project.logger("creating batch files", color='yellow')
        batch_files = create_batch_file(args.model, **project_dict)

        # step 2: launch the batch files
        project.logger("launching batch", color='yellow')
        launch_batch_files(batch_files, client)

    if args.fetch:
        # step 3: fetch the batch files
        project.logger("fetching batch files", color='yellow')
        fetch_batch_files(client)