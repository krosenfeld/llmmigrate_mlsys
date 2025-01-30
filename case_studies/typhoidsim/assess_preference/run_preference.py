import os
import re
import tokenize
import itertools
import tempfile
import subprocess
import toml
import tiktoken
import sciris as sc
import polars as pl
from io import StringIO
from pathlib import Path
from openai import OpenAI
import project


SYSTEM_PROMPT = """You are an expert software engineer and static code analyzer specializing in dependency management and API usage. Your task is to analyze three versions of a codebase:
1. Reference Version - the correct implementation
2. Version A - an alternative implementation
3. Version B - another alternative implementation
Your primary goal is to compare Version A and Version B against the Reference Version to determine which version is more faithful to the original in terms of how dependencies (imported libraries and APIs) are used."""

USER_PROMPT = """I have three versions of code:

Reference Version (the original, correct version)
- Version A (one alternative implementation)
- Version B (another alternative implementation)

I need to compare Version A and Version B to the Reference Version, specifically focusing on how external dependencies (imported libraries and APIs) are used. My goal is to determine which version is closer to the Reference Version in terms of:
- Function calls to third-party libraries
- Differences in API usage patterns (e.g., correct/incorrect usage of function arguments, methods, or classes)

Here are the three versions of the code:

Reference Version:
--------------------------------
{reference}

Version A:
--------------------------------
{file_A}

Version B:
--------------------------------
{file_B}

Answer with the version label that is closer to the reference. Answer ONLY A or B.
"""


def remove_docstrings(code: str) -> str:
    """
    Removes all docstrings from a given Python code string.
    """
    # Pattern to match triple-quoted strings (both single and double quotes)
    docstring_pattern = r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')'
    # Remove docstrings using re.sub
    cleaned_code = re.sub(docstring_pattern, "", code)
    return cleaned_code.strip()


def remove_comments_from_code(code_string):
    result = []
    tokens = tokenize.generate_tokens(StringIO(code_string).readline)

    for token_type, token_string, start, end, line in tokens:
        # Skip comments
        if token_type == tokenize.COMMENT:
            continue

        # Preserve everything else
        result.append((token_type, token_string, start, end, line))

    return tokenize.untokenize(result)


def ruff(code_string):
    with tempfile.NamedTemporaryFile(
        mode="w+", suffix=".py", delete=False
    ) as temp_file:
        temp_file.write(code_string)
        temp_file_path = temp_file.name

    result = subprocess.run(["ruff", "format", temp_file_path], capture_output=True)
    if result.stderr:
        raise subprocess.CalledProcessError(
            returncode=result.returncode, cmd=result.args, stderr=result.stderr
        )

    with open(temp_file_path, "r") as temp_file:
        formatted_code = temp_file.read()

    os.remove(temp_file_path)
    return formatted_code


def create_prompt(reference, file_A, file_B, reverse=0, assessor="gpt-4o", verbose=0):
    # remove comments and docstrings
    reference = remove_docstrings(reference)
    file_A = remove_docstrings(file_A)
    file_B = remove_docstrings(file_B)

    # remove comments
    reference = remove_comments_from_code(reference)
    file_A = remove_comments_from_code(file_A)
    file_B = remove_comments_from_code(file_B)

    # format code
    reference = ruff(reference)
    file_A = ruff(file_A)
    file_B = ruff(file_B)

    return USER_PROMPT.format(reference=reference, file_A=file_A, file_B=file_B)


def create_batch_files(
    assessor="gpt-4o", samples_per_pair=50, token_limit=200_000, verbose=0
):
    """Create batch files"""

    pl.set_random_seed(10101023)

    # directory with the migration files
    migrate_dir = Path(__file__).parents[1] / "2.2.0"

    # import the config file
    with open(Path(__file__).parents[1] / "migrate" / "migrate.toml", "r") as f:
        config = toml.load(f)["config"]

    # files to migrate in the project
    files = config["files"]

    # number of trials
    num_trials = config["num_trials"]

    # models to iterate over
    models = ["gpt-4o-mini", "gpt-4o", "o1"]

    # methods to compare
    methods = ["aim-nc", "aim-lc", "aim-rc"]

    # create a dataframe with all the possible combinations between pairing methods and trials
    # Get all combinations of length 2
    method_pairs = []
    for combination in itertools.combinations(methods, 2):
        method_pairs.append(list(combination))
    df = pl.DataFrame(method_pairs, schema=["method_A", "method_B"], orient="row")

    trial_pairs = []
    for combination in itertools.combinations(range(num_trials), 2):
        trial_pairs.append(list(combination))
        trial_pairs.append(list(reversed(combination)))
    trial_df = pl.DataFrame(trial_pairs, schema=["trial_A", "trial_B"], orient="row")
    trial_df = trial_df.sample(samples_per_pair)

    print(f"Number of combinations: {len(df)}")

    for model in models:
        project.logger(f"Creating batch files for model {model}", "green")
        batch_files = []
        res = []
        for row in df.iter_rows(named=True):
            for trial_row in trial_df.iter_rows(named=True):
                for file in files:
                    for reverse in [0, 1]:
                        # load reference
                        with open(
                            migrate_dir / "mig-human" / (Path(file).stem + ".py"), "r"
                        ) as f:
                            reference = f.read()
                        # load file_A
                        with open(
                            migrate_dir
                            / f"trial-{trial_row['trial_A']}"
                            / row["method_A"]
                            / model
                            / file,
                            "r",
                        ) as f:
                            file_A = f.read()
                        # load file_B
                        with open(
                            migrate_dir
                            / f"trial-{trial_row['trial_B']}"
                            / row["method_B"]
                            / model
                            / file,
                            "r",
                        ) as f:
                            file_B = f.read()
                        if reverse:
                            file_A, file_B = file_B, file_A
                        try:
                            prompt = create_prompt(
                                reference, file_A, file_B, assessor=assessor
                            )
                        except tokenize.TokenError:
                            project.logger(
                                f"Skipping due to tokenize error: trial-{trial_row['trial_A']}/{row['method_A']}, trial-{trial_row['trial_B']}/{row['method_B']}",
                                "red",
                            )
                            continue
                        except subprocess.CalledProcessError:
                            project.logger(
                                f"Skipping due to ruff error: trial-{trial_row['trial_A']}/{row['method_A']}, trial-{trial_row['trial_B']}/{row['method_B']}",
                                "red",
                            )
                            continue
                        except Exception as e:
                            raise e

                        if verbose:
                            try:
                                encoder = tiktoken.encoding_for_model(assessor)
                                num_tokens = len(encoder.encode(prompt))
                                print("Number of tokens:", num_tokens)
                                if num_tokens > token_limit:
                                    print("Skipping due to token limit")
                                    continue
                            except Exception as e:
                                pass

                        body = {
                            "model": project.ai.MODELS[assessor].split(':')[1],
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": prompt},
                            ],
                            "max_tokens": 10,
                            "temperature": 0.0,
                            "logprobs": True,
                            "top_logprobs": 2,
                        }
                        res.append(
                            {
                                "custom_id": f"method-A.{row['method_A']}_method-B.{row['method_B']}_trial-A.{trial_row['trial_A']}_trial-B.{trial_row['trial_B']}_reverse.{reverse}_file.{Path(file).stem}_model.{model}_module.{config['module']}",
                                "method": "POST",
                                "url": "/v1/chat/completions",
                                "body": body,
                            }
                        )
        batch_files.append(
            Path(__file__).parent / "batch_files" / f"{model}_preference.jsonl"
        )
        project.io.write_jsonl(batch_files[-1], res)
        project.logger(
            f"Batch file created: {batch_files[-1]} with {len(res)} prompts", "green"
        )


def inspect_batch_files():
    batch_files = list(Path(__file__).parent.glob("batch_files/*.jsonl"))
    encoder = tiktoken.encoding_for_model("gpt-4o")
    for batch_file in batch_files:
        print(batch_file)
        entries = project.io.read_jsonl(batch_file)
        num_tokens = 0
        for entry in entries:
            prompt = entry["body"]["messages"][1]["content"]
            num_tokens += len(encoder.encode(prompt))
        print(f"estimated cost: {1.25 * num_tokens / 1e6}")


def launch_batch_files(batch_files):
    # create the client
    client = OpenAI()

    # if not given a list of files, fetch all .jsonl from the batch_files directory
    if batch_files is None:
        batch_files = [
            Path(f)
            for f in sc.getfilelist(Path(__file__).parent / "batch_files", "*.jsonl")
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
                "description": f"Preference experiment (pairwise) using model {stem.split('_')[0]} on dataset {stem.split('_')[1]}",
            },
        )
        batch_ids.append(bo.id)

    # save the batch_ids to a file
    sc.savetext(
        Path(__file__).parent / "batch_files" / "batch_ids.txt", "\n".join(batch_ids)
    )

def fetch_batch_files():

    # create the client
    client = OpenAI()
        
    with open(Path(__file__).parent / "batch_files" / "batch_ids.txt", "r") as f:
        batch_ids = f.readlines()

    for batch_id in batch_ids:
        batch_id = batch_id.strip()
        batch_job = client.batches.retrieve(batch_id)
        if batch_job.status == "completed":
            result = client.files.content(batch_job.output_file_id).content
            output_file = Path(__file__).parent / "raw" / batch_job.metadata["file_name"]
            sc.makefilepath(filename=output_file, makedirs=True)
            with open(output_file, "wb") as f:
                f.write(result)
        else:
            project.logger(f"skipping {batch_id} because status is {batch_job.status}", 'red')

if __name__ == "__main__":
    os.chdir(Path(__file__).parent)

    # create_batch_files()
    # inspect_batch_files()
    # launch_batch_files(None)
    fetch_batch_files()
