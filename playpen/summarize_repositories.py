"""
Summarize the repositories we are considering
NB: This method will only not capture files that are deleted
"""

import os
import fnmatch
import project
import sciris as sc
import numpy as np
import tiktoken
import aimigrate as aim
import matplotlib.pyplot as plt
import seaborn as sns
import polars as pl
from tqdm import tqdm
from datetime import datetime
from collections import defaultdict

def check_file(current_file, include=[], exclude=[]):
    if include and not any(fnmatch.fnmatch(current_file, pattern) for pattern in include):
        return 0
    elif exclude and any(fnmatch.fnmatch(current_file, pattern) for pattern in exclude):
        return 0
    else:
        return 1
    
def count_tokens():
    repos = [
        'starsim',
        'Parcels',
        'langchain'
    ]

    include = ['*.py']
    exclude = ['setup.py', 'docs/*', 'tests/*']

    verbose = 0
    patience = 0
    encoder = tiktoken.encoding_for_model('gpt-4o')

    # loop over the respositories
    res = {}
    for repo_name in repos:
        print(f"Analyzing {repo_name}")
        repo = project.paths.submodules / repo_name
        res_ = defaultdict(list)
        with aim.utils.TemporaryDirectoryChange(repo):
            tags = sc.runcommand("git tag").split()
            tag_time = [datetime.strptime(sc.runcommand(f'git log -1 --format=%ai {tag.strip()}').strip() , "%Y-%m-%d %H:%M:%S %z") for tag in tags]
            tags = [tags[ind] for ind in np.argsort(tag_time)]
            tag_time = [tag_time[ind] for ind in np.argsort(tag_time)]
            # filter for 
            if verbose:
                print(f"Tags for {repo}: {tags}")
            for i in tqdm(range(0, len(tags)-1)):
                tag = tags[i].strip()
                next_tag = tags[i+1].strip()
                sc.runcommand(f"git checkout {next_tag}")
                changed_files = sc.runcommand(f"git diff --name-only  {tag} {next_tag}").split()
                library_files = aim.files.get_python_files(repo, gitignore=True)
                if verbose:
                    print(f"Comparing {tag} to {next_tag}")
                diff_str = ''
                file_str = ''
                file_names = []
                for current_file in library_files:
                    if check_file(current_file, include, exclude):
                        file_names.append(current_file)
                        if current_file.as_posix() in changed_files:
                            diff_str += str(sc.runcommand(f"git diff {'--patience ' if patience else ''}{tag} {next_tag} -- {current_file}"))
                        with open(current_file, 'rb') as f:
                            file_str += str(f.read()) + '\n'
                try:
                    diff_tokens = len(encoder.encode(diff_str))
                    repo_tokens = len(encoder.encode(file_str))
                    res_['tag'].append(tag)
                    res_['next_tag'].append(next_tag)
                    res_['meta-tag'].append(f'{tag} to {next_tag}')
                    res_['diff_tokens'].append(diff_tokens)
                    res_['repo_tokens'].append(repo_tokens)
                    res_['date'].append(tag_time[i+1].strftime("%Y-%m-%d"))
                except ValueError:
                    continue
                except Exception as e:
                    raise e
            # return repo to original state
            sc.runcommand("git switch -")
        res[repo_name] = res_

    print('saving results')
    project.write_json('repository_summaries.json', res)

def plot_tokens():
    import pyfcf
    pyfcf.setup_matplotlib(font_size=10)

    data = project.read_json('repository_summaries.json')
    sns.set_style('ticks')
    
    nx = 3
    fc = pyfcf.FigConfig(nx=nx, ny=1, xs=8.5, ys=3.5, 
                         xm=[0.64]+2*[0.5]+[0.2], ym=[0.8, 0.3])                        
    plt.figure(figsize=(fc.xs, fc.ys))
    for i, (repo, res) in enumerate(data.items()):
        ax = plt.axes(fc.get_rect(i,0))
        df = pl.DataFrame(res)
        df = df.with_columns(pl.col('date').cast(pl.Date).alias('datetime'))
        ax.plot(df['datetime'], df['diff_tokens'] / 1e6, label='diff')
        ax.plot(df['datetime'], df['repo_tokens'] / 1e6, label='repository')
        print('repo:', len(df['datetime']))
        # rotate x tick labels for better readability
        plt.xticks(rotation=45)
    
        if i == 0:
            ax.set_ylabel('Tokens (millions)')
        if i == nx-1:
            ax.legend(frameon=False)
        ax.set_title(repo)
        ax.set_ylim(0, None)        

    plt.savefig('repository_summaries.png')

if __name__ == '__main__':
    os.chdir(sc.thisdir())
    # count_tokens() # $$
    plot_tokens()
    print('done')
