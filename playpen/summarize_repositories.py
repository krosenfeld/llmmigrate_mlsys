"""
Summarize the repositories we are considering
NB: This method will only not capture files that are deleted
"""

import os
import fnmatch
import sciris as sc
import matplotlib.pyplot as plt
import project

repos = [
    'starsim',
    'Parcels',
    'langchain'
]

include = ['*.py']
exclude = ['setup.py', 'docs/*', 'tests/*']

recount = False


def check_file(current_file):
    if include and not any(fnmatch.fnmatch(current_file, pattern) for pattern in include):
        return 0
    elif exclude and any(fnmatch.fnmatch(current_file, pattern) for pattern in exclude):
        return 0
    else:
        return 1


def count_tokens():
    """ Count the number of tokens in each repo and diff """
    sc.heading('Recounting tokens, this may take some time ...')

    # Count-specific imports
    import numpy as np
    import tiktoken
    import aimigrate as aim
    from tqdm import tqdm

    verbose = 0
    patience = 0
    encoder = tiktoken.encoding_for_model('gpt-4o')

    # loop over the respositories
    res = {}
    for repo_name in repos:
        print(f"Analyzing {repo_name}")
        repo = project.paths.submodules / repo_name
        res_ = sc.ddict(list)
        with aim.utils.TemporaryDirectoryChange(repo):
            tags = sc.runcommand("git tag").split()
            tag_time = [sc.date(sc.runcommand(f'git log -1 --format=%ai {tag.strip()}').strip(), readformat="%Y-%m-%d %H:%M:%S %z") for tag in tags]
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
                    if check_file(current_file):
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
    return


def plot_tokens():
    """ Plot output """
    sc.options(dpi=200, font='Rosario')

    data = project.read_json('repository_summaries.json')
    titles = {
        'starsim':'Starsim',
        'Parcels':'Parcels',
        'langchain':'LangChain'
    }

    nx = len(data)
    project.init_figure()
    fig = plt.figure(figsize=(11, 4))
    f = 1e3
    for i, (repo, res) in enumerate(data.items()):
        plt.subplot(1, nx, i+1)

        # Convert data
        df = sc.dataframe(res)
        df.date = sc.date(df.date)
        title = titles[repo]
        print(f'Number of data points for {title}:', len(df.date))

        # Plot
        plt.plot(df.date, df.repo_tokens/f, 'o-', label='Size of repository', lw=3, alpha=0.5, c='slategray')
        ml, sl, bl = plt.stem(df.date, df.diff_tokens/f, label='Size of diff')
        for line in [ml, sl, bl]: # Set the color and alpha for the stem plot
            plt.setp(line, 'color', 'green', 'alpha', 0.7)

        # Jazz it up a bit more
        if i == 0:
            plt.ylabel('Tokens (thousands)')
            plt.legend(frameon=False)
        plt.title(title, fontdict={'weight':'bold'})
        plt.ylim(0)
        sc.dateformatter()
        sc.boxoff()
        sc.commaticks()

    sc.figlayout()
    sc.savefig(project.paths.figures / 'repository_summaries.png')
    return fig


if __name__ == '__main__':
    T = sc.timer()
    os.chdir(sc.thisdir())
    if recount:
        count_tokens() # $$
    plot_tokens()
    T.toc()
