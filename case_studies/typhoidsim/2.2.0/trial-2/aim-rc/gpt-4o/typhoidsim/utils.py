
"""
General utilities
"""
import os
import re
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import numba as nb

# Specify all externally visible functions this file defines
__all__ = ['get_data_home', 'load_dataset', 'get_dataset_names']
__all__ += ['get_attr_vals']
__all__ += ['digitize_ages_1yr']
__all__ += ['test_cpu_performance']
__all__ += ['generate_unique_filename', 'to_df', 'promotetoiterable', 'generate_age_bin_labels']

# Configuration defaults
max_age = 100
data_home_default = os.path.join(os.path.dirname(__file__), 'data')


@nb.jit((nb.float64[:],), cache=True, nopython=True)
def digitize_ages_1yr(ages):
    """
    This function returns the indices of the 1-year age bins in the range
    (0, max_age). The bin index is used as an integer representation
    of the agent's age.
    """
    age_cutoffs = np.arange(0, max_age)
    return np.digitize(ages, age_cutoffs) - 1


@nb.jit(cache=True, nopython=True)
def digitize_ages(ages, age_group_lb):
    """
    This function returns the 0-based indices of the age bins passed in age_group_lb
    """
    return np.digitize(ages, age_group_lb) - 1


def get_attr_vals(sim, attr_path, attr_name):
    """Get values of the attribute in attr_path"""
    attr = sim
    for attr_link in attr_path:
        attr = getattr(attr, attr_link)
    target_attr = attr_name
    vals = getattr(attr, target_attr)
    return vals


def get_data_home(data_home=None):
    """
    Return a path to the directory for default datasets.
    This function is needed by `load_dataset()`, and avoids the
    problem of using relative paths.
    """
    if data_home is None:
        data_home = data_home_default
    data_home = os.path.expanduser(data_home)
    if not os.path.exists(data_home):
        os.makedirs(data_home)
    return data_home


def get_dataset_names(data_home=None):
    """
    Provides a list of available datasets in data_home
    """
    data_home = get_data_home(data_home)
    dataset_names = os.listdir(data_home)
    dataset_names = list(filter(None, dataset_names))

    pattern = r'.*\.csv$'
    csv_files = [name for name in dataset_names if re.match(pattern, name)]

    output = f"Available datasets in {data_home}:\n"
    for name in csv_files:
        namestr = sc.colorize(f'  {name}\n', fg='yellow', output=True)
        output += f"{namestr}"
    print(output)
    return


def load_dataset(ds_name, data_home=None, **kwargs):
    """
    Load default dataset from starsim data directory.
    """
    filename = f"{ds_name}.csv"
    data_home = get_data_home(data_home)
    data_path = os.path.join(data_home, filename)

    if not os.path.exists(data_path):
        get_dataset_names(data_home=data_home)
        raise ValueError(f"'{ds_name}' is not one of the existing datasets.")

    df = pd.read_csv(data_path, **kwargs)
    df = remove_empty_rows(df)

    if ds_name in ["gallstone_probs", "gallstone_prev"]:
        return process_gallstone_data(df, coi="prob" if ds_name == "gallstone_probs" else "prev")
    elif ds_name == "prepatent_dur_dist_pars":
        return df.set_index('parameter').T.to_dict()
    else:
        raise ValueError(f"Unknown dataset {ds_name}. Known datasets are 'gallstone_probs', 'gallstone_prev', and 'prepatent_dur_dist_pars'")


def remove_empty_rows(df):
    # Check for empty rows -- a rather common problem with csv files
    if df.iloc[-1].isnull().all():
        df = df.iloc[:-1]
    return df


def process_gallstone_data(df, coi="prob"):
    """
    Processes gallstone data from csv files.
    """
    complete_df = pd.DataFrame({
        'age': np.concatenate(
            [np.arange(lo, hi if pd.notnull(hi) else max_age) for lo, hi
             in df[['age_lo', 'age_hi']].values]),
        coi: np.repeat(df[coi].values,
                          df['age_hi'].fillna(max_age).sub(
                              df['age_lo']).astype(int)),
        'sex': np.repeat(df['sex'].values,
                         df['age_hi'].fillna(max_age).sub(
                             df['age_lo']).astype(int))
    })

    arr = complete_df.pivot(index='age',
                            columns='sex',
                            values=coi).fillna(0).to_numpy()
    return arr


def test_cpu_performance():
    """ Normalize performance across CPUs """
    t_bls = []
    bl_repeats = 50
    n_outer = 10
    n_inner = 1e6
    for r in range(bl_repeats):
        t0 = sc.tic()
        for i in range(n_outer):
            a = np.random.random(int(n_inner))
            b = np.random.random(int(n_inner))
            a * b
        t_bl = sc.toc(t0, output=True)
        t_bls.append(t_bl)
    t_bl = min(t_bls)
    return t_bl  # baseline performance in seconds


def generate_age_bin_labels(age_bins, inclusive_range=False):
    """
    Generates consistent age bin labels.
    """
    offset = 1 if inclusive_range else 0
    age_bin_labels = [f"{age_bins[i]:.0f}-{age_bins[i + 1] - offset:.0f}" for i in range(len(age_bins) - 1)]
    return age_bin_labels if len(age_bin_labels) > 1 else age_bin_labels[0]


def generate_unique_filename(root_str="starsim"):
    """
    Generate a unique filename -- useful when running lots of simulations, in a
    distributed manner
    """
    now = sc.now(dateformat="%Y-%m-%d_%H-%M-%s")
    u_id = sc.uuid(which="hex")  # Creates a length-6 hex string
    filename = f"{root_str}_{now}{u_id}"
    return filename


def to_df(sim, sep='_'):
    """
    Export results as a Pandas dataframe.
    """
    if not sim.results_ready:  # pragma: no cover
        raise RuntimeError('Please run the sim before exporting the results')

    flat = sim.results.flatten(sep=sep)
    for arr in list(flat.keys()):  # Use list to avoid runtime error due to dict size change
        if len(flat[arr].shape) > 1 or arr.startswith("monitor"):
            del flat[arr]
    df = sc.dataframe.from_dict(flat)
    return df


def promotetoiterable(axs):
    if isinstance(axs, np.ndarray):
        axs = axs.flatten()
    if not sc.isiterable(axs):
        axs = [axs]
    return axs
