
import numpy as np
import pandas as pd
from starsim import tyd

def generate_age_bin_labels(age_bins, inclusive_range=False):
    """Generate consistent age bin labels."""
    if inclusive_range:
        offset = 1
    else:
        offset = 0
    return [f"{age_bins[i]:.0f}-{age_bins[i + 1]-offset:.0f}" for i in range(len(age_bins)-1)]

def generate_unique_filename(root_str="typhoidsim"):
    """Generate a unique filename."""
    now = sc.now(dateformat="%Y-%m-%d_%H-%M-%s")
    u_id = sc.uuid(which="hex")  # Creates a length-6 hex string
    return f"{root_str}_{now}{u_id}"

def promotetoiterable(axs):
    """Ensure axs is an iterable."""
    if isinstance(axs, np.ndarray):
        axs = axs.flatten()
    if not sc.isiterable(axs):
        axs = [axs]
    return axs

def process_sim_results(sim, sep='_'):
    """Export results as a Pandas dataframe."""
    if not sim.results_ready:
        raise RuntimeError('Please run the sim before exporting the results')
    
    flat = sim.results.flatten(sep=sep)
    for arr in list(flat.keys()):
        if len(flat[arr].shape) > 1 or arr.startswith("monitor"):
            del flat[arr]
    return pd.DataFrame.from_dict(flat)

def test_cpu_performance():
    """Normalize performance across CPUs."""
    t_bls = []
    bl_repeats = 50
    n_outer = 10
    n_inner = int(1e6)
    for r in range(bl_repeats):
        t0 = sc.tic()
        for i in range(n_outer):
            a = np.random.random(n_inner)
            b = np.random.random(n_inner)
            a * b
        t_bl = sc.toc(t0, output=True)
        t_bls.append(t_bl)
    return min(t_bls)

# Other functions remain unchanged...
