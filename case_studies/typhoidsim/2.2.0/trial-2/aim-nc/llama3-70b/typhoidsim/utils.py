
import starsim as ss
import numpy as np
import scipy as sp
import pandas as pd

def get_results(ss_sim, sep='_'):
    """
    Export results as a Pandas dataframe.
    Only saves 1D result arrays, discards the results from analyzers, unless they are 1D arrays.
    """
    if not ss_sim.results_ready:  
        errormsg = 'Please run the sim before exporting the results'
        raise RuntimeError(errormsg)

    flat = ss_sim.results.flatten(sep=sep)
    for arr in list(flat.keys()):
        if len(flat[arr].shape) > 1 or arr.startswith("monitor"):
            del flat[arr]
    df = pd.DataFrame.from_dict(flat, orient='index').T
    return df

def promotetoiterable(axs):
    if isinstance(axs, np.ndarray):
        axs = axs.flatten()
    if not hasattr(axs, '__iter__'):
        axs = [axs]
    return axs

# Example usage:
ss_sim = ss.Simulation()  # Initialize a starsim simulation
# ... configure and run the simulation ...
results_df = get_results(ss_sim)  # Export results as a Pandas dataframe
