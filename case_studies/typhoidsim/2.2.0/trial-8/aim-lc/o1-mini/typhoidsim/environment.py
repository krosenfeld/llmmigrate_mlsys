
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    """
    Environmental transmission pool responsible for tracking colony-forming units (CFUs) in the environment.

    Args:
        pars (dict/Pars, optional): Parameters for the EnvironmentalPool, including:
            - init_cfu (float): Initial level of CFUs in the environment.
            - decay_rate (float): Decay rate of CFUs per day. CFUs decay as cfu_conc * exp(-decay_rate * dt).
            - volume (float): Volume of the environmental pool (e.g., liters or milliliters).
            - acceptable_level (float): CFU/volume threshold (not used currently).
            - transmission (Pars): Transmission parameters:
                - rel_trans (float): Relative transmission rate for environmental exposure.
                - shedding_rate (float): Rate at which infectious individuals shed CFUs into the environment (per day).
                - env2ppl_exposure_rate (Dist): Distribution determining daily exposures from the environment.
        name (str, optional): Name of the module.
        label (str, optional): Human-readable label for the module.
        metadata (dict, optional): Additional metadata (unused in current implementation).
        **kwargs: Additional keyword arguments passed to `define_pars`.
    
    Example:
        