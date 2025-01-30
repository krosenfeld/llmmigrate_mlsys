
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Environmental pool for tracking CFU concentrations in the environment.

    This class inherits from `ss.Demographics` and manages the level of Colony-Forming Units (CFUs) in the
    environment, decaying over time and being shed by infectious individuals.

    Args:
        pars (dict or ss.Pars): Parameters defining the environmental pool:
            - init_cfu (float): Initial level of CFUs in the environment.
            - decay_rate (float): Decay rate of the environment (fraction of CFUs that decay per day).
            - volume (float): Assumed volume of the environmental pool (units defined by user, e.g., ml).
            - acceptable_level (float): CFU/volume threshold for acceptable levels.
            - transmission (ss.Pars): Transmission parameters, including:
                - rel_trans (float): Relative transmission multiplier for environmental exposures.
                - shedding_rate (float): Rate at which infectious individuals shed CFUs to the environment (per day).
                - env2ppl_exposure_rate (ss.Dist): Distribution determining the daily number of exposures from the environment.

        metadata (dict): Metadata about the parameters (not used in this class).
        kwargs (dict): Additional parameters to override defaults.

    Example:
        pool = EnvironmentalPool(pars=dict(
            init_cfu=100,
            decay_rate=0.3,
            volume=1.0,
            acceptable_level=600,
            transmission=ss.Pars(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            )
        ))
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(name='EnvironmentalPool')  # Assign a name to the module

        # Define parameters
        self.define_pars(
            init_cfu=0.0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,           # Decay rate of environment (fraction of CFUs decayed per day)
            volume=1.0,               # Assumed volume of the environmental pool
            acceptable_level=600.0,   # CFU/volume, usually expressed in CFU/ml
            transmission=ss.Pars(     # Transmission parameters
                rel_trans=1e-3,       # Relative transmission multiplier for the environment
                shedding_rate=1.0,     # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate for daily exposures from the environment
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define states
        self.define_states(
            ss.FloatArr('cfu_conc', label='Current CFU concentration'),
            ss.FloatArr('cfu_conc_buffer', label='CFU concentration buffer', dtype=ss.dtypes.float),
        )

        # Initialize buffer properties
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        return

    def define_results(self):
        """ Initialize simulation results """
        self.define_results(
            ss.Result('cfu_conc', dtype=float, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """ Initialize with simulation information """
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool
        return

    def init_env_pool(self, sim):
        """ Initialize the environmental pool concentrations """
        self.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the buffer history
        self.cfu_conc[sim.ti] = self.pars.init_cfu     # Set initial concentration
        return

    def update(self):
        """ Update the environmental CFUs based on decay and shedding """
        sim = self.sim
        p = self.pars

        # Calculate effective decay rate per timestep
        effective_rate = p.decay_rate / tyd.day2year  # Convert decay rate to rate per timestep

        # Get previous CFU concentration from the buffer
        prev_cfu = self.cfu_conc_buffer[sim.ti % self.buffer_isteps]

        # Update current concentration with decay
        new_cfu = prev_cfu * np.exp(-effective_rate * sim.dt)

        # Add shedding from infectious individuals
        shedding = p.shedding_rate * sim.people.infectious.sum()  # Total CFUs shed this timestep
        new_cfu += shedding / p.volume  # Convert to concentration based on volume

        self.cfu_conc[sim.ti] = new_cfu

        return

    def update_results(self):
        """ Update the simulation results based on the current CFU concentrations """
        sim = self.sim
        self.results['cfu_conc'][sim.ti]  = self.cfu_conc[sim.ti-1]
        self.results['cfu_num'][sim.ti]   = int(self.cfu_conc[sim.ti-1] * self.pars.volume)
        return
