
# FILENAME: starsim/environments.py
"""Define environmental modules compatible with the starsim library."""

import numpy as np
import sciris as sc
import starsim as ss
from starsim.distributions import Dist


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Define an environmental pool handling colony-forming units (CFUs) levels.

    This module manages the concentration of CFUs in the environment, accounting for
    decay over time and shedding from infectious individuals.

    Args:
        name (str): Name for the environmental pool module (default 'EnvironmentalPool').
        pars (dict): Parameters for the environmental pool.
            - init_cfu (float): Initial concentration of CFUs (default 0.0).
            - decay_rate (float): Decay rate of CFUs per year (default 0.3).
            - volume (float): Volume of the environment (default 1.0).
            - acceptable_level (float): Acceptable CFU concentration level (default 600.0).
            - shedding_rate (float): Shedding rate from infectious individuals per day (default 1.0).
        metadata (dict): Metadata for the environmental pool (optional).
        kwargs (dict): Additional keyword arguments passed to ss.Demographics (optional).

    **Example**::

        import starsim as ss

        # Define transmission parameters
        transmission_pars = ss.Pars(
            rel_trans=1e-3,
            shedding_rate=1.0,
            env2ppl_exposure_rate=ss.poisson(lam=2.0)
        )

        # Initialize the EnvironmentalPool
        env_pool = ss.EnvironmentalPool(
            pars=dict(
                init_cfu=100.0,
                decay_rate=0.3,
                volume=1.0,
                acceptable_level=600.0,
                shedding_rate=1.0
            )
        )

        # Add to the simulation
        sim = ss.Sim(
            diseases='sir',
            networks='random',
            environments=env_pool
        ).run()

        # Plot results
        sim.plot()
    """

    def __init__(self, name='EnvironmentalPool', pars=None, metadata=None, **kwargs):
        super().__init__(name=name)

        # Define parameters with defaults
        self.define_pars(
            init_cfu=0.0,  # Initial CFU concentration
            decay_rate=0.3,  # Decay rate (fraction per year)
            volume=1.0,  # Volume of the environment
            acceptable_level=600.0,  # Acceptable CFU concentration level
            shedding_rate=1.0,  # Shedding rate per day
        )
        self.update_pars(pars, **kwargs)

        # Define states: Current concentration and a buffer for previous concentrations
        self.define_states(
            ss.FloatArr('cfu_conc', label='Current CFU Concentration'),
            ss.FloatArr('cfu_conc_buffer', label='CFU Concentration Buffer'),
        )

        # Buffer settings
        self.buffer_isteps = 2  # Number of timesteps to buffer

        return

    def init_results(self):
        """Initialize result arrays for the environmental pool."""
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU Concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current Number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """Initialize the environmental pool with simulation context."""
        super().init_pre(sim)
        self.init_env_pool(sim)
        return

    def init_env_pool(self, sim):
        """Initialize the environmental pool with the initial CFU concentration."""
        # Initialize the buffer with the initial CFU concentration
        self.cfu_conc_buffer[:] = self.pars.init_cfu

        # Initialize the current CFU concentration at the starting timestep
        self.cfu_conc[sim.ti] = self.pars.init_cfu
        return

    def get_total_infectious(self):
        """Retrieve the total number of infectious individuals across all diseases."""
        total_infected = 0
        for disease in self.sim.diseases.values():
            if isinstance(disease, ss.Infection):
                total_infected += disease.infected.sum()
        return total_infected

    def update(self):
        """Update the environmental pool each timestep, accounting for decay and shedding."""
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert decay rate from per year to per timestep
        effective_decay = p.decay_rate * sim.t.dt_year  # Decay per timestep

        # Retrieve previous CFU concentration from buffer
        buffer_index = ti % self.buffer_isteps
        prev_cfu = self.cfu_conc_buffer[buffer_index]

        # Calculate decayed CFU
        decayed_cfu = prev_cfu * np.exp(-effective_decay)

        # Calculate shedding from infectious individuals
        shedding = p.shedding_rate * self.get_total_infectious() * sim.t.dt  # CFUs shed this timestep

        # Update concentration
        new_cfu = decayed_cfu + shedding
        self.cfu_conc[ti] = new_cfu

        # Update buffer
        self.cfu_conc_buffer[buffer_index] = new_cfu

        return

    def update_results(self):
        """Update the results for the current timestep."""
        # Assign the current concentration to the results
        self.results['cfu_conc'][self.ti] = self.cfu_conc[self.ti]
        
        # Calculate the number of CFUs based on volume
        self.results['cfu_num'][self.ti] = self.cfu_conc[self.ti] * self.pars.volume
        return
