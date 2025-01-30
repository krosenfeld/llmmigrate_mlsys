"""
Define environments for environmental transmission.
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    A simple module representing an environmental reservoir of pathogens.
    The concentration of colony-forming units (CFUs) undergoes exponential decay,
    and changes upon new shedding events.

    By default, the simulation time unit is "year"; if decay_rate is specified as a
    daily rate, it is converted to a yearly rate by multiplying by 365. Additional
    functionalities such as environmental monitoring can be incorporated.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool module.

        Args:
            pars (dict): Dictionary of parameters:
                - init_cfu (float): Initial CFU concentration for the environment.
                - decay_rate (float): Daily exponential decay rate fraction (1/day).
                - volume (float): Volume of the environmental reservoir (units user-defined).
                - acceptable_level (float): CFU/volume threshold not currently used.
                - rel_trans (float): Relative transmission via environment route.
                - shedding_rate (float): Rate at which infected individuals shed CFUs into environment (per day).
                - env2ppl_exposure_rate (Dist): Distribution for daily environmental exposure events.
            metadata (any): Not used in this module, present for signature compatibility.
            kwargs (dict): Additional keyword arguments passed to update the parameters.
        """
        super().__init__()  # Initialize as a Demographics module

        # Define module-specific parameters
        self.define_pars(
            init_cfu=0.0,       # Initial level of CFUs in the environment
            decay_rate=0.3,     # Daily fraction of CFUs that decay
            volume=1.0,         # Environmental pool volume (unitless or user-defined)
            acceptable_level=600.0,  # CFU/volume threshold (not currently used)
            rel_trans=1e-3,     # Relative environmental transmission multiplier
            shedding_rate=1.0,  # Rate at which infected people shed CFUs (per day)
            env2ppl_exposure_rate=ss.poisson(2.0),  # Poisson rate for daily environmental exposures
        )
        self.update_pars(pars, **kwargs)

        # An internal buffer for storing CFU concentration over a small history window
        self.buffer_isteps = 2
        self.cfu_conc_buffer = None
        return

    def init_results(self):
        """
        Initialize results arrays for logging CFU concentration and absolute count.
        """
        super().init_results()
        # Define the results we want to track
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Environmental CFU concentration'),
            ss.Result('cfu_num',  dtype=float, scale=False, label='Total CFUs in environment'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize time-dependent state variables prior to the simulation starting.
        """
        super().init_pre(sim)
        # Create a short buffer for CFU concentration
        self.cfu_conc_buffer = np.full(self.buffer_isteps, self.pars.init_cfu, dtype=float)
        # Record the initial concentration in the results
        self.results.cfu_conc[sim.ti] = self.pars.init_cfu
        self.results.cfu_num[sim.ti]  = self.pars.init_cfu * self.pars.volume
        return

    def step(self):
        """
        Update environmental CFU concentration each timestep according to exponential decay.
        By default, the time unit is years. If decay_rate is in 1/day, it is converted to 1/year.
        """
        sim = self.sim
        p   = self.pars

        # Convert daily decay rate to yearly if sim.t.dt is measured in years
        day2year = 1.0/365.0
        yearly_decay_rate = p.decay_rate / day2year  # E.g. 0.3 1/day -> 109.5 1/year

        # Access the previous CFU value from the cyclic buffer
        old_cfu = self.cfu_conc_buffer[sim.ti % self.buffer_isteps]

        # Apply exponential decay
        new_cfu = old_cfu * np.exp(-yearly_decay_rate * sim.t.dt)

        # Store the new value back in the buffer
        self.cfu_conc_buffer[sim.ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        At the end of each timestep, transfer the updated CFU concentration into the results arrays.
        """
        ti = self.sim.ti
        p  = self.pars

        # For results, use the environmental concentration from the previous step
        prev_cfu = self.cfu_conc_buffer[(ti - 1) % self.buffer_isteps]
        self.results.cfu_conc[ti] = prev_cfu
        self.results.cfu_num[ti]  = prev_cfu * p.volume
        return