"""
Define an environmental pool module for Starsim
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']

# Define a conversion from days to years, matching the logic from the original code
DAY_TO_YEAR = 1.0/365.0

class EnvironmentalPool(ss.Demographics):
    """
    A simple example of an environmental pool for storing and decaying
    colony-forming units (CFUs), refactored for Starsim.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize parameters and placeholders.
        
        Args:
            pars (dict): A dictionary of parameters; see define_pars() for defaults
            metadata (dict): Unused here, included for consistency
            kwargs (dict): Additional keyword arguments
        """
        super().__init__()
        # Define parameters
        self.define_pars(
            init_cfu=0.0,             # Initial CFU concentration in the environment
            decay_rate=0.3,           # Daily decay rate of CFUs (units: 1/day)
            volume=1.0,               # Assumed volume of the environmental pool
            acceptable_level=600.0,   # Not currently used, placeholder for future expansions
            transmission = dict(
                rel_trans=1e-3,                        # Exposure multiplier
                shedding_rate=1.0,                     # Rate (per day) at which infectious ppl shed CFUs
                env2ppl_exposure_rate=ss.poisson(lam=2.0), # Poisson param for # partial exposures per day
            ),
        )
        # Allow user overrides
        self.update_pars(pars, **kwargs)

        # A small rolling buffer to store concentration from prior timesteps
        self.buffer_isteps = 2
        self._cfu_conc = None         # Will be a time series of CFU concentration
        self._cfu_conc_buffer = None  # Will be a small rolling buffer

        return

    def init_results(self):
        """
        Create results for storing the time-varying CFU concentration and total CFUs in the environment.
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc',  dtype=float, scale=False, label='CFU concentration'),
            ss.Result('cfu_num',   dtype=float, scale=False, label='Number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize before the sim starts, including ephemeral storage of CFU states.
        """
        super().init_pre(sim)

        # Create arrays to store current and past CFU concentrations
        self._cfu_conc = np.zeros(self.t.npts, dtype=float)
        self._cfu_conc_buffer = np.full(self.buffer_isteps, fill_value=self.pars.init_cfu, dtype=float)

        # Set the initial concentration for the first timestep
        self._cfu_conc[self.ti] = self.pars.init_cfu
        return

    def step(self):
        """
        Update the environment each timestep, applying decay of CFUs.
        """
        ti = self.ti
        dt_yr = self.t.dt  # Timestep in years
        p = self.pars

        # Convert daily decay rate to an annual rate, then decay over dt_yr
        daily_decay_rate = p.decay_rate
        annual_decay_rate = daily_decay_rate / DAY_TO_YEAR
        prev_cfu = self._cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay from prior concentration
        self._cfu_conc[ti] = prev_cfu * np.exp(-annual_decay_rate * dt_yr)

        return

    def update_results(self):
        """
        Store updates for CFU concentration and total number of CFUs into the results.
        Also update the rolling buffer.
        """
        super().update_results()
        ti = self.ti

        current_cfu = self._cfu_conc[ti]   # The value we just computed in step()

        self.results.cfu_conc[ti] = current_cfu
        self.results.cfu_num[ti]  = current_cfu * self.pars.volume

        # Update the rolling buffer for subsequent timesteps
        self._cfu_conc_buffer[ti % self.buffer_isteps] = current_cfu
        return