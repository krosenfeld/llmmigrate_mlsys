# FILE: environments.py
"""
Define environments for Starsim.
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']

DAY2YEAR = 365.0  # Convert from days to years, if needed


class EnvironmentalPool(ss.Demographics):
    """
    A simple example of an environmental reservoir that stores CFUs (colony-
    forming units) of a pathogen, decays at a certain rate, and can be used
    for repeated exposure/transmission to people.

    Note: this module tracks environment-level variables only. It is not
    tied to individuals like People states, but still follows the Starsim
    module structure.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Configure the environmental pool.

        Args:
            pars (dict): Dictionary of parameters defined at instantiation.
            metadata (dict): Unused here, but retained in signature for convenience.
            kwargs (dict): Passed to the parent and/or for updating parameters.
        """
        super().__init__()  # Initialize as a Demographics module

        # Define module parameters
        self.define_pars(
            init_cfu = 0.0,      # Initial level of CFUs in the environment
            decay_rate = 0.3,    # Fractional decay rate per day
            volume = 1.0,        # Volume or size of the environmental reservoir
            acceptable_level = 600.0,  # Not used here, placeholder for interventions
            transmission = sc.objdict(
                rel_trans = 1e-3,                    # e.g. modifies environmental route's transmissibility
                shedding_rate = 1.0,                 # Infectious agents shed CFUs per day
                env2ppl_exposure_rate = ss.poisson(lam=2.0),  # Rate for exposure events
            ),
        )
        # Update with user-provided values
        self.update_pars(pars, **kwargs)

        # Internal buffer size for historical cfu concentration
        self.buffer_isteps = 2

        # Initialize arrays for storing environment-level CFU concentration
        self.cfu_conc = None
        self.cfu_conc_buffer = None

        return

    def init_results(self):
        """
        Define the results that this module will track: CFU concentration
        and count (the latter is just concentration × volume).
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', label='CFU concentration', scale=False, dtype=float),
            ss.Result('cfu_num',  label='Number of CFUs',   scale=False, dtype=float),
        )
        return

    def init_pre(self, sim):
        """
        Called by the sim before the main integration loop begins. Here we
        initialize or create placeholders for environment-level arrays.
        """
        super().init_pre(sim)

        # Create arrays to store CFU concentration
        npts = sim.t.npts
        self.cfu_conc        = np.zeros(npts, dtype=float)
        self.cfu_conc_buffer = np.zeros(self.buffer_isteps, dtype=float)

        # Fill with initial values
        self.cfu_conc[0] = self.pars.init_cfu
        self.cfu_conc_buffer[:] = self.pars.init_cfu

        return

    def step(self):
        """
        Called on each simulation timestep at or near the start. Adjust the
        environment's CFU concentration for shedding, decay, etc.
        """
        ti = self.ti    # The current time index for this module
        sim = self.sim  # Shortcut for the parent sim
        p   = self.pars

        # Exp-decay each timestep. Convert to a per-timestep rate. For a daily decay,
        # we scale the daily rate across the sim's dt in year-units if needed:
        daily_decay = p.decay_rate
        effective_rate = (daily_decay / DAY2YEAR)  # decay in 1/year -> 1/day -> scaled by dt

        # Retrieve CFU level from the buffer
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Compute CFU concentration with exponential decay
        # Potentially add or handle 'shedding' from infected individuals here if needed
        new_cfu = prev_cfu * np.exp(-effective_rate * sim.t.dt)
        self.cfu_conc[ti] = new_cfu

        # Shift the buffer as well
        self.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Called at the end of each timestep to update module's results arrays.
        """
        # Because we update results after step(), we look at cfu_conc at ti
        # or possibly ti - 1, depending on whether we want the value at the end
        # of the step or the start.
        ti = self.ti
        vol = self.pars.volume

        self.results.cfu_conc[ti] = self.cfu_conc[ti]
        self.results.cfu_num[ti]  = self.cfu_conc[ti] * vol
        return

    def finalize(self):
        """
        Called at the very end of the simulation. Perform final calculations
        or transformations if needed here.
        """
        super().finalize()
        # In most cases, any final steps would be done here.
        return