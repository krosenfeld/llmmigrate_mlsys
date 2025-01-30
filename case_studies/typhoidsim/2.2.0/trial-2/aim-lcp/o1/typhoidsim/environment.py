"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Simple environmental module tracking colony-forming units (CFUs) in a single pool.
    Inherits from ss.Demographics, so is integrated at the start of each timestep.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the environmental module.

        Args:
            pars (dict): module parameters
            metadata (dict): any associated metadata
            kwargs (dict): passed to update_pars
        """
        super().__init__()
        # Define module parameters
        self.define_pars(
            init_cfu=0,               # Initial level of CFUs in the environment
            decay_rate=0.3,           # Decay rate of environmental CFUs: fraction decaying per day
            volume=1,                 # Volume of environmental pool
            acceptable_level=600,     # Not currently used
            transmission=ss.Pars(
                rel_trans=1e-3,                             # Relative transmissibility from the environment
                shedding_rate=1.0,                          # Rate at which infectious people shed CFUs/day
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson distribution for the number of environmental exposures/day
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables (custom to typhoidsim)
        self.sv = typ.StateVariables(self.name)

        # Length of the concentration history buffer, in integer timesteps
        self.buffer_isteps = 2
        return

    def init_results(self):
        """
        Initialize result objects, storing references to time vector etc.
        """
        super().init_results()
        shape = self.t.npts
        timevec = self.t.timevec
        self.define_results(
            ss.Result('cfu_conc', shape=shape, timevec=timevec,
                      dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', shape=shape, timevec=timevec,
                      dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Called before the main simulation begins, after sim is linked to modules.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Set up the necessary state variables to store concentrations over time.
        """
        npts = self.t.npts
        self.sv += [typ.StateVariable(self.name, 'cfu_conc', npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, 'cfu_conc_buffer', self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self):
        """
        Fill the concentration buffer with the initial CFU level.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        # Set the initial condition for the current timestep
        self.sv.cfu_conc[self.ti] = self.pars.init_cfu
        return

    def step(self):
        """
        Called each timestep. Decay is applied to the previous CFU concentration.
        """
        ti = self.ti
        dt = self.t.dt
        p = self.pars

        # Convert from daily to simulation time units
        # e.g., if dt=1.0 year, we scale daily rate by 'day2year'
        effective_rate = (p.decay_rate / tyd.day2year)

        # Retrieve the previous concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        # Decay (no addition from infected agents in this minimal example)
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * dt)

        # Update the buffer for the next step
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = self.sv.cfu_conc[ti]
        return

    def update_results(self):
        """
        Save results in the module's Results object.
        """
        ti = self.ti
        # By convention, store the "current" CFU as the previous step's final value
        self.results.cfu_conc[ti] = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]
        self.results.cfu_num[ti] = int(self.results.cfu_conc[ti] * self.pars.volume)
        return
