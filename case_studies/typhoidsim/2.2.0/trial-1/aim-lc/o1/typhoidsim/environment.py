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
    A simple environment or reservoir of pathogens. Tracks environmental-level
    contamination as colony-forming units (CFUs). This class demonstrates how to
    define a module that follows the starsim life cycle: init_pre(), init_post(),
    step(), and update_results().
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the environmental pool module.

        Args:
            pars (dict): dictionary to update or override default parameters
            metadata (dict): optional metadata, unused by default
            kwargs (dict): passed to update the parameters
        """
        super().__init__()
        # Define defaults
        self.define_pars(
            init_cfu=0,          # Initial level of CFUs in the environment.
            decay_rate=0.3,      # Decay rate in 1/day (log-decay).
            volume=1,            # Volume of environmental pool, units context-dependent.
            acceptable_level=600,  # Not currently used.
            transmission=ss.Pars(
                rel_trans=1e-3,                # Long-cycle exposure multiplier.
                shedding_rate=1.0,             # Rate at which infected people shed CFUs/day.
                env2ppl_exposure_rate=ss.poisson(lam=2.0), # Rate of daily exposures (Poisson).
            ),
        )
        # Update user-supplied parameters
        self.update_pars(pars, **kwargs)

        # Track a variable that doesn't represent agent-level states
        self.sv = typ.StateVariables(self.name)

        # A small buffer for storing recent concentrations
        self.buffer_isteps = 2

        return

    def init_results(self):
        """
        Define results for this module.
        """
        npts = self.t.npts  # Number of time points in the sim
        self.define_results(
            ss.Result('cfu_conc', dtype=float, shape=npts, scale=False,
                      label='Current CFU concentration', timevec=self.t.timevec),
            ss.Result('cfu_num',  dtype=int,   shape=npts, scale=False,
                      label='Current number of CFUs',     timevec=self.t.timevec),
        )
        return

    def init_pre(self, sim):
        """
        Called before the simulation starts. Initialize states and buffers.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Create local state variables. These are not typical starsim 'States',
        but separate arrays the module can manage however it wishes.
        """
        npts = self.t.npts
        # We'll store an array for the CFU concentration,
        # plus a small buffer to reference past states
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,            dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Set up the initial CFU levels at the start of the sim.
        """
        ini = self.pars.init_cfu
        self.sv.cfu_conc_buffer[:]          = ini  # Fill the buffer
        self.sv.cfu_conc[self.t.ti]         = ini  # Fill current state
        return

    def step(self):
        """
        Called on each simulation timestep. Update CFU levels.
        """
        p = self.pars
        ti = self.t.ti
        # Convert daily decay to the sim's units (by default, 1.0 => 1 year)
        effective_rate = p.decay_rate / tyd.day2year

        # Retrieve the previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay over dt
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*self.t.dt)
        return

    def update_results(self):
        """
        Called after step() each timestep to update the final results arrays.
        """
        ti = self.t.ti
        # We store the next time step in cfu_conc, so use the last time step.
        cfu_val = self.sv.cfu_conc[ti-1] if ti > 0 else self.sv.cfu_conc[ti]

        self.results.cfu_conc[ti] = cfu_val
        self.results.cfu_num[ti]  = cfu_val * self.pars.volume
        return