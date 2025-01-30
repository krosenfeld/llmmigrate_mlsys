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
    A simple environmental pool class for tracking and updating CFUs (colony-forming units)
    over time, and allowing infection via environmental transmission.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool module.

        Args:
            pars (dict): Parameters for the environmental pool
            metadata (any): Optional metadata (not used)
            kwargs (dict): Additional keyword arguments
        """
        super().__init__()
        # Define parameters directly
        self.define_pars(
            init_cfu     = 0,         # Initial level of CFUs in the environment.
            decay_rate   = 0.3,       # Decay rate in 1/day => e.g. cfu * exp(-decay_rate * t).
            volume       = 1,         # Volume of the environmental pool. Units are user-defined.
            acceptable_level = 600,   # CFU/volume (not currently used).
            transmission = ss.Pars(
                rel_trans              = 1e-3,
                shedding_rate          = 1.0,
                env2ppl_exposure_rate  = ss.poisson(lam=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # An object to store the time-varying state of the environment
        self.sv = typ.StateVariables(self.name)

        # Buffer length: how many past timesteps to store explicitly
        self.buffer_isteps = 2
        return

    def init_results(self):
        """
        Initialize results arrays that will be stored in self.results.
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, shape=self.t.npts, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  dtype=int,   shape=self.t.npts, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize this module prior to other steps.
        Called automatically by sim.init().
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Create and initialize the environment's state variables.
        """
        npts = self.sim.t.npts
        self.sv += [typ.StateVariable(self.name, 'cfu_conc',        npts,             dtype=float)]
        self.sv += [typ.StateVariable(self.name, 'cfu_conc_buffer', self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self):
        """
        Set up the initial CFU levels in the environment.
        """
        ti = self.ti
        p = self.pars
        self.sv.cfu_conc_buffer[:] = p.init_cfu
        self.sv.cfu_conc[ti]      = p.init_cfu
        return

    def step(self):
        """
        Update the environment each timestep (e.g., apply decay).
        """
        sim = self.sim
        ti  = self.ti
        p   = self.pars

        # Convert daily decay_rate into the sim's time units (assumes sim.unit='year' by default).
        # If dt is in years, scale decay_rate accordingly:
        daily_rate     = p.decay_rate
        effective_rate = daily_rate / tyd.day2year  # e.g. 1/day => 365 => 1/year

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        # Simple exponential decay (plus any future modifications for shedding).
        new_cfu = prev_cfu * np.exp(-effective_rate * sim.t.dt)
        self.sv.cfu_conc[ti] = new_cfu

        # Store the updated CFU in the buffer for future references
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Store environment results for this timestep.
        """
        ti = self.ti
        cfu_value = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]
        self.results.cfu_conc[ti] = cfu_value
        self.results.cfu_num[ti]  = int(cfu_value * self.pars.volume)
        return