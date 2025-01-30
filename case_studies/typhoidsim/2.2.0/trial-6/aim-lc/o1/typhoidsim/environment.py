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
    A module representing an environmental pool for pathogens.

    Used here to illustrate how to maintain compatibility with the starsim library
    while preserving the original functionality and style.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Use define_pars() rather than default_pars() to match the updated starsim style
        self.define_pars(
            init_cfu       = 0,      # Initial level of CFUs in the environment.
            decay_rate     = 0.3,    # Decay rate of environment in fraction of CFUs that decay in 1/day.
            volume         = 1,      # Assumed volume of the environmental pool (units user-defined).
            acceptable_level = 600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment).
            transmission   = ss.Pars(
                rel_trans          = 1e-3,                      # Long-cycle exposure (environment) multiplier.
                shedding_rate      = 1.0,                       # Rate (per day) for infectious agents to shed CFUs.
                env2ppl_exposure_rate = ss.poisson(lam=2.0),    # Poisson rate for daily exposures via environment.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track aggregate-level state variables (not on an agent-by-agent basis)
        self.sv = typ.StateVariables(self.name)

        # How many timesteps of "history" to keep for the environment (a small buffer).
        self.buffer_isteps = 2

        return

    def init_pre(self, sim):
        """
        Called before the simulation starts, after the module is bound to the sim.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Initialize the environmental state variable arrays.
        """
        # Create arrays for the environment's CFU concentration.
        # Using custom StateVariable objects from typhoidsim.
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        self.t.npts, dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Initialize the environmental CFU levels at the start of the simulation.
        """
        # Fill the buffer (history) for CFU concentration.
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        # Set the initial CFU concentration for the current step.
        self.sv.cfu_conc[self.ti] = self.pars.init_cfu
        return

    def init_results(self):
        """
        Initialize results storage for this module, for plotting/analysis.
        """
        super().init_results()
        # Create the results in the new style, specifying shape=time steps, etc.
        self.define_results(
            ss.Result('cfu_conc', shape=self.t.npts, timevec=self.t.timevec, dtype=float,
                      scale=False, label='CFU concentration'),
            ss.Result('cfu_num',  shape=self.t.npts, timevec=self.t.timevec, dtype=int,
                      scale=False, label='Number of CFUs'),
        )
        return

    def step(self):
        """
        Update the environmental pool by applying decay or other processes once per timestep.
        """
        ti = self.ti
        p = self.pars

        # Convert the user-provided decay rate (1/day) to a per-year rate if sim is in units of years.
        effective_rate = p.decay_rate / tyd.day2year  # e.g., ~365 days in a year
        dt = self.t.dt  # Timestep, in years if self.unit='year'

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        new_cfu = prev_cfu * np.exp(-effective_rate * dt)  # Simple exponential decay model

        self.sv.cfu_conc[ti] = new_cfu
        # Shift over the buffer
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """
        Store the module's results for the current timestep in self.results.
        """
        super().update_results()
        # By convention, store the value from the *previous* timestep or immediate update
        self.results.cfu_conc[self.ti] = self.sv.cfu_conc[self.ti]
        self.results.cfu_num[self.ti] = self.sv.cfu_conc[self.ti] * self.pars.volume
        return