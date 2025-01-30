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
    A simple module for tracking an environmental "pool" of CFUs (colony forming units).

    Inherits from ss.Demographics. An example usage is adding it to sim.pars.demographics
    or passing it to Sim(demographics=...).
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Replace default_pars() with define_pars() to match updated starsim code
        self.define_pars(
            init_cfu=0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,         # Decay rate in 1/day (init_cfu*exp(-decay_rate*t))
            volume=1,               # Volume or size of the environmental pool.
            acceptable_level=600,   # CFU/volume threshold (not currently used).
            transmission=ss.Pars(
                rel_trans=1e-3,          # Exposure multiplier for environment route.
                shedding_rate=1.0,       # Rate at which infectious people shed CFUs (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0), # Poisson rate for daily exposures to environment.
            ),
        )
        self.update_pars(pars, **kwargs)

        # State variable container (not an ss.Result)
        self.sv = typ.StateVariables(self.name)

        # A small buffer of timesteps for concentrations (used in step method)
        self.buffer_isteps = 2
        return

    def init_results(self):
        """
        Initialize the results for CFU concentration and CFU count.
        """
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num',  npts, dtype=int,   scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """
        One-time initialization before the sim starts running.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Initialize the internal state variables (not part of ss.Results).
        """
        npts = self.sim.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,             dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Set initial CFU concentration in the buffer/history.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[self.ti]  = self.pars.init_cfu
        return

    def step(self):
        """
        Advance the environmental CFU concentration by one timestep, accounting for decay.
        """
        ti = self.ti
        decay_rate = self.pars.decay_rate
        # Convert daily decay into sim's time units (year by default). See typhoid defaults for conversion.
        # E.g. if dt=1 year, multiply by day2year to scale decay to a per-year rate.
        effective_rate = decay_rate / tyd.day2year

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        # Exponential decay:
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * self.sim.dt)

        return

    def update_results(self):
        """
        Store results at each timestep.
        By convention, store the new result in cfu_conc[t],
        referencing the state from the previous timestep if needed.
        """
        ti = self.ti
        # The user code stores the "this-step" result from the previous buffer's value,
        # presumably so that cfu_conc[t-1] is shown at time t. This usage is domain-specific.
        self.results.cfu_conc[ti] = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]
        self.results.cfu_num[ti]  = self.results.cfu_conc[ti] * self.pars.volume
        return