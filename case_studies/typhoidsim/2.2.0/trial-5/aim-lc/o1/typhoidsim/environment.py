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
    Simple example of a demographic-like module representing an environmental reservoir
    that stores colony-forming units (CFUs) over time, subject to decay and replenishment.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize with default parameters; volume, decay, CFU, etc.
        """
        super().__init__()  # Call Demographics constructor
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment
            decay_rate=0.3,        # Decay rate of environmental in fraction of CFUs that decay in 1/day
            volume=1,              # Assumed volume of the environmental pool
            acceptable_level=600,  # CFU/volume; not currently used
            transmission=ss.Pars(
                rel_trans=1e-3,                            # Exposure multiplier to environment
                shedding_rate=1.0,                          # Rate at which infectious people shed CFUs/day
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily environmental exposures
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents
        self.sv = typ.StateVariables(self.name)

        # Buffer length for storing historical concentrations
        self.buffer_isteps = 2  # integer number of previous timesteps to store
        return

    def init_results(self):
        """
        Initialize environment-specific results.
        """
        super().init_results()
        self.define_results(
            ss.Result(name='cfu_conc', dtype=float, scale=False,
                      label='Current CFU concentration', shape=self.t.npts, timevec=self.t.timevec),
            ss.Result(name='cfu_num', dtype=int,   scale=False,
                      label='Current number of CFUs',   shape=self.t.npts, timevec=self.t.timevec),
        )
        return

    def init_pre(self, sim):
        """
        Called before the main sim steps begin. Initialize internal state variables
        and the initial CFU concentration.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Initialize local StateVariable objects for tracking CFU concentration, etc.
        """
        npts = self.t.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,            dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Fill in the history buffer with the initial CFU concentration.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[self.ti]  = self.pars.init_cfu
        return

    def step(self):
        """
        Called each timestep: apply decay (or growth) to transform the CFU concentration.
        """
        ti = self.ti
        dt = self.t.dt
        p = self.pars

        # Convert the daily decay rate to the correct timescale, e.g. if dt is fractional
        effective_rate = (p.decay_rate / tyd.day2year)  # e.g. per-year if 'year' is main unit
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay for the CFUs in the environment
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * dt)
        return

    def update_results(self):
        """
        Store current environment variables into sim results, e.g. for plotting later.
        """
        ti = self.ti
        # Use cfu_conc from the previous timestep to avoid an off-by-one
        self.results.cfu_conc[ti] = self.sv.cfu_conc[ti - 1]
        self.results.cfu_num[ti]  = self.results.cfu_conc[ti] * self.pars.volume
        return
