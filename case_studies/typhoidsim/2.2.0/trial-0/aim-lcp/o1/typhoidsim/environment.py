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
    An example demographics-like module that tracks colony-forming units (CFUs) in
    an environmental reservoir. Agents can shed pathogens into this environmental
    pool and can then become infected by exposures to it.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,          # Initial level of CFUs in the environment
            decay_rate=0.3,      # Decay rate in fraction of CFUs per day (init_cfu*exp(-decay_rate*t))
            volume=1,            # Assumed volume of the environmental pool
            acceptable_level=600, # CFU/volume (not currently used)
            transmission=ss.Pars(
                rel_trans=1e-3,                 # Exposure multiplier from environment
                shedding_rate=1.0,              # Shed rate: how many CFUs per day per infectious person
                env2ppl_exposure_rate=ss.poisson(lam=2.0), # Poisson distribution for daily exposures
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not map to per-agent states
        self.sv = typ.StateVariables(self.name)

        # How many timesteps of concentration to store; used for indexing
        self.buffer_isteps = 2
        return

    def init_results(self):
        """
        Create results arrays to store the CFU concentration and total CFU
        counts at each timestep.
        """
        npts = self.t.npts
        self.results += [
            ss.Result(name='cfu_conc', module=self.name, shape=npts, dtype=float,
                      scale=False, label='Current CFU concentration'),
            ss.Result(name='cfu_num',  module=self.name, shape=npts, dtype=int,
                      scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """
        Initialize with sim information (runs before the sim starts).
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Create state variable arrays for storing CFU concentration over time.
        """
        npts = self.t.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",        npts,              dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Initialize the environmental pool of pathogens at the start of the sim.
        By convention, fill the immediate "history" of the buffer and the
        initial state in the cfu_conc array with the same value.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[self.ti]  = self.pars.init_cfu
        return

    def step(self):
        """
        Perform one timestep update to the pool of environmental pathogens.
        """
        ti = self.ti
        p = self.pars
        # Convert from a daily decay rate to the current time unit (usually year)
        # day2year is a conversion factor in typhoidsim.defaults
        decay_daily = p.decay_rate
        effective_rate = decay_daily / tyd.day2year

        # Gather the CFU level from the "history" buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay; can be supplemented with "shedding" if desired
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * self.t.dt)
        return

    def update_results(self):
        """
        Store outputs from the previous timestep in the Results object.
        This method is normally called after step() is complete.
        """
        # By convention, store the value from the end of the previous step
        # so that it lines up with other modules' usage.
        # If you prefer storing the current new state, remove the '-1'.
        self.results['cfu_conc'][self.ti] = self.sv.cfu_conc[self.ti-1]
        self.results['cfu_num'][self.ti]  = self.sv.cfu_conc[self.ti-1] * self.pars.volume
        return