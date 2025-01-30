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
    A class representing an environmental reservoir of infectious agents (CFUs),
    e.g. for typhoid or other fecal-oral pathogens.

    By default, this class stores key parameters such as:
        init_cfu: initial level of CFUs
        decay_rate: daily CFU decay rate
        volume: volume (units context-dependent)
        acceptable_level: threshold above which CFU levels are considered unsafe
        transmission: additional dictionary:
            rel_trans: environment → person transmission multiplier
            shedding_rate: CFU shedding rate per day for infectious agents
            env2ppl_exposure_rate: Poisson distribution for daily exposures

    It inherits from ss.Demographics so that it can be seamlessly integrated as a
    demographic-like module in Starsim.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Define default parameters
        self.define_pars(
            init_cfu=0,          # Initial level of CFUs in the environment
            decay_rate=0.3,      # Decay rate of CFUs per day
            volume=1,            # Assumed volume of the environmental pool
            acceptable_level=600, # CFU/volume threshold (not currently used)
            transmission=dict(
                rel_trans=1e-3,                # Environment → person multiplier
                shedding_rate=1.0,             # CFU shedding rate per infectious person/day
                env2ppl_exposure_rate=ss.poisson(lam=2.0), # Daily number of exposure events
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track semi-aggregated variables not stored in agent-level states
        self.sv = typ.StateVariables(self.name)

        # A small buffer for holding the last few timesteps' concentration
        # so that t-1, t-2, etc. can be accessed without reindexing results
        self.buffer_isteps = 2  # length of the concentration buffer
        return

    def init_results(self):
        """
        Define results for this module, i.e. CFU concentration and CFU number
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', shape=self.t.npts, timevec=self.t.timevec,
                      dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  shape=self.t.npts, timevec=self.t.timevec,
                      dtype=int,   scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize the environmental module, including state variables
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()
        return

    def init_svs(self):
        """
        Create internal state variables to store CFU concentration over time
        """
        npts = self.t.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc",         npts,             dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer",  self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self):
        """
        Initialize the environmental concentration at the start of simulation
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[self.ti] = self.pars.init_cfu
        return

    def step(self):
        """
        Update step: decay the CFU concentration as time passes
        """
        ti = self.ti
        dt = self.t.dt
        p = self.pars

        # Convert daily decay to sim's time unit (starsim uses "year" by default)
        decay_per_day = p.decay_rate
        effective_rate = decay_per_day / tyd.day2year  # transform daily → yearly if needed

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * dt)
        return

    def update_results(self):
        """
        Store results in the results object each timestep
        """
        # We'll store them at time index ti, referencing the just-finished step at ti-1
        ti = self.ti
        cfu_current = self.sv.cfu_conc[ti-1] if ti > 0 else self.sv.cfu_conc[ti]

        self.results.cfu_conc[ti] = cfu_current
        self.results.cfu_num[ti]  = cfu_current * self.pars.volume
        return