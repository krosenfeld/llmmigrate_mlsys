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
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Update from default_pars() to set_default_pars(), if needed
        self.set_default_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate (fraction of CFUs decaying per day).
            volume=1,              # Volume of the environmental pool (e.g. 1 ml, 1 L, etc.).
            acceptable_level=600,  # CFU/volume threshold (unused currently).
            transmission=ss.Pars(
                rel_trans=1e-3,          # Environmental exposure multiplier (Gauld et al. 2018).
                shedding_rate=1.0,       # CFUs shed per infected person per day.
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Daily environmental exposure rate.
            ),
        )

        # Update from update_pars() to set_pars(), if needed
        self.set_pars(pars, **kwargs)

        # Track a variable that aggregates environment-level data
        self.sv = typ.StateVariables(self.name)

        # Length of CFU concentration buffer
        self.buffer_isteps = 2
        return

    def initialize_results(self):
        """Set up results storage."""
        npts = self.sim.npts
        # Newer style: assign or add results here
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False,
                      label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False,
                      label='Current number of CFUs'),
        ]
        return

    def initialize(self, sim):
        """Initialize before stepping begins."""
        super().initialize(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return

    def init_svs(self):
        """Initialize StateVariable objects."""
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer",
                                      self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """Fill in initial conditions for the environmental CFU pool."""
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu
        return

    def step(self):
        """Perform the daily (or per-step) update to the environment."""
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert daily decay to yearly rate, if simulation dt is in years
        effective_rate = p.decay_rate / tyd.day2year

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*sim.dt)
        return

    def finalize_step(self):
        """
        Store the updated concentration in the results object 
        at the end of each step.
        """
        ti = self.sim.ti
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti-1]
        self.results['cfu_num'][ti] = self.sv.cfu_conc[ti-1] * self.pars.volume
        return