
"""
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs (fraction of CFUs that decay in 1/day).
            volume=1,              # Assumed volume of the environmental pool (units to be defined).
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment).
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure (to the environment) multiplier.
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures for environmental route.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables that do not track the state of individual agents.
        self.sv = ss.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps.
        return

    def init_results(self):
        npts = self.sim.t.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialise the environmental pool of contagion at t-1
        return

    def init_svs(self):
        """ Initialise StateVariable objects """
        npts = self.sim.t.npts

        self.sv += [ss.FloatArr(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [ss.FloatArr(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history
        self.sv.cfu_conc[sim.t.ti] = self.pars.init_cfu   # Fill initial conditions
        return

    def update(self):
        sim = self.sim
        ti = sim.t.ti
        p = self.pars

        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = (change_rate / 365)  # Transform to yearly rate assuming 365 days in a year.

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)  # Update CFU concentration with decay
        return

    def update_results(self):
        self.results['cfu_conc'][self.sim.t.ti] = self.sv.cfu_conc[self.sim.t.ti - 1]
        self.results['cfu_num'][self.sim.t.ti] = self.sv.cfu_conc[self.sim.t.ti - 1] * self.pars.volume
        return
