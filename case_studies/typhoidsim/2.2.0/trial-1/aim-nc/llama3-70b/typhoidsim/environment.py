
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.pars = ss.Pars(
            init_cfu=0,
            decay_rate=0.3,
            volume=1,
            acceptable_level=600,
            transmission=ss.Pars(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.distributions.Poisson(lam=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        self.sv = typ.StateVariables(self.name)
        self.buffer_isteps = 2

    def init_results(self, sim):
        npts = sim.npts
        self.results = [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]

    def init_pre(self, sim):
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)

    def init_svs(self):
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float),]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),]

    def init_env_pool(self, sim):
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu

    def update(self):
        sim = self.sim
        ti = sim.ti
        p = self.pars
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*sim.dt)

    def update_results(self):
        self.results['cfu_conc'][self.sim.ti]  = self.sv.cfu_conc[self.sim.ti-1]
        self.results['cfu_num'][self.sim.ti]   = self.sv.cfu_conc[self.sim.ti-1] * self.pars.volume
