
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,  # Initial level of CFUs in the environment
            decay_rate=0.3,  # Decay rate of environmental CFUs, in fraction/day
            volume=1,  # Assumed volume of the environmental pool
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml
            transmission=ss.Pars(
                rel_trans=1e-3,  # Long-cycle exposure multiplier
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs/day
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Daily exposure rate for environment route
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables that are not agent-specific
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of concentration buffer in timesteps
        return

    def init_results(self):
        """ Initialize results specific to the environmental pool """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion
        return

    def init_svs(self):
        """ Initialize StateVariable objects """
        npts = self.sim.t.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc", npts, dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self, sim):
        """ Initialize the environmental pool with initial CFU concentration """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the history
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu  # Set initial condition
        return

    def step(self):
        """ Update environmental CFU concentration each timestep """
        sim = self.sim
        ti = self.sim.ti
        p = self.pars
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # Convert to yearly rate

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.t.dt)
        return

    def update_results(self):
        """ Store the results of the environmental pool """
        ti = self.sim.ti
        self.results.cfu_conc[ti] = self.sv.cfu_conc[ti - 1]
        self.results.cfu_num[ti] = self.sv.cfu_conc[ti - 1] * self.pars.volume
        return
