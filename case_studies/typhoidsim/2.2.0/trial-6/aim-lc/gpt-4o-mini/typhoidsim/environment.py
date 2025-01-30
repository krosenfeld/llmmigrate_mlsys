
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
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs (init_cfu * exp(-decay_rate * t)).
            volume=1,              # Assumed volume of the environmental pool (units to be defined).
            acceptable_level=600,   # CFU/volume, usually expressed in CFU/ml (not used at the moment).
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure (to the environment) multiplier.
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Daily exposure rate for environment route.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents.
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps.
        return

    def init_results(self):
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool()  # Initialize the environmental pool of contagion at t-1.
        return

    def init_svs(self):
        """ Initialize StateVariable objects. """
        npts = self.sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self):
        """ Initialize the environmental pool with initial CFUs. """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history.
        self.sv.cfu_conc[self.sim.ti] = self.pars.init_cfu  # Fill initial conditions.
        return

    def update(self):
        """ Update the environmental pool concentration. """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # For external changes that may promote bacterial growth.
        effective_rate = p.decay_rate / tyd.day2year  # Transform to yearly rate.

        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)  # Update concentration.
        return

    def update_results(self):
        """ Update the results for the current timestep. """
        self.results['cfu_conc'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1]
        self.results['cfu_num'][self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1] * self.pars.volume
        return
