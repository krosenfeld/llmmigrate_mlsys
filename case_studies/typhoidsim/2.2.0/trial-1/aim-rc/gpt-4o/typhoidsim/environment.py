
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
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,  # Initial level of CFUs in the environment.
            decay_rate=0.3,  # Decay rate of environmental in fraction of CFUs that decay in 1/day (init_cfu*exp(-decay_rate*t))
            volume=1,  # Assumed volume of the environmental pool. Units: to be defined: See https://www.pnas.org/doi/full/10.1073/pnas.1719579115
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO: to be used with an environmental monitor intervention
            transmission=ss.Pars(
                rel_trans=1e-3,  # Long-cycle exposure (to the environment) multiplier, targeted by interventions, mEL in Gauld et al 2018
                shedding_rate=1.0,  # Rate at which infectious people shed colony-forming units to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate determining the daily amount of exposures for environment route (num exposures * volume)/day
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents, and it's not a Result
        self.state_vars = typ.StateVariables(self.name)

        self.buffer_steps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.Result(name='cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(name='cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_state_vars()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t-1
        return

    def init_state_vars(self):
        """ Initialize StateVariable objects """
        npts = self.sim.t.npts

        self.state_vars += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.state_vars += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_steps, dtype=float)]
        return

    def init_env_pool(self, sim):
        self.state_vars.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the history
        self.state_vars.cfu_conc[sim.ti] = self.pars.init_cfu  # Fill initial conditions
        return

    def step(self):
        """ Update the environmental pool at each step """
        sim = self.sim
        ti = sim.ti
        p = self.pars
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # transform to yearly rate

        prev_cfu = self.state_vars.cfu_conc_buffer[ti % self.buffer_steps]
        self.state_vars.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.t.dt)
        return

    def update_results(self):
        ti = self.sim.ti
        self.results['cfu_conc'][ti] = self.state_vars.cfu_conc[ti - 1]
        self.results['cfu_num'][ti] = self.state_vars.cfu_conc[ti - 1] * self.pars.volume
        return
