
"""
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    A module to simulate the environmental pool of pathogens
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental in fraction of CFUs that decay in 1/day (init_cfu*exp(-decay_rate*t))
            volume=1,            # Assumed volume of the environmental pool. Units: to be defined: See https://www.pnas.org/doi/full/10.1073/pnas.1719579115
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO: to be used with an environmental monitor intervention
            rel_trans=1e-3,     # Long-cycle exposure (to the environment) multiplier, targeted by interventions, mEL in Gauld et al 2018
            shedding_rate=1.0,                           # Rate at which infectious people shed colony-forming units to the environment (per day)
            env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate determining the daily amount of exposures for environment route (num exposures * volume)/day -- lam is equivalent to typhoid_environmental_exposure_rate
        )
        self.update_pars(pars, **kwargs)

        # Initialize state variables
        self.cfu_conc = ss.FloatArr('cfu_conc', label='CFU concentration')
        self.cfu_conc_buffer = ss.FloatArr('cfu_conc_buffer', label='CFU concentration buffer')
        self.buffer_isteps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=float, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_env_pool()  # Initialise the environmental pool of contagion at t-1
        return

    def init_env_pool(self):
        """ Initialize the environmental pool """
        self.cfu_conc_buffer.raw[:] = self.pars.init_cfu   # Fill the history
        self.cfu_conc[self.t.ti] = self.pars.init_cfu     # Fill initial conditions
        return

    def step(self):
         """ Update the environmental pool """
         sim = self.sim
         ti = self.t.ti
         p = self.pars
         # For external changes that may promote bacterial growth
         change_rate = p.decay_rate
         effective_rate = (change_rate / ss.utils.day2year)  # transform to yearly rate

         prev_cfu = self.cfu_conc_buffer.raw[ti % self.buffer_isteps]
         self.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*sim.t.dt)  # + shedded into environment + decay
         self.cfu_conc_buffer[ti%self.buffer_isteps] = self.cfu_conc[ti]
         return

    def update_results(self):
        """ Store the results """
        self.results['cfu_conc'][self.ti]  = self.cfu_conc[self.ti-1]
        self.results['cfu_num'][self.ti]   = self.cfu_conc[self.ti-1] * self.pars.volume
        return
