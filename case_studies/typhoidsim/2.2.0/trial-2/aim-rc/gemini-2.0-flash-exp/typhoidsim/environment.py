
 """
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    A module for tracking the concentration of pathogens in an environmental pool.

    This module simulates the dynamics of colony-forming units (CFUs) in an
    environmental reservoir, considering decay, shedding from infectious
    individuals, and exposure rates.

    Args:
        pars (dict): A dictionary of parameters for the environmental pool, including:
            init_cfu (float): Initial level of CFUs in the environment.
            decay_rate (float): Decay rate of environmental CFUs (fraction/day).
            volume (float): Assumed volume of the environmental pool.
            acceptable_level (float): Acceptable level of CFUs (not used at the moment).
            transmission (dict): Parameters related to transmission:
                rel_trans (float): Relative transmissibility of the environmental route.
                shedding_rate (float): Rate at which infectious people shed CFUs (per day).
                env2ppl_exposure_rate (Dist): Distribution of daily exposures from the environment.
        metadata (dict): Any metadata associated with this module.
        kwargs (dict): Other parameters.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental in fraction of CFUs that decay in 1/day (init_cfu*exp(-decay_rate*t))
            volume=1,            # Assumed volume of the environmental pool. Units: to be defined: See https://www.pnas.org/doi/full/10.1073/pnas.1719579115
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO: to be used with an environmental monitor intervention
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure (to the environment) multiplier, targeted by interventions, mEL in Gauld et al 2018
                shedding_rate=1.0,                           # Rate at which infectious people shed colony-forming units to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate determining the daily amount of exposures for environment route (num exposures * volume)/day -- lam is equivalent to typhoid_environmental_exposure_rate

            ),
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents, ~and it's not a Result
        self.cfu_conc_buffer = ss.FloatArr(name='cfu_conc_buffer', label='CFU Concentration Buffer')  # concentration buffer, needed for timestep integration

        self.buffer_isteps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        """ Initialize results for the environment pool """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_env_pool()  # Initialise the environmental pool of contagion at t-1
        return

    def init_env_pool(self):
        """ Initialize the environmental pool with initial values """
        self.cfu_conc_buffer.grow(new_uids=np.arange(self.buffer_isteps), new_vals=self.pars.init_cfu) # Fill the history
        self.results.cfu_conc[0] = self.pars.init_cfu # Fill initial conditions
        return

    def step(self):
        """ Update the environmental pool on each timestep """
        self.update_env_pool()
        return

    def update_env_pool(self):
        """ Update the environmental pool based on decay and shedding """
        sim = self.sim
        ti = self.ti
        p = self.pars
        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = (change_rate / ss.utils.day2year)  # transform to yearly rate

        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]
        new_cfu = prev_cfu * np.exp(-effective_rate*sim.t.dt) # + shedded into environment + decay
        self.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu
        return

    def update_results(self):
        """ Store results for the environmental pool """
        self.results['cfu_conc'][self.ti]  = self.cfu_conc_buffer[(self.ti-1) % self.buffer_isteps]
        self.results['cfu_num'][self.ti]   = self.cfu_conc_buffer[(self.ti-1) % self.buffer_isteps] * self.pars.volume
        return
