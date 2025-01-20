
 """
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Route):
    """
    A class for modeling an environmental pool of a pathogen.

    This class models the dynamics of a pathogen within an environment, including its
    decay rate and transmission to individuals. It is intended to be used alongside
    other modules (e.g., disease modules) to simulate the spread of disease.

    Args:
        pars (dict): a dictionary of parameters, including:
            init_cfu (float): Initial level of colony forming units (CFUs) in the environment.
            decay_rate (float): Decay rate of environmental CFUs (fraction decaying per day).
            volume (float): Assumed volume of the environmental pool (units to be defined).
            acceptable_level (float): Acceptable CFU/volume level (not currently used).
            transmission (dict): parameters related to the transmission of disease from environment:
                rel_trans (float): Long-cycle exposure (to the environment) multiplier.
                shedding_rate (float): Rate at which infectious people shed CFUs to the environment (per day).
                env2ppl_exposure_rate (Dist): Distribution for the daily amount of exposures for the environment route.

    **Examples**::

        # Create an environmental pool with default parameters
        env_pool = ss.EnvironmentalPool()

        # Create an environmental pool with custom parameters
        env_pool = ss.EnvironmentalPool(
            pars=dict(
                init_cfu=100,
                decay_rate=0.2,
                volume=2,
                transmission=dict(
                    rel_trans=1e-4,
                    shedding_rate=0.8,
                    env2ppl_exposure_rate=ss.poisson(lam=1.5),
                )
            )
        )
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
        self.cfu_conc = ss.FloatArr(name='cfu_conc', label='CFU concentration')
        self.cfu_conc_buffer = ss.FloatArr(name='cfu_conc_buffer', label='CFU concentration buffer')

        self.buffer_isteps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        """ Initialize results for the environmental pool, including CFU concentration and total number """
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
        """ Initialize the environmental pool with initial conditions and a buffer for previous concentrations """
        self.cfu_conc_buffer.raw[:] = self.pars.init_cfu   # Fill the history
        self.cfu_conc.raw[0] = self.pars.init_cfu     # Fill initial conditions
        return

    def step(self):
        """ Update the concentration of CFUs in the environmental pool """
        sim = self.sim
        ti = sim.ti
        p = self.pars
        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = (change_rate / ss.utils.day2year)  # transform to yearly rate

        prev_cfu = self.cfu_conc_buffer.raw[ti % self.buffer_isteps]
        self.cfu_conc.raw[ti] = prev_cfu * np.exp(-effective_rate*sim.dt)  # + shedded into environment + decay
        return

    def update_results(self):
        """ Update results with the current CFU concentration and total number """
        ti = self.sim.ti
        if ti > 0:
            self.results['cfu_conc'][ti]  = self.cfu_conc.raw[ti-1]
            self.results['cfu_num'][ti]   = self.cfu_conc.raw[ti-1] * self.pars.volume
        return
