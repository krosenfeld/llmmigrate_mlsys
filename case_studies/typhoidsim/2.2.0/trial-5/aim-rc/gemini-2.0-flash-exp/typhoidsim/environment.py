
 """
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    A class to model a shared environmental pool of contagion.

    This class is intended to be used for diseases that can be transmitted
    through the environment. It does not track individual agents, but rather
    tracks a single shared value of environmental contamination.

    Args:
        init_cfu (float): Initial level of colony-forming units (CFUs) in the
            environment (default: 0).
        decay_rate (float): Decay rate of environmental CFUs, expressed as a
            fraction of CFUs that decay per day (default: 0.3).
        volume (float): Assumed volume of the environmental pool (default: 1).
        acceptable_level (float): Acceptable level of CFUs per volume (not used
            at the moment) (default: 600).
        rel_trans (float): A multiplier for the long-cycle exposure (to the
            environment) (default: 1e-3).
        shedding_rate (float): Rate at which infectious people shed CFUs to
            the environment (per day) (default: 1.0).
        env2ppl_exposure_rate (Dist): A Poisson distribution determining the
            daily amount of exposures for environment route (default: ss.poisson(2.0)).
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

        # Track a variable that does not track the state of individual agents, ~and it's not a Result
        self.cfu_conc = ss.FloatArr(name='cfu_conc', label='Current CFU concentration')
        self.cfu_conc_buffer = ss.FloatArr(name='cfu_conc_buffer', label='CFU concentration buffer')

        self.buffer_isteps = 2  # length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        """ Define results """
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
        """
        Initialise the environmental pool of contagion.
        """
        self.cfu_conc_buffer.grow(new_vals=self.pars.init_cfu*np.ones(self.buffer_isteps)) # Fill the history
        self.cfu_conc.grow(new_vals=self.pars.init_cfu) # Fill initial conditions
        return

    def step(self):
        """
        Update the environmental pool of contagion.
        """
        sim = self.sim
        ti = self.ti
        p = self.pars

        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = (change_rate / ss.time_ratio(unit1=self.t.unit, dt1=self.t.dt, unit2='year', dt2=1.0))  # transform to yearly rate

        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]
        self.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate*sim.t.dt)  # + shedded into environment + decay

        # Add to the buffer
        self.cfu_conc_buffer[ti % self.buffer_isteps] = self.cfu_conc[ti]
        return

    def update_results(self):
        """
        Store results in the sim
        """
        self.results['cfu_conc'][self.ti]  = self.cfu_conc[self.ti]
        self.results['cfu_num'][self.ti]   = self.cfu_conc[self.ti] * self.pars.volume
        return
