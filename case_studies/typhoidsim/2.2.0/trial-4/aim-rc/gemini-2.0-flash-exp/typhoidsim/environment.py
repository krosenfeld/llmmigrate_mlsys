
 """
Define environments
"""

import numpy as np
import starsim as ss
import sciris as sc

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Route):
    """
    A class to simulate an environmental pool of contagion

    Args:
        init_cfu (float): Initial level of colony-forming units (CFUs) in the environment.
        decay_rate (float): Decay rate of environmental contamination, as a fraction of CFUs that decay in 1/day (CFU(t) = init_cfu*exp(-decay_rate*t))
        volume (float): Assumed volume of the environmental pool.
        acceptable_level (float): Acceptable level of CFUs per volume (not used at the moment)
        rel_trans (float): Long-cycle exposure (to the environment) multiplier, targeted by interventions
        shedding_rate (float): Rate at which infectious people shed colony-forming units to the environment (per day)
        env2ppl_exposure_rate (Dist): Poisson rate determining the daily amount of exposures for environment route (num exposures * volume)/day
    """
    def __init__(self, pars=None, **kwargs):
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

        # Define states (or state-like variables)
        self.cfu_conc = ss.FloatArr('cfu_conc', label='Current CFU concentration') # Current CFU concentration
        self.cfu_conc_buffer = None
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
        self.init_env_states()
        return

    def init_env_states(self):
        """ Initialize the environmental states """
        npts = self.sim.npts
        self.cfu_conc.grow(new_uids=np.array([0]), new_vals=self.pars.init_cfu)
        self.cfu_conc_buffer = np.full(self.buffer_isteps, fill_value=self.pars.init_cfu, dtype=ss.dtypes.float)
        return

    def step(self):
        """ Update the environmental contamination """
        sim = self.sim
        ti = self.t.ti
        p = self.pars

        # For external changes that may promote bacterial growth
        change_rate = p.decay_rate
        effective_rate = (change_rate / self.t.dt_year)  # transform to yearly rate

        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]
        self.cfu_conc[0] = prev_cfu * np.exp(-effective_rate*sim.t.dt)  # + shedded into environment + decay
        return

    def update_results(self):
        """ Store the results """
        ti = self.t.ti
        self.results['cfu_conc'][ti] = self.cfu_conc[0]
        self.results['cfu_num'][ti]  = self.cfu_conc[0] * self.pars.volume
        return
