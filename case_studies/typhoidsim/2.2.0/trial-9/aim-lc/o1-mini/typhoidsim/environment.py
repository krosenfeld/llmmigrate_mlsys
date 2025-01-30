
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
    """
    EnvironmentalPool is a Demographics module that manages the concentration of 
    colony-forming units (CFUs) in the environment. It handles the initialization,
    decay, and tracking of CFUs over time.

    Args:
        pars (dict or ss.Pars, optional): Parameters for the EnvironmentalPool.
            If not provided, default parameters are used.
        metadata (dict or None, optional): Metadata associated with the pool.
        **kwargs: Additional keyword arguments passed to the parent class.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(name='EnvironmentalPool')
        
        # Define simulation parameters with default values
        self.define_pars(
            init_cfu = 0,            # Initial level of CFUs in the environment.
            decay_rate = 0.3,        # Decay rate of environmental CFUs (fraction of CFUs decaying per day).
            volume = 1,              # Volume of the environmental pool (e.g., liters).
            acceptable_level = 600,  # Acceptable CFU concentration (e.g., CFU/ml).
            transmission = ss.Pars(
                rel_trans = 1e-3,          # Relative transmission multiplier.
                shedding_rate = 1.0,       # Shedding rate of CFUs per infectious person per day.
                env2ppl_exposure_rate = ss.poisson(lam=2.0),  # Rate of environmental exposures per day.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define the state variables using ss.FloatArr
        self.define_states(
            ss.FloatArr('cfu_conc', dtype=ss.dtypes.float, label='Current CFU concentration'),
            ss.IntArr('cfu_num', dtype=int, label='Current number of CFUs'),
        )

        return

    def init_results(self):
        """
        Initialize the results to track CFU concentration and number.
        """
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Perform pre-initialization steps, including setting initial CFU concentrations.
        
        Args:
            sim (ss.Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with the starting CFU concentration.
        
        Args:
            sim (ss.Sim): The simulation instance.
        """
        # Set initial concentration and number of CFUs
        self.cfu_conc[sim.t.ti] = self.pars.init_cfu
        self.cfu_num[sim.t.ti] = self.pars.init_cfu * self.pars.volume
        return

    def update(self):
        """
        Update the CFU concentration and number based on decay and shedding rates.
        """
        sim = self.sim
        ti = self.t.ti
        p = self.pars
        
        # Calculate the effective decay rate per timestep
        effective_rate = p.decay_rate / tyd.day2year  # Convert decay rate to per timestep
        
        # Retrieve the previous CFU concentration
        if ti == 0:
            prev_cfu = p.init_cfu
        else:
            prev_cfu = self.results['cfu_conc'][ti - 1]
        
        # Update CFU concentration based on decay
        new_cfu_conc = prev_cfu * np.exp(-effective_rate * sim.dt)
        self.cfu_conc[ti] = new_cfu_conc
        
        # Update the number of CFUs
        self.cfu_num[ti] = new_cfu_conc * p.volume
        
        # Optionally, handle shedding from infectious agents (not implemented here)
        # Example:
        # shedding_cfu = p.shedding_rate * sim.people.infectious.sum()
        # self.cfu_conc[ti] += shedding_cfu
        
        return

    def update_results(self):
        """
        Record the current CFU concentration and number in the results.
        """
        self.results['cfu_conc'][self.t.ti]  = self.cfu_conc[self.t.ti]
        self.results['cfu_num'][self.t.ti]   = self.cfu_num[self.t.ti]
        return
