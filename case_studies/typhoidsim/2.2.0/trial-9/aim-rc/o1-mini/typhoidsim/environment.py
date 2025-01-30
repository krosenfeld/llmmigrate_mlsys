
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    """
    EnvironmentalPool module for tracking CFU concentration and number in the environment.
    
    Args:
        init_cfu (float): Initial level of CFUs in the environment.
        decay_rate (float): Decay rate of environmental CFUs per time unit (e.g., per year).
        volume (float): Volume of the environmental pool (e.g., ml).
        acceptable_level (float): CFU/volume representing acceptable level (not currently used).
        transmission (dict): Transmission parameters, including:
            rel_trans (float): Relative transmission multiplier.
            shedding_rate (float): Rate at which infectious people shed CFUs to the environment.
            env2ppl_exposure_rate (Dist): Distribution determining exposure rates from environment to people.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0.0,                   # Initial level of CFUs in the environment.
            decay_rate=0.3,                 # Decay rate of environmental CFUs per time unit.
            volume=1.0,                     # Volume of the environmental pool (e.g., ml).
            acceptable_level=600.0,         # CFU/ml, not currently used
            transmission=ss.Pars(
                rel_trans=1e-3,             # Relative transmission multiplier
                shedding_rate=1.0,          # Shedding rate per time unit
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson distribution for exposures
            ),
        )
        self.update_pars(pars, **kwargs)
    
    def init_results(self):
        """
        Initialize the simulation results for CFU concentration and number.
        """
        npts = len(self.sim.t.timevec)
        self.define_results(
            ss.Result(name='cfu_conc', label='Current CFU concentration', shape=npts, dtype=float, scale=False),
            ss.Result(name='cfu_num', label='Current number of CFUs', shape=npts, dtype=int, scale=False),
        )
        return
    
    def init_post(self):
        """
        Initialize the environmental pool with initial CFU levels after all modules are set up.
        """
        super().init_post()
        # Initialize the environmental pool with initial CFU levels
        self.results.cfu_conc[0] = self.pars.init_cfu
        self.results.cfu_num[0] = self.pars.init_cfu * self.pars.volume
        return
    
    def step(self):
        """
        Perform a simulation step to update CFU concentration based on decay, shedding, and exposures.
        """
        sim = self.sim
        ti = self.t.ti
    
        if ti == 0:
            # Initial step; already initialized
            new_cfu = self.pars.init_cfu
        else:
            # Retrieve previous CFU concentration
            prev_cfu = self.results.cfu_conc[ti - 1]
    
            # Apply decay
            decay_rate = self.pars.decay_rate
            new_cfu = prev_cfu * np.exp(-decay_rate * sim.t.dt)
    
            # Add shedding from infectious people
            shedding_rate = self.pars.transmission.shedding_rate
            shedding = shedding_rate * sim.people.infected.sum() * sim.t.dt
            new_cfu += shedding
    
            # Apply exposures from environment to people
            env2ppl_exposure_dist = self.pars.transmission.env2ppl_exposure_rate
            exposures = env2ppl_exposure_dist.rvs(n=1)[0]
            if exposures > 0 and len(sim.people.susceptible.uids):
                # Randomly select susceptible individuals for exposure
                exposed_uids = sim.dists.choice(a=sim.people.susceptible.uids).rvs(n=exposures)
    
                # Determine infections based on relative transmission
                rel_trans = self.pars.transmission.rel_trans
                infections = ss.bernoulli(p=rel_trans).filter(exposed_uids)
    
                # Apply infections to all relevant disease modules
                for disease in sim.diseases.values():
                    if hasattr(disease, 'set_prognoses'):
                        disease.set_prognoses(infections)
    
        # Store the new CFU concentration
        self.new_cfu = new_cfu
        return
    
    def update_results(self):
        """
        Update the simulation results with the new CFU concentration and number.
        """
        # Update the results with the new CFU concentration and number
        self.results.cfu_conc[self.ti] = self.new_cfu
        self.results.cfu_num[self.ti] = self.new_cfu * self.pars.volume
        return
