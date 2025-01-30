
"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Environmental pool for typhoid transmission.

    Args:
        name (str): Name of the environmental module.
        pars (dict): Parameters for the environmental pool.
            init_cfu (float): Initial CFU concentration in the environment.
            decay_rate (float): Decay rate of environmental CFUs per day.
            volume (float): Volume of the environmental pool.
            acceptable_level (float): CFU/volume threshold (currently unused).
            transmission (dict): Transmission parameters.
                rel_trans (float): Relative transmissibility multiplier.
                shedding_rate (float): Rate at which infectious agents shed CFUs into the environment (per day).
                env2ppl_exposure_rate (Dist): Distribution determining daily environmental exposures (e.g., ss.poisson(lam=2.0)).
    """

    def __init__(self, name='environment', pars=None, metadata=None, **kwargs):
        super().__init__(name=name, pars=pars, metadata=metadata, **kwargs)
        
        # Define default parameters
        self.define_pars(
            init_cfu=0.0,            # Initial CFU concentration in the environment
            decay_rate=0.3,          # Decay rate per day
            volume=1.0,              # Volume of the environmental pool
            acceptable_level=600.0,  # CFU/volume threshold (unused)
            transmission=ss.Pars(
                rel_trans=1e-3,                  # Relative transmissibility multiplier
                shedding_rate=1.0,               # Shedding rate per day (currently unused)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Environmental exposure rate
            ),
        )
        self.update_pars(pars, **kwargs)
        
        # Define state variables as FloatArr
        self.cfu_conc = ss.FloatArr(name='cfu_conc', label='Current CFU concentration', dtype=float)
        self.cfu_conc_buffer = ss.FloatArr(name='cfu_conc_buffer', label='CFU concentration buffer', dtype=float, shape=self.buffer_isteps)
        
        # Buffer size: number of past timesteps to remember
        self.buffer_isteps = 2
        return
    
    def init_results(self):
        """
        Initialize results for the environmental pool.
        """
        npts = self.sim.t.npts
        self.results += [
            ss.Result(name='cfu_conc', shape=npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(name='cfu_num', shape=npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return
    
    def init_pre(self, sim):
        """ 
        Pre-initialize state variables and set initial CFU concentrations.
        
        Args:
            sim (Sim): The simulation object.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return
    
    def init_svs(self):
        """
        Initialize state variable arrays.
        """
        # Initialize the CFU concentration buffer with initial CFUs
        self.cfu_conc_buffer[:] = self.pars.init_cfu
        
        # Initialize current CFU concentration
        ti = self.sim.t.ti
        self.cfu_conc[ti] = self.pars.init_cfu
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool concentration at the current timestep.
        
        Args:
            sim (Sim): The simulation object.
        """
        ti = sim.t.ti
        self.cfu_conc_buffer[ti % self.buffer_isteps] = self.pars.init_cfu
        self.cfu_conc[ti] = self.pars.init_cfu
        return
    
    def update(self):
        """
        Update the CFU concentration based on decay rate and potential shedding.
        """
        sim = self.sim
        ti = sim.t.ti
        p = self.pars

        # Determine the effective decay rate per timestep based on time unit
        unit = sim.t.unit
        dt = sim.t.dt
        
        if unit == 'day':
            effective_rate = p.decay_rate * dt
        elif unit == 'year':
            effective_rate = p.decay_rate * dt / 365.0
        elif unit == 'month':
            effective_rate = p.decay_rate * dt / 30.0
        elif unit == 'week':
            effective_rate = p.decay_rate * dt / 7.0
        else:
            effective_rate = p.decay_rate * dt  # Default assumption

        # Get previous CFU concentration from buffer
        buffer_index = ti % self.buffer_isteps
        prev_cfu = self.cfu_conc_buffer[buffer_index]

        # Decay CFU concentration
        new_cfu_conc = prev_cfu * np.exp(-effective_rate)
        self.cfu_conc[ti] = new_cfu_conc

        # Update the buffer with the new CFU concentration
        buffer_next_index = (ti + 1) % self.buffer_isteps
        self.cfu_conc_buffer[buffer_next_index] = new_cfu_conc

        # Optionally, implement shedding and exposure here
        # Example:
        # shedding = p.transmission.shedding_rate * sim.people.infectious.count()
        # exposures = p.transmission.env2ppl_exposure_rate.rvs()
        # self.cfu_conc[ti] += shedding
        # self.cfu_conc[ti] = max(0, self.cfu_conc[ti] - exposures)
        
        return

    def update_results(self):
        """
        Update the results arrays with current CFU concentration and number.
        """
        sim = self.sim
        ti = sim.t.ti
        
        # Record current CFU concentration
        self.results['cfu_conc'][ti] = self.cfu_conc[ti]
        
        # Record current number of CFUs
        self.results['cfu_num'][ti] = int(self.cfu_conc[ti] * self.pars.volume)
        
        return
