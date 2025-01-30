
"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    """
    EnvironmentalPool module for CFUs contributing to transmission.

    This module manages the environmental concentration of colony-forming units (CFUs),
    accounting for decay and potential contributions from infectious individuals.

    Args:
        pars (dict, optional): Dictionary of parameters to initialize the module.
        metadata (dict, optional): Additional metadata for the module.
        kwargs: Additional keyword arguments passed to `ss.Module`.
    """
    
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        
        # Define parameters with defaults
        self.define_pars(
            init_cfu=0.0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,           # Daily decay rate of environmental CFUs.
            volume=1.0,               # Volume of the environmental pool. Units: to be defined.
            acceptable_level=600,     # CFU/volume, usually expressed in CFU/ml (not used at the moment).
            transmission = ss.Pars(
                rel_trans=1e-3,        # Relative transmission multiplier for environmental exposure.
                shedding_rate=1.0,     # Rate at which infectious individuals shed CFUs into the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures from the environment.
            ),
        )
        
        # Update parameters with any provided arguments
        self.update_pars(pars, **kwargs)
        
        # Define state variables as FloatArr
        self.define_states(
            ss.FloatArr('cfu_conc', label='Current CFU Concentration'),            # Current concentration of CFUs.
            ss.FloatArr('cfu_conc_buffer', label='Concentration Buffer'),          # Buffer to store past concentration values.
        )
        
        # Internal buffer settings
        self.buffer_isteps = 2  # Length of the concentration buffer in integer timesteps.
        return
    
    def init_results(self):
        """
        Define and initialize the results to be recorded.
        """
        npts = self.sim.t.npts  # Total number of timesteps in the simulation.
        self.define_results(
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU Concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current Number of CFUs'),
        )
        return
    
    def init_pre(self, sim):
        """
        Perform pre-initialization steps before the simulation starts.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)
        return
    
    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with initial CFU concentrations.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        # Initialize the concentration buffer with the initial CFU value.
        self.cfu_conc_buffer[:] = self.pars.init_cfu
        
        # Set the initial concentration at timestep 0.
        self.cfu_conc[sim.t.ti] = self.pars.init_cfu
        return
    
    def step(self):
        """
        Update the environmental CFU concentration for the current timestep.
        
        This involves applying decay to the existing concentration and potentially adding
        new CFUs from shedding (to be implemented as needed).
        """
        sim = self.sim
        ti = sim.t.ti
        p = self.pars
        
        # Calculate the effective decay rate based on the simulation's timestep.
        # Assuming 'decay_rate' is per day and 'sim.t.dt' is in days.
        effective_rate = p.decay_rate * sim.t.dt
        
        # Retrieve the previous CFU concentration from the buffer.
        buffer_index = ti % self.buffer_isteps
        prev_cfu = self.cfu_conc_buffer[buffer_index]
        
        # Apply decay to the previous concentration.
        new_cfu = prev_cfu * np.exp(-effective_rate)
        self.cfu_conc[ti] = new_cfu
        
        # Update the buffer with the new concentration.
        self.cfu_conc_buffer[buffer_index] = new_cfu
        
        # TODO: Incorporate shedding from infectious individuals and exposures to susceptible individuals.
        # Example:
        # shedding = p.shedding_rate * np.sum(sim.people.infected.sharing_rate)
        # exposure_events = p.env2ppl_exposure_rate.rvs()
        # self.cfu_conc[ti] += shedding - exposure_events
        
        return
    
    def update_results(self):
        """
        Record the current environmental CFU concentrations into the results.
        """
        ti = self.sim.t.ti
        
        # Record the current CFU concentration.
        self.results['cfu_conc'][ti] = self.cfu_conc[ti]
        
        # Record the current number of CFUs based on volume.
        self.results['cfu_num'][ti] = self.cfu_conc[ti] * self.pars.volume
        return
