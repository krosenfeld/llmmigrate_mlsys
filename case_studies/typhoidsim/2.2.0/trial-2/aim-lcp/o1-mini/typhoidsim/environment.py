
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
    EnvironmentalPool is a demographics module that manages the concentration of
    colony-forming units (CFUs) in the environment. It handles the initialization,
    decay, and tracking of CFUs over time, as well as transmission dynamics
    related to environmental exposure.
    
    Args:
        pars (dict or ss.Pars, optional): Parameters to initialize the EnvironmentalPool.
            If None, default parameters are used.
        metadata (dict, optional): Metadata associated with the demographic data.
        **kwargs: Additional parameters to update or override the defaults.
    
    **Parameters**:
        init_cfu (float): Initial level of CFUs in the environment.
        decay_rate (float): Decay rate of CFUs per day (init_cfu * exp(-decay_rate * t)).
        volume (float): Assumed volume of the environmental pool. Units to be defined.
        acceptable_level (float): CFU/volume threshold, usually expressed in CFU/ml (currently not used).
        transmission (ss.Pars): Nested parameters for transmission dynamics, including:
            rel_trans (float): Multiplier for long-cycle environmental exposure.
            shedding_rate (float): Rate at which infectious individuals shed CFUs into the environment (per day).
            env2ppl_exposure_rate (ss.Dist): Distribution governing daily exposures from environment to people.
    """
    
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs per day.
            volume=1,              # Assumed volume of the environmental pool.
            acceptable_level=600,  # CFU/volume threshold (currently not used).
            transmission=ss.Pars(
                rel_trans=1e-3,     # Multiplier for long-cycle environmental exposure.
                shedding_rate=1.0,  # Rate of CFU shedding into the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate for daily environmental exposures.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define states using Arr-based classes
        self.define_states(
            cfu_conc=ss.FloatArr(
                name='cfu_conc', 
                dtype=float, 
                label='Current CFU concentration'
            ),
            cfu_conc_buffer=ss.FloatArr(
                name='cfu_conc_buffer', 
                dtype=float, 
                size=self.buffer_isteps,
                label='CFU concentration buffer'
            ),
        )

        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        """
        Initialize results for tracking CFU concentration and count over time.
        """
        npts = self.sim.t.npts
        self.results += [
            ss.Result(
                name='cfu_conc', 
                label='Current CFU concentration', 
                dtype=float, 
                shape=npts, 
                scale=False, 
                module=self.name
            ),
            ss.Result(
                name='cfu_num', 
                label='Current number of CFUs', 
                dtype=int, 
                shape=npts, 
                scale=False, 
                module=self.name
            ),
        ]
        return

    def init_pre(self, sim):
        """
        Initialize the environmental pool with simulation information.
        
        Args:
            sim (ss.Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t=0
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental CFU concentration and buffer.
        
        Args:
            sim (ss.Sim): The simulation instance.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history buffer
        self.cfu_conc[sim.t.ti] = self.pars.init_cfu  # Fill initial conditions
        return

    def update(self):
        """
        Update the environmental CFU concentration based on decay and shedding.
        """
        sim = self.sim
        ti = sim.t.ti
        p = self.pars

        # Calculate the effective decay rate based on timestep
        effective_rate = p.decay_rate / tyd.day2year  # Convert decay rate to per timestep

        # Retrieve the previous CFU concentration from the buffer
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Apply decay to the previous concentration
        self.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)

        # TODO: Incorporate CFUs shed into the environment and subsequent exposures
        # Example:
        # shedded_cfu = sim.people.infectious.count() * p.shedding_rate
        # self.cfu_conc[ti] += shedded_cfu

        return

    def update_results(self):
        """
        Update the results with the current CFU concentration and count.
        """
        current_ti = self.sim.t.ti
        self.results['cfu_conc'][current_ti] = self.cfu_conc[current_ti - 1]
        self.results['cfu_num'][current_ti]  = self.cfu_conc[current_ti - 1] * self.pars.volume
        return
