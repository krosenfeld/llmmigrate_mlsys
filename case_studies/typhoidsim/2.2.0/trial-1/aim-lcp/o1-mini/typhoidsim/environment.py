
"""
Define environments
"""

import numpy as np

import sciris as sc
import starsim as ss

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    EnvironmentalPool is a demographics module that manages the environmental concentration of CFUs.
    
    It tracks the concentration of CFUs in the environment, applies decay over time,
    and receives shedding from infectious agents.

    Args:
        pars (dict or ss.Pars): Parameters for the EnvironmentalPool.
        metadata (dict, optional): Metadata for the EnvironmentalPool.
        **kwargs: Additional parameters.
    
    **Example**::
    
        import starsim as ss
        import typhoidsim.patterns as typ
        import typhoidsim.defaults as tyd
        
        # Define transmission parameters
        transmission_params = ss.Pars(
            rel_trans=1e-3,                # Relative transmission rate multiplier for environmental exposures
            shedding_rate=ss.poisson(lam=1.0),  # Poisson distribution for shedding rate: number of CFUs shed per day
            env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson distribution for daily exposures
        )
        
        # Initialize EnvironmentalPool
        env_pool = ss.EnvironmentalPool(
            init_cfu=1000,                # Initial CFU concentration
            decay_rate=0.3,               # Decay rate per day
            volume=1,                     # Volume of the environmental pool
            transmission=transmission_params,
        )
        
        # Create and run the simulation
        sim = ss.Sim(
            demographics=env_pool,
            diseases='sis',               # Assuming 'sis' is a valid disease module
            networks='random',            # Assuming 'random' is a valid network module
        ).run()
        
        # Plot the results
        sim.plot()
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        # Define parameters using the new define_pars method
        self.define_pars(
            init_cfu=0,                # Initial level of CFUs in the environment.
            decay_rate=0.3,            # Decay rate of environmental CFUs per day (CFUs * exp(-decay_rate * t))
            volume=1,                  # Assumed volume of the environmental pool. Units: to be defined.
            acceptable_level=600,      # CFU/volume, usually expressed in CFU/ml (not used at the moment).
            transmission=ss.Pars(
                rel_trans=1e-3,                # Relative transmission rate multiplier for environmental exposures.
                shedding_rate=ss.poisson(lam=1.0),  # Poisson distribution for shedding rate: CFUs shed per day.
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson distribution for daily exposures.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define results using the define_results method
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )

        # Define buffer steps
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        return

    def init_pre(self, sim):
        """ Initialize with sim information """
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t=0
        return

    def init_env_pool(self, sim):
        """ Initialize the environmental pool concentrations """
        # Initialize the buffer with the initial CFU concentration
        self.cfu_conc_buffer = ss.FloatArr('cfu_conc_buffer', np.empty(self.buffer_isteps, dtype=float))
        self.cfu_conc = ss.FloatArr('cfu_conc', np.empty(sim.npts, dtype=float))
        self.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the buffer with initial concentration
        self.cfu_conc[sim.ti] = self.pars.init_cfu     # Set the initial concentration
        return

    def step(self):
        """ Perform environmental concentration updates """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate based on the simulation timestep
        effective_decay = p.decay_rate * sim.dt  # Adjust decay rate for the timestep

        # Get the current buffer index
        buffer_idx = ti % self.buffer_isteps

        # Get previous concentration from buffer
        prev_cfu = self.cfu_conc_buffer[buffer_idx]

        # Apply decay
        decayed_cfu = prev_cfu * np.exp(-effective_decay)

        # Add shedding from infectious agents
        if hasattr(sim.diseases, 'infectious_uids'):
            shedding_values = p.transmission.shedding_rate.rvs(sim.diseases.infectious_uids)
            total_shedding = shedding_values.sum()
        else:
            total_shedding = 0

        # Update concentration with shedding
        new_cfu = decayed_cfu + total_shedding

        # Update the current concentration
        self.cfu_conc[ti] = new_cfu

        # Update the buffer with the new concentration
        self.cfu_conc_buffer[buffer_idx] = new_cfu

        return

    def update_results(self):
        """ Update the results from the current state variables """
        ti = self.sim.ti
        self.results['cfu_conc'][ti] = self.cfu_conc[ti]
        self.results['cfu_num'][ti] = int(self.cfu_conc[ti] * self.pars.volume)
        return
