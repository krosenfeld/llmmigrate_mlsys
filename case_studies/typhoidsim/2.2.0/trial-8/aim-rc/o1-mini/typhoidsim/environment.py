
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    """
    Environmental pool module for tracking colony-forming units (CFUs).
    
    Attributes:
        name (str): The name of the module.
        pars (ss.Pars): Parameters for the environmental pool.
        results (ss.Results): Results tracking for CFU concentration and number.
        cfu_conc_buffer (np.ndarray): Buffer to store previous CFU concentrations.
    """
    
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool module.
        
        Args:
            pars (dict or ss.Pars, optional): Parameters to initialize the module.
            metadata (dict, optional): Metadata for the module.
            kwargs: Additional keyword arguments passed to pars.
        """
        super().__init__()
        
        # Define parameters
        self.define_pars(
            init_cfu=0,                # Initial level of CFUs in the environment.
            decay_rate=0.3,            # Decay rate of CFUs per day (init_cfu*exp(-decay_rate*t))
            volume=1,                  # Volume of the environmental pool.
            acceptable_level=600,      # Threshold for acceptable CFU concentration (CFU/volume).
            transmission=ss.Pars(
                rel_trans=1e-3,                # Transmission multiplier for environmental exposure.
                shedding_rate=1.0,             # Shedding rate (CFU/day) by infectious individuals.
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Exposure rate from environment to people.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define result variables
        self.define_results(
            ss.Result('cfu_conc', shape=self.sim.npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  shape=self.sim.npts, dtype=int,   scale=False, label='Current number of CFUs'),
        )

        # Initialize buffer size
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        self.cfu_conc_buffer = np.zeros(self.buffer_isteps, dtype=float)  # Buffer to store past CFU concentrations

        return

    def init_pre(self, sim):
        """
        Pre-initialization steps before the simulation starts.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool with initial CFUs
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with initial CFU concentration.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu  # Initialize the buffer with initial CFUs
        self.results['cfu_conc'][sim.t.ti] = self.pars.init_cfu  # Set initial CFU concentration
        self.results['cfu_num'][sim.t.ti] = self.pars.init_cfu * self.pars.volume  # Set initial CFU number
        return

    def init_results(self):
        """
        Initialize the results tracking for the EnvironmentalPool.
        """
        super().init_results()
        self.define_results(
            ss.Result('cfu_conc', shape=self.sim.npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num',  shape=self.sim.npts, dtype=int,   scale=False, label='Current number of CFUs'),
        )
        return

    def step(self):
        """
        Perform one simulation step for the environmental pool.
        
        This involves:
            - Applying decay to CFUs.
            - Adding shedding from infectious individuals.
            - Exposing people to the environment and potentially infecting them.
        """
        sim = self.sim
        ti = sim.t.ti
        p = self.pars

        # Compute effective decay rate based on timestep unit (assuming sim.dt is in years)
        effective_rate = p.decay_rate / tyd.day2year  # Convert decay_rate to per-timestep rate

        # Retrieve previous CFU concentration from buffer
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Apply decay to CFUs
        current_cfu = prev_cfu * np.exp(-effective_rate * sim.dt)

        # Add shedding from infectious individuals
        shedding = p.transmission.shedding_rate * sim.people.infected.sum() * sim.dt / p.volume
        current_cfu += shedding

        # Update current CFU concentration in results
        self.results['cfu_conc'][ti] = current_cfu
        self.results['cfu_num'][ti]  = current_cfu * p.volume

        # Update buffer for next timestep
        self.cfu_conc_buffer[ti % self.buffer_isteps] = current_cfu

        # Handle exposures from environment to people
        exposure_rate = p.transmission.env2ppl_exposure_rate
        if isinstance(exposure_rate, ss.Dist):
            exposures = exposure_rate.rvs(sim.people.auids)
        else:
            errormsg = f'env2ppl_exposure_rate must be a distribution; got {type(exposure_rate)}'
            raise TypeError(errormsg)
        
        # Implement exposures to infect people
        for disease in self.sim.diseases.values():
            if isinstance(disease, ss.Infection):
                # Calculate infection probability based on exposure rate
                infection_prob = p.transmission.rel_trans * exposures / p.volume
                new_infections = ss.bernoulli(p=infection_prob).filter(sim.people.auids)
                disease.set_prognoses(new_infections)
        
        return

    def update_results(self):
        """
        Update result variables for the current timestep.
        """
        # Results are already updated in the step method.
        return
