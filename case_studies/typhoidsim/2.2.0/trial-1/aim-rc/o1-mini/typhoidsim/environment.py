
"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    """
    EnvironmentalPool manages the concentration of colony-forming units (CFUs) in the environment.

    Args:
        pars (dict or ss.Pars): Parameters for the environmental pool.
        metadata (dict): Metadata about the parameters (optional).
        kwargs (dict): Additional parameters to override defaults.

    Parameters:
        init_cfu (float): Initial concentration of CFUs in the environment.
        decay_rate (float): Decay rate of CFUs per day (init_cfu * exp(-decay_rate * t)).
        volume (float): Assumed volume of the environmental pool. Units to be defined (e.g., CFU/ml).
        acceptable_level (float): CFU/volume threshold (not used currently).
        transmission (dict or ss.Pars): Transmission-related parameters:
            rel_trans (float): Relative transmission multiplier, targeted by interventions.
            shedding_rate (float): Rate at which infectious people shed CFUs into the environment (per day).
            env2ppl_exposure_rate (ss.Dist): Poisson distribution determining the daily number of exposures from environment to people.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Define default parameters
        self.define_pars(
            init_cfu=0.0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,           # Decay rate of environmental CFUs per day.
            volume=1.0,               # Assumed volume of the environmental pool.
            acceptable_level=600.0,   # CFU/volume threshold (not used currently).
            transmission=ss.Pars(     # Transmission-related parameters.
                rel_trans=1e-3,        # Relative transmission multiplier, targeted by interventions.
                shedding_rate=1.0,     # Rate at which infectious people shed CFUs into the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for environmental exposure.
            ),
        )
        # Update parameters with user inputs
        self.update_pars(pars, **kwargs)

        # Define state arrays using starsim's FloatArr
        self.cfu_conc = ss.FloatArr(name='cfu_conc', label='Current CFU concentration')
        self.cfu_conc_buffer = ss.FloatArr(name='cfu_conc_buffer', label='CFU concentration buffer')

        # Define buffer length in timesteps
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps

        return

    def init_results(self):
        """Initialize the results for CFU concentration and number."""
        self.results += [
            ss.Result(name='cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(name='cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """Initialize the environmental pool with simulation information."""
        super().init_pre(sim)
        self.init_state_variables()
        self.init_env_pool(sim)
        return

    def init_state_variables(self):
        """Initialize state variables."""
        # Initialize the buffer with initial CFU concentration
        self.cfu_conc_buffer[:] = self.pars.init_cfu
        # Set the initial concentration for the first timestep
        self.cfu_conc[self.sim.t.ti] = self.pars.init_cfu
        return

    def init_env_pool(self, sim):
        """Initializes the environmental pool."""
        # Initialize buffer
        self.cfu_conc_buffer[:] = self.pars.init_cfu
        # Initialize current concentration
        self.cfu_conc[self.sim.t.ti] = self.pars.init_cfu
        return

    def update(self):
        """Update environmental CFU concentrations based on decay and shedding rate."""
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Compute effective decay rate for this timestep
        effective_decay = p.decay_rate * sim.dt  # decay_rate is per day, sim.dt is days

        # Retrieve previous concentration from buffer
        buffer_step = ti % self.buffer_isteps
        prev_cfu = self.cfu_conc_buffer[buffer_step]

        # Apply decay
        new_cfu = prev_cfu * np.exp(-effective_decay)

        # Apply shedding from infectious agents
        # Assuming that disease modules have 'infected' state and 'transmission' parameters
        for disease in self.sim.diseases:
            if hasattr(disease, 'transmission'):
                shedding_rate = disease.pars.transmission.shedding_rate
                n_infected = disease.states.infected.sum()
                shedding = shedding_rate * n_infected * sim.dt
                new_cfu += shedding

        # Update current concentration
        self.cfu_conc[ti] = new_cfu

        # Update buffer for the next step
        self.cfu_conc_buffer[buffer_step] = new_cfu

        return

    def update_results(self):
        """Update the results based on the current CFU data."""
        ti = self.sim.ti
        if ti == 0:
            # For the first timestep, there's no previous data
            self.results['cfu_conc'][ti] = self.cfu_conc[ti]
            self.results['cfu_num'][ti] = int(self.cfu_conc[ti] * self.pars.volume)
        else:
            # Assign previous timestep's concentration
            self.results['cfu_conc'][ti] = self.cfu_conc[ti-1]
            self.results['cfu_num'][ti] = int(self.cfu_conc[ti-1] * self.pars.volume)
        return
