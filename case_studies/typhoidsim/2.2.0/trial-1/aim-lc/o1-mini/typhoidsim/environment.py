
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
    A module for tracking environmental contamination with colony-forming units (CFUs).

    Args:
        pars (dict or ss.Pars, optional): Parameters for the environmental pool.
        metadata (dict, optional): Metadata about the parameters.
        kwargs: Additional parameter overrides.

    Parameters:
        init_cfu (float): Initial level of CFUs in the environment.
        decay_rate (float): Decay rate of environmental CFUs in fraction per day.
        volume (float): Assumed volume of the environmental pool (e.g., CFU/ml).
        acceptable_level (float): CFU/volume, used with environmental monitor intervention.
        transmission (ss.Pars): Nested parameters for transmission dynamics.
            rel_trans (float): Long-cycle exposure multiplier, targeted by interventions.
            shedding_rate (float): Rate at which infectious people shed CFUs into the environment (per day).
            env2ppl_exposure_rate (ss.Dist): Poisson distribution determining daily exposures from the environment.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()

        # Define parameters
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment
            decay_rate=0.3,        # Decay rate of environmental CFUs in fraction per day
            volume=1,              # Assumed volume of the environmental pool (e.g., CFU/ml)
            acceptable_level=600,  # CFU/volume, used with environmental monitor intervention
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure multiplier, targeted by interventions
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),   # Poisson rate for daily exposures from environment
            ),
        )

        # Update parameters with user-supplied values
        self.update_pars(pars, **kwargs)

        # Define the state arrays using FloatArr
        self.define_states(
            ss.FloatArr('cfu_conc', dtype=float, label='Current CFU concentration'),
            ss.FloatArr('cfu_conc_buffer', dtype=float, label='Concentration Buffer'),
        )

        # Additional attributes
        self.buffer_isteps = 2  # Length of the concentration buffer in integer timesteps

        return

    def init_results(self):
        """
        Initialize the results tracked by this module.
        """
        npts = self.sim.npts
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize the module with simulation information.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental CFU concentration.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history buffer
        self.cfu_conc[sim.ti] = self.pars.init_cfu     # Set initial concentration
        return

    def update(self):
        """
        Update the environmental CFU concentration based on decay and shedding.
        """
        p = self.pars
        sim = self.sim
        ti = sim.ti

        # Calculate effective decay rate (transforming daily rate to yearly rate if needed)
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # Assuming tyd.day2year converts days to years

        # Get previous concentration from buffer
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Update current concentration with decay
        self.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)

        # TODO: Incorporate shedding and exposure dynamics
        # Example:
        # shedding = self.sim.diseases.some_infection_module.infectious_agents * p.shedding_rate
        # self.cfu_conc[ti] += shedding * sim.dt
        # exposures = p.env2ppl_exposure_rate.rvs()
        # self.sim.people.receive_exposures(exposures)

        return

    def update_results(self):
        """
        Update the simulation results based on the current concentration.
        """
        sim = self.sim
        ti = sim.ti

        # Store last step's concentration
        self.results['cfu_conc'][ti] = self.cfu_conc[ti-1]

        # Calculate CFU number by multiplying concentration and volume
        self.results['cfu_num'][ti] = self.cfu_conc[ti-1] * self.pars.volume

        return
