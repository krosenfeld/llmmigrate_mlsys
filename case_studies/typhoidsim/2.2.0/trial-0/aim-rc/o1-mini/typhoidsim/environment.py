
"""
Define environments compatible with the starsim library.
"""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Environmental Pool for tracking environmental CFUs.

    Args:
        pars (dict or ss.Pars, optional): Parameters for the environmental pool.
            - init_cfu (float): Initial CFU concentration in the environment (default 0.0).
            - decay_rate (float): Decay rate per day (fraction of CFUs that decay each day) (default 0.3).
            - volume (float): Volume of the environmental pool (e.g., in liters) (default 1.0).
            - acceptable_level (float): CFU/ml threshold for interventions (not used yet) (default 600.0).
            - transmission_rel_trans (float): Relative transmission multiplier targeted by interventions (default 1e-3).
            - transmission_shedding_rate (float): Shedding rate of infectious individuals into the environment (CFU/day) (default 1.0).
            - transmission_env2ppl_exposure_rate (ss.Dist): Distribution determining daily exposures from the environment to people (default ss.poisson(lam=2.0)).
        metadata (dict, optional): Metadata for input data (not used in this implementation).
        **kwargs: Additional parameters to update or override defaults.

    Results:
        - cfu_conc (float): Current CFU concentration in the environment.
        - cfu_num (int): Current number of CFUs in the environment (cfu_conc * volume).
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        
        # Define default parameters
        self.define_pars(
            init_cfu=0.0,                                   # Initial CFU concentration
            decay_rate=0.3,                                 # Decay rate per day
            volume=1.0,                                     # Volume of the environmental pool (e.g., liters)
            acceptable_level=600.0,                         # CFU/ml threshold (not used yet)
            transmission_rel_trans=1e-3,                    # Relative transmission multiplier
            transmission_shedding_rate=1.0,                 # Shedding rate (CFU/day) by infectious individuals
            transmission_env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Exposure rate distribution
        )
        
        # Update parameters with any provided arguments
        self.update_pars(pars, **kwargs)

        # Define Results for tracking
        self.init_results()
        
        # Initialize internal buffer for CFU concentration
        self.buffer_isteps = 2  # Length of the concentration buffer in timesteps
        self.cfu_conc_buffer = [self.pars.init_cfu] * self.buffer_isteps

        # Reference to the exposure rate distribution
        self.env2ppl_dist = self.pars.transmission_env2ppl_exposure_rate

        return

    def init_results(self):
        """Initialize Results for CFU concentration and number."""
        super().init_results()
        self.define_results(
            ss.Result(self.name, 'cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """Initialize the environmental pool with simulation information."""
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool at timestep 0
        return

    def init_env_pool(self, sim):
        """Set the initial CFU concentration and number."""
        self.results['cfu_conc'][sim.ti] = self.pars.init_cfu
        self.results['cfu_num'][sim.ti] = int(self.pars.init_cfu * self.pars.volume)
        return

    def update(self):
        """
        Update the CFU concentration based on decay and shedding from infectious individuals.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Determine the effective decay rate based on the simulation's timestep and unit
        if sim.pars.unit == 'day':
            effective_rate = p.decay_rate * sim.t.dt
        elif sim.pars.unit == 'week':
            effective_rate = p.decay_rate * sim.t.dt / 7
        elif sim.pars.unit == 'month':
            effective_rate = p.decay_rate * sim.t.dt / 30
        elif sim.pars.unit == 'year':
            effective_rate = p.decay_rate * sim.t.dt / 365
        else:
            # Default assumption: timestep is in days
            effective_rate = p.decay_rate * sim.t.dt

        # Retrieve previous CFU concentration
        if ti == 0:
            prev_cfu = p.init_cfu
        else:
            prev_cfu = self.results['cfu_conc'][ti-1]

        # Calculate new CFU concentration after decay
        new_cfu = prev_cfu * np.exp(-effective_rate)

        # Calculate shedding from infectious individuals
        infectious_count = 0
        for disease in sim.diseases.values():
            if hasattr(disease, 'infectious'):
                infectious_count += disease.infectious.sum()
        
        shedding = p.transmission_shedding_rate * infectious_count * sim.t.dt  # CFU/shedding_day * infectious count * dt
        new_cfu += shedding

        # Ensure CFU concentration does not go negative
        new_cfu = max(new_cfu, 0.0)

        # Update Results
        self.results['cfu_conc'][ti] = new_cfu
        self.results['cfu_num'][ti] = int(new_cfu * p.volume)

        return

    def update_results(self):
        """
        Update Results entries. In this implementation, the update is handled in the `update` method.
        Additional processing can be added here if necessary.
        """
        # No additional processing required as results are updated in the `update` method
        return

    def finalize(self):
        """Finalize the module after simulation run."""
        super().finalize()
        # Perform any final calculations or clean-ups if necessary
        return
