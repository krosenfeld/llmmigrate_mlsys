
"""
Define environments compatible with the starsim library.
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Define environmental transmission dynamics, including CFU concentration and decay.
    
    This module tracks the concentration of colony-forming units (CFUs) in the environment,
    accounting for decay and shedding from infectious agents. It integrates with the starsim
    simulation framework, inheriting from ss.Demographics.
    
    Args:
        pars (dict, optional): Dictionary of parameters to override defaults. Key parameters include:
            - init_cfu (float): Initial level of CFUs in the environment (default: 0).
            - decay_rate (float): Daily decay rate of environmental CFUs as a fraction (default: 0.3).
            - volume (float): Volume of the environmental pool (default: 1).
            - acceptable_level (float): Acceptable CFU concentration threshold (default: 600). 
              *Note: Currently not utilized; intended for future interventions.*
            - transmission (dict): Nested dictionary specifying transmission parameters:
                - rel_trans (float): Relative transmission multiplier (default: 1e-3).
                - shedding_rate (float): Rate at which infectious agents shed CFUs per day (default: 1.0).
                - env2ppl_exposure_rate (ss.Dist): Distribution determining daily exposure rates from environment to people
                  (default: Poisson with λ=2.0).
        metadata (dict, optional): Additional metadata for parameters (default: None).
        **kwargs: Additional keyword arguments passed to ss.Demographics.
    
    Example:
        pool = EnvironmentalPool(pars={
            'init_cfu': 1000,
            'decay_rate': 0.3,
            'volume': 1.0,
            'acceptable_level': 600,
            'transmission': {
                'rel_trans': 1e-3,
                'shedding_rate': 1.0,
                'env2ppl_exposure_rate': ss.poisson(lam=2.0),
            },
        })
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        # Define default parameters
        self.define_pars(
            init_cfu=0.0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,          # Decay rate of environmental CFUs in fraction per day.
            volume=1.0,              # Assumed volume of the environmental pool. Units: e.g., mL
            acceptable_level=600,    # CFU/volume, usually expressed in CFU/ml (not used at the moment)
            transmission=ss.Pars(
                rel_trans=1e-3,         # Relative transmission multiplier.
                shedding_rate=1.0,      # Rate at which infectious people shed CFUs to the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate determining daily exposures.
            ),
        )
        # Update parameters with any provided overrides
        self.update_pars(pars, **kwargs)

        # Define state variables: cfu_conc, cfu_num, cfu_conc_buffer
        self.define_states(
            ss.FloatArr('cfu_conc', dtype=float, label='Current CFU concentration'),            # CFU concentration at current timestep
            ss.IntArr('cfu_num', dtype=int, label='Current number of CFUs'),                   # Total number of CFUs
            ss.FloatArr('cfu_conc_buffer', dtype=float, label='CFU concentration buffer'),      # Rolling buffer for CFU concentrations
        )

        self.buffer_isteps = 2  # Number of timesteps to buffer CFU concentration
        return

    def init_results(self):
        """
        Initialize simulation results for CFU concentration and number.
        """
        npts = self.sim.npts
        self.define_results(
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize the environmental pool with simulation information.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)
        self.init_buffer()
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool's CFU concentration.
        
        Sets initial concentration in buffer and current concentration.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill all buffer steps with initial CFU level
        self.cfu_conc[sim.ti] = self.pars.init_cfu    # Set initial CFU concentration at t=0
        return

    def init_buffer(self):
        """
        Initialize the concentration buffer with the initial CFU concentration.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu
        return

    def step(self):
        """
        Update environmental CFU concentration based on decay and shedding.
        
        This method is called at each simulation timestep.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Convert decay_rate per day to per timestep, based on sim.dt and sim.unit
        timestep_days = ss.time.convert_unit_to_days(sim.dt, sim.unit)
        effective_decay_rate = p.decay_rate * timestep_days  # Fraction of CFUs that decay in this timestep

        # Get the previous CFU concentration from the buffer
        buffer_index = ti % self.buffer_isteps
        prev_cfu = self.cfu_conc_buffer[buffer_index]

        # Apply decay
        new_cfu_conc = prev_cfu * np.exp(-effective_decay_rate)

        # Update the concentration buffer with the new concentration
        self.cfu_conc_buffer[buffer_index] = new_cfu_conc

        # Calculate total shedding from infectious agents
        n_infectious = self.sim.people['infectious'].sum()
        total_shedding = p.transmission.shedding_rate * n_infectious * sim.dt  # Total CFUs shed into environment

        # Increase cfu_conc by shedding contributions
        self.cfu_conc[ti] = new_cfu_conc + (total_shedding / p.volume)

        # Update cfu_num based on concentration and volume
        self.cfu_num[ti] = int(self.cfu_conc[ti] * p.volume)

        return

    def update_results(self):
        """
        Update simulation results with the current CFU concentration and number.
        """
        current_ti = self.sim.ti
        self.results['cfu_conc'][current_ti] = self.cfu_conc[current_ti]
        self.results['cfu_num'][current_ti] = self.cfu_num[current_ti]
        return

    def finalize(self):
        """
        Finalize the module, performing any necessary final computations.
        
        Currently, no additional finalization is performed, but this method is provided
        for future extensions.
        """
        super().finalize()
        # Example: Calculate cumulative CFUs if needed
        # self.define_results(ss.Result(...))
        return

    def to_json(self):
        """
        Export EnvironmentalPool parameters and results to JSON.
        
        Returns:
            dict: A JSON-compatible dictionary representation of the module.
        """
        out = super().to_json()
        # Additional information can be added here if required
        return out
