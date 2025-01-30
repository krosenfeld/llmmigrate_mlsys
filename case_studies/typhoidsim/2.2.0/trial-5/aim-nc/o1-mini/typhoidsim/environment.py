
"""
Define environments
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        self.set_default_pars(
            init_cfu=0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,         # Decay rate of environmental CFUs per day.
            volume=1,               # Volume of the environmental pool. Units to be defined.
            acceptable_level=600,   # CFU/volume, typically expressed as CFU/ml.
            transmission={
                'rel_trans': 1e-3,  # Long-cycle exposure multiplier targeted by interventions.
                'shedding_rate': 1.0,  # Rate at which infectious individuals shed CFUs into the environment (per day).
                'env2ppl_exposure_rate': ss.Distributions.poisson(lam=2.0),  # Poisson rate for daily environmental exposures.
            },
        )
        self.update_pars(pars, **kwargs)

        # Initialize state variables
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in timesteps

    def set_default_pars(self, **default_pars):
        """Set default parameters using the Component's parameter setting method."""
        self.pars = ss.Parameters(default_pars)

    def initialize(self):
        """Initialize the component with simulation details."""
        self.init_state_variables()
        self.init_environment_pool()

    def init_state_variables(self):
        """
        Initialize StateVariable objects.
        """
        npts = self.sim.npts

        self.sv.add_variable(typ.StateVariable(self.name, "cfu_conc", npts, dtype=float))
        self.sv.add_variable(typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float))

    def init_environment_pool(self):
        """Initialize the environmental pool with initial CFU concentrations."""
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history buffer
        self.sv.cfu_conc[self.sim.ti] = self.pars.init_cfu  # Set initial concentration

    def setup_results(self):
        """Define the results to be tracked."""
        npts = self.sim.npts
        self.results = {
            'cfu_conc': ss.Results(name=self.name, var='cfu_conc', size=npts, dtype=float, scale=False, label='Current CFU concentration'),
            'cfu_num': ss.Results(name=self.name, var='cfu_num', size=npts, dtype=int, scale=False, label='Current number of CFUs'),
        }

    def run_pre_step(self):
        """Perform any necessary actions before each simulation step."""
        self.update_environment()

    def update_environment(self):
        """Update the environmental CFU concentration based on decay and shedding."""
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate per timestep
        effective_rate = p.decay_rate * sim.dt  # Assuming sim.dt is in days

        # Retrieve previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Update current CFU concentration with decay
        new_cfu = prev_cfu * np.exp(-effective_rate)
        self.sv.cfu_conc[ti] = new_cfu

        # Update the buffer with the new CFU concentration
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu

    def collect_results(self):
        """Store the current state variables into the results."""
        current_cfu = self.sv.cfu_conc[self.sim.ti]
        self.results['cfu_conc'][self.sim.ti] = current_cfu
        self.results['cfu_num'][self.sim.ti] = int(current_cfu * self.pars.volume)
