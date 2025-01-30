
"""
Define environments for starsim v2.2.0
"""

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool with default parameters and update with any provided parameters.
        """
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        
        # Define default parameters using ss.Parameters
        self.default_pars = ss.Parameters({
            'init_cfu': 0,            # Initial level of CFUs in the environment.
            'decay_rate': 0.3,        # Decay rate of environmental CFUs per day.
            'volume': 1,              # Assumed volume of the environmental pool.
            'acceptable_level': 600,  # CFU/volume, usually expressed in CFU/ml.
            'transmission': ss.Parameters({
                'rel_trans': 1e-3,     # Long-cycle exposure multiplier.
                'shedding_rate': 1.0,  # Rate at which infectious individuals shed CFUs per day.
                'env2ppl_exposure_rate': ss.distributions.Poisson(lam=2.0),  # Poisson rate for daily exposures.
            }),
        })
        
        # Update parameters with any provided overrides
        self.update_pars(pars, **kwargs)

        # Initialize state variables
        self.sv = typ.StateVariables(self.name)

        # Length of the concentration buffer in integer number of timesteps
        self.buffer_isteps = 2

    def init_results(self):
        """
        Initialize the results tracking for CFU concentration and number.
        """
        npts = self.sim.npts
        self.results += [
            ss.Result(name='cfu_conc', size=npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(name='cfu_num', size=npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]

    def init_pre(self, sim):
        """
        Perform initialization steps before the simulation starts.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)

    def init_svs(self):
        """
        Initialize state variables for CFU concentration and buffer.
        """
        npts = self.sim.npts

        self.sv += [
            typ.StateVariable(self.name, "cfu_conc", npts, dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with the initial CFU concentration.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the history buffer
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu    # Set initial CFU concentration

    def update(self):
        """
        Update the environmental CFU concentration based on decay and shedding.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate the effective decay rate transformed to the simulation's time scale
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # Convert daily rate to simulation's time scale

        # Retrieve the previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Update the current CFU concentration with exponential decay
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        # Note: Add contributions from shedding and other sources if applicable in the future

    def update_results(self):
        """
        Record the current CFU concentration and number into the results.
        """
        ti = self.sim.ti
        previous_ti = ti - 1 if ti > 0 else 0  # Ensure we don't go below timestep 0

        self.results['cfu_conc'][ti] = self.sv.cfu_conc[previous_ti]
        self.results['cfu_num'][ti] = int(self.sv.cfu_conc[previous_ti] * self.pars.volume)
