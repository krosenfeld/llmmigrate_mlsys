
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
    def __init__(self, pars=None, metadata=None, **kwargs):
        # Define default parameters using ss.Pars
        default_pars = ss.Pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs per day.
            volume=1,              # Volume of the environmental pool (units to be defined).
            acceptable_level=600,  # CFU/volume, typically CFU/ml (not used currently).
            transmission=ss.Pars(
                rel_trans=1e-3,    # Long-cycle exposure multiplier targeted by interventions.
                shedding_rate=1.0, # Rate at which infectious individuals shed CFUs into the environment (per day).
                env2ppl_exposure_rate=ss.distributions.Poisson(lam=2.0),  # Daily exposure rate for environmental route.
            ),
        )

        # Merge default parameters with user-provided parameters
        self.pars = ss.Pars(default_pars, pars or {}, **kwargs)

        # Initialize the base Module with parameters and metadata
        super().__init__(pars=self.pars, metadata=metadata)

        # Initialize state variables
        self.sv = typ.StateVariables(self.name)

        # Length of the concentration buffer in integer number of timesteps
        self.buffer_isteps = 2

    def init_results(self):
        """
        Initialize results tracking.
        """
        npts = self.sim.npts
        self.results = sc.objdict({
            'cfu_conc': ss.Result(
                name=self.name,
                field='cfu_conc',
                size=npts,
                dtype=float,
                scale=False,
                label='Current CFU concentration'
            ),
            'cfu_num': ss.Result(
                name=self.name,
                field='cfu_num',
                size=npts,
                dtype=int,
                scale=False,
                label='Current number of CFUs'
            ),
        })

    def init_pre(self, sim):
        """
        Initialize module before the simulation starts.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)

    def init_svs(self):
        """
        Initialize StateVariable objects.
        """
        npts = self.sim.npts

        # Add CFU concentration state variable
        self.sv.add(typ.StateVariable(
            name="cfu_conc",
            size=npts,
            dtype=float
        ))

        # Add CFU concentration buffer state variable
        self.sv.add(typ.StateVariable(
            name="cfu_conc_buffer",
            size=self.buffer_isteps,
            dtype=float
        ))

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with initial CFU concentrations.
        """
        initial_cfu = self.pars.init_cfu
        self.sv.cfu_conc_buffer[:] = initial_cfu  # Fill the history buffer
        self.sv.cfu_conc[sim.ti] = initial_cfu    # Set initial condition

    def update(self):
        """
        Update the environmental CFU concentration at each timestep.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate (converted to yearly rate if necessary)
        effective_rate = p.decay_rate / tyd.day2year  # Adjust based on simulation time unit

        # Retrieve previous CFU concentration from buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Update current CFU concentration with exponential decay
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)

        # TODO: Incorporate shedding into environment and additional dynamics if necessary

    def update_results(self):
        """
        Store the updated CFU concentrations into the results.
        """
        current_ti = self.sim.ti
        previous_ti = current_ti - 1

        # Ensure we're not accessing negative indices
        if previous_ti >= 0:
            self.results.cfu_conc[current_ti] = self.sv.cfu_conc[previous_ti]
            self.results.cfu_num[current_ti] = int(self.sv.cfu_conc[previous_ti] * self.pars.volume)
