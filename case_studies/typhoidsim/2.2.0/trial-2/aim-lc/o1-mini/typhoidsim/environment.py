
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
    EnvironmentalPool is a demographics module that models the concentration of Colony Forming Units (CFUs)
    in the environment. It handles the initialization, updating, and result tracking of environmental CFUs,
    considering factors like decay rate and population shedding.
    """
    
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize the EnvironmentalPool with default parameters and update with any provided parameters.

        Args:
            pars (dict or ss.Pars): Parameters for the EnvironmentalPool.
            metadata (dict): Optional metadata about the data contained within the module.
            kwargs (dict): Additional parameters to update defaults.
        """
        super().__init__()
        self.define_pars(
            init_cfu=0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,         # Decay rate of CFUs per day (init_cfu * exp(-decay_rate * t))
            volume=1,               # Assumed volume of the environmental pool. Units: to be defined.
            acceptable_level=600,   # CFU/volume, usually expressed in CFU/ml (not used at the moment).
            transmission=ss.Pars(
                rel_trans=1e-3,                        # Long-cycle exposure multiplier.
                shedding_rate=1.0,                     # Rate at which infectious people shed CFUs to the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures to the environment.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Initialize StateVariables to track internal state
        self.sv = typ.StateVariables(self.name)

        # Buffer settings for environmental CFU concentration
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        """
        Initialize results for environmental CFU concentration and number.
        """
        self.define_results(
            ss.Result(
                name='cfu_conc',
                label='Current CFU concentration',
                dtype=float,
                shape=self.sim.npts,
                scale=False
            ),
            ss.Result(
                name='cfu_num',
                label='Current number of CFUs',
                dtype=int,
                shape=self.sim.npts,
                scale=False
            ),
        )
        return

    def init_pre(self, sim):
        """
        Initialize pre-simulation steps, including state variables and the initial environmental pool.

        Args:
            sim (ss.Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return

    def init_svs(self):
        """
        Initialize state variables for tracking CFU concentrations.
        """
        npts = self.sim.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc", npts, dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with the initial CFU concentration.

        Args:
            sim (ss.Sim): The simulation instance.
        """
        # Fill the concentration buffer with the initial CFU concentration
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        # Set the initial CFU concentration at the current timestep
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu
        return

    def update(self):
        """
        Update the environmental CFU concentration for the current timestep considering decay.
        """
        sim = self.sim
        ti = self.sim.ti
        p = self.pars
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)  # Convert to yearly rate

        # Retrieve the previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        # Apply decay to update the current CFU concentration
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def update_results(self):
        """
        Update the simulation results with the current CFU concentration and number.
        """
        # Record the CFU concentration from the previous timestep
        self.results.cfu_conc[self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1]
        # Calculate and record the number of CFUs based on the concentration and volume
        self.results.cfu_num[self.sim.ti] = self.sv.cfu_conc[self.sim.ti - 1] * self.pars.volume
        return
