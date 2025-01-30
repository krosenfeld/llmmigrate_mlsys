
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
    EnvironmentalPool is a demographics module that manages the concentration
    of colony-forming units (CFUs) in the environment. It tracks the decay of
    CFUs over time and handles transmission-related parameters.

    Args:
        pars (dict or ss.Pars, optional): Parameters to initialize the EnvironmentalPool.
            If None, default parameters are used.
        metadata (dict, optional): Metadata associated with the EnvironmentalPool.
        **kwargs: Additional keyword arguments to update parameters.

    Parameters:
        init_cfu (float): Initial level of CFUs in the environment.
        decay_rate (float): Decay rate of environmental CFUs (fraction decaying per day).
        volume (float): Assumed volume of the environmental pool. Units to be defined.
        acceptable_level (float): CFU/volume threshold, usually in CFU/ml. Not used currently.
        transmission (ss.Pars): Transmission-related parameters:
            - rel_trans (float): Multiplier for long-cycle exposure.
            - shedding_rate (float): Rate at which infectious individuals shed CFUs into the environment (per day).
            - env2ppl_exposure_rate (ss.Dist): Distribution for daily exposures from the environment to people.

    Attributes:
        cfu_conc (ss.FloatArr): Current CFU concentration in the environment.
        cfu_conc_buffer (ss.FloatArr): Buffer to store historical CFU concentrations.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps

        # Define parameters
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs (fraction per day)
            volume=1,               # Assumed volume of the environmental pool. Units: to be defined
            acceptable_level=600,  # CFU/volume threshold (not used currently)
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure multiplier
                shedding_rate=1.0,  # Shedding rate of infectious individuals (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Daily exposure rate from environment to people
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define state variables
        self.define_states(
            ss.FloatArr('cfu_conc', label='Current CFU concentration'),
            ss.FloatArr('cfu_conc_buffer', size=self.buffer_isteps, label='CFU concentration buffer'),
        )

        return

    def init_results(self):
        """
        Initialize results for CFU concentration and number of CFUs.
        """
        npts = self.sim.npts
        self.results += [
            ss.Result('cfu_conc', npts=npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', npts=npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """
        Perform pre-initialization steps, including setting up the concentration buffer
        and initializing the environmental CFU concentration.

        Args:
            sim (ss.Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_concentration_buffer()
        self.init_env_pool()
        return

    def init_concentration_buffer(self):
        """
        Initialize the CFU concentration buffer with the initial CFU level.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history
        return

    def init_env_pool(self):
        """
        Initialize the environmental CFU concentration at the first timestep.
        """
        self.cfu_conc[self.sim.ti] = self.pars.init_cfu     # Fill initial conditions
        return

    def update(self):
        """
        Update the environmental CFU concentration by applying decay. This method should
        be called at each timestep to simulate the decay of CFUs in the environment.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate based on the simulation timestep
        change_rate = p.decay_rate
        effective_rate = (change_rate / tyd.day2year)  # Transform to yearly rate

        # Retrieve the previous CFU concentration from the buffer
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Apply decay to the CFU concentration
        self.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)  # CFUs decay over time

        # TODO: Implement shedding into the environment and exposure to people
        return

    def update_results(self):
        """
        Update the results for CFU concentration and number of CFUs based on the previous timestep.
        """
        sim = self.sim
        previous_ti = sim.ti - 1

        # Update CFU concentration and number based on the previous timestep
        self.results['cfu_conc'][sim.ti] = self.cfu_conc[previous_ti]
        self.results['cfu_num'][sim.ti] = self.cfu_conc[previous_ti] * self.pars.volume
        return
