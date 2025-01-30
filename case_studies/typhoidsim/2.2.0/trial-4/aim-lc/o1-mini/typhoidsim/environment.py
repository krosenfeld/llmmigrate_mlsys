
"""
Define environments
"""

import numpy as np
import sciris as sc
import starsim as ss

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Module):
    """
    EnvironmentalPool module for managing environmental CFUs.

    Args:
        init_cfu (float): Initial level of CFUs in the environment.
        decay_rate (float): Decay rate of environmental CFUs per day.
        volume (float): Volume of the environmental pool. Units TBD: e.g., CFU/ml.
        acceptable_level (float): CFU/volume, not used currently.
        transmission (dict): Transmission parameters:
            rel_trans (float): Relative transmission multiplier from environment.
            shedding_rate (float): Rate at which infectious individuals shed CFUs into environment (per day).
            env2ppl_exposure_rate (str): Distribution name for number of environmental exposures per day (e.g., 'poisson').
            dist_pars (dict): Parameters for the exposure distribution (e.g., {'lam': 2.0}).
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(name='EnvironmentalPool')

        # Define parameters with defaults
        self.define_pars(
            init_cfu=0.0,
            decay_rate=0.3,
            volume=1.0,
            acceptable_level=600.0,
            transmission=ss.Pars(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define states
        self.define_states(
            ss.FloatArr('cfu_conc', label='Current CFU Concentration', default=self.pars.init_cfu),
            ss.FloatArr('cfu_conc_buffer', label='CFU Concentration Buffer', default=self.pars.init_cfu, dtype=ss.dtypes.float),
        )

        # Initialize buffer length
        self.buffer_isteps = 2  # Number of buffer steps for concentration

        # Define results
        self.define_results(
            ss.Result('cfu_conc', dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', dtype=int, scale=False, label='Current number of CFUs'),
        )

        return

    def init_post(self):
        """Initialize the environmental pool concentration."""
        self.cfu_conc_buffer[:] = self.pars.init_cfu  # Initialize buffer with initial CFU
        self.cfu_conc[self.sim.ti] = self.pars.init_cfu  # Initialize current concentration
        return

    def step(self):
        """Update environmental CFU concentration based on decay, shedding, and exposures."""
        sim = self.sim
        ti = sim.ti
        p = self.pars.transmission

        # Determine effective decay rate based on simulation time unit
        if sim.pars.unit == 'day':
            effective_decay = p.decay_rate
        else:
            effective_decay = p.decay_rate / tyd.day2year  # Adjust decay rate per timestep unit

        # Retrieve previous CFU concentration from buffer
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]

        # Apply decay to CFUs
        decayed_cfu = prev_cfu * np.exp(-effective_decay * sim.pars.dt)

        # Add CFUs shed by infectious individuals
        total_shedding = p.shedding_rate * sim.diseases.infectious.sum() * sim.pars.dt
        decayed_cfu += total_shedding

        # Calculate new CFUs from environmental exposures
        exposures_per_person = p.env2ppl_exposure_rate.rvs(n=len(sim.people))
        exposure_cfu = exposures_per_person * p.rel_trans
        total_exposure_cfu = exposure_cfu.sum()
        decayed_cfu += total_exposure_cfu

        # Update the CFU concentration buffer
        self.cfu_conc_buffer[ti % self.buffer_isteps] = decayed_cfu

        # Update the current CFU concentration
        self.cfu_conc[ti] = decayed_cfu

        return

    def update_results(self):
        """Update results with current CFU concentration and total CFUs."""
        sim = self.sim
        ti = sim.ti
        p = self.pars.transmission

        # Record current CFU concentration
        self.results['cfu_conc'][ti] = self.cfu_conc[ti]

        # Record total number of CFUs based on volume
        self.results['cfu_num'][ti] = int(self.cfu_conc[ti] * self.pars.volume)

        return
