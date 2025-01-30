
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
    """
    EnvironmentalPool: A module to track environmental CFU concentrations,
    applying decay and handling shedding from infectious agents.
    
    Args:
        pars (dict or ss.Pars, optional): Parameters to initialize the pool.
            - init_cfu (float): Initial level of CFUs in the environment.
            - decay_rate (float): Decay rate per day.
            - volume (float): Environmental volume.
            - acceptable_level (float): CFU/volume acceptable (not implemented yet).
            - transmission (dict or ss.Pars): Transmission-related parameters.
                - rel_trans (float): Environment transmission multiplier.
                - shedding_rate (float): Rate at which infectious agents shed CFUs per day.
                - env2ppl_exposure_rate (ss.Dist): Distribution for exposure rate.
    """
    
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars, metadata, **kwargs)
        
        # Define parameter defaults
        self.define_pars(
            init_cfu=0.0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,          # Decay rate of environmental CFUs per day.
            volume=1.0,              # Assumed volume of the environmental pool.
            acceptable_level=600.0,  # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO
            transmission=ss.Pars(
                rel_trans=1e-3,                             # Long-cycle exposure multiplier.
                shedding_rate=1.0,                          # Rate at which infectious people shed CFUs to the environment (per day).
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures (num exposures * volume)/day.
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define CFU concentration and buffer as Arrs
        self.cfu_conc = ss.FloatArr(
            name='cfu_conc',
            dtype=float,
            default=self.pars.init_cfu,
            label='Current CFU concentration'
        )
        
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        self.cfu_conc_buffer = ss.FloatArr(
            name='cfu_conc_buffer',
            dtype=float,
            shape=self.buffer_isteps,
            default=self.pars.init_cfu,
            label='CFU concentration buffer',
            skip_init=True  # Skip automatic initialization; will be manually initialized
        )

        # Initialize state variables, not tracking individual agents
        self.sv = typ.StateVariables(self.name)

        return

    def init_results(self):
        """
        Initialize results to store CFU concentration and number.
        """
        npts = self.sim.t.npts
        self.results += [
            ss.Result(self.name, 'cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result(self.name, 'cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        ]
        return

    def init_pre(self, sim):
        """
        Initialize with simulation information: set up state variables and environmental pool.
        
        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of CFUs at t-1
        return

    def init_svs(self):
        """
        Initialize StateVariable objects.
        """
        npts = self.sim.t.npts  # Total number of timesteps
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool: set initial CFU concentration and fill the buffer.
        
        Args:
            sim (Sim): The simulation instance.
        """
        self.cfu_conc_buffer.values = self.pars.init_cfu   # Fill the buffer
        self.cfu_conc.values[sim.t.ti] = self.pars.init_cfu   # Fill initial condition
        return

    def step(self):
        """
        Update environment: apply decay and add shedding from infectious agents.
        """
        sim = self.sim
        ti = sim.t.ti  # Current timestep
        p = self.pars

        # Calculate effective decay rate per timestep
        # Assuming sim.t.dt is in years, and decay_rate is per day
        effective_decay_rate = (p.decay_rate / tyd.day2year) * sim.t.dt  # Fraction of CFUs that decay in this timestep

        # Get previous CFUs from buffer
        prev_cfu = self.cfu_conc_buffer.values[ti % self.buffer_isteps]

        # Apply decay to current CFU concentration
        new_cfu = prev_cfu * np.exp(-effective_decay_rate)  # Apply decay

        # Add shedding from infectious agents
        shedding = p.transmission.shedding_rate * self.sim.diseases['infectious'].infectious.sum() * sim.t.dt
        new_cfu += shedding

        # TODO: Add exposures from environment to people
        # Example:
        # num_exposures = p.transmission.env2ppl_exposure_rate.rvs(sim.ti)
        # # Translate num_exposures to actual exposures, possibly updating other state variables

        # Update the CFU concentration Arr
        self.cfu_conc.values[ti] = new_cfu

        # Update the buffer
        self.cfu_conc_buffer.values[ti % self.buffer_isteps] = new_cfu

        return

    def update_results(self):
        """
        Update the results based on the current environmental CFU concentration.
        """
        ti = self.sim.t.ti
        prev_ti = ti - 1
        if prev_ti >= 0:
            self.results['cfu_conc'][ti] = self.cfu_conc_buffer.values[prev_ti % self.buffer_isteps]
            self.results['cfu_num'][ti] = self.cfu_conc_buffer.values[prev_ti % self.buffer_isteps] * self.pars.volume
        else:
            # Initial timestep
            self.results['cfu_conc'][ti] = self.pars.init_cfu
            self.results['cfu_num'][ti] = self.pars.init_cfu * self.pars.volume
        return
