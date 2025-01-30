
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
    EnvironmentalPool is a Demographics module that models
    the environment's colony-forming units (CFUs) over time.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs in fraction per day (init_cfu*exp(-decay_rate*t))
            volume=1,               # Assumed volume of the environmental pool. Units: to be defined: See https://www.pnas.org/doi/full/10.1073/pnas.1719579115
            acceptable_level=600,  # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO: to be used with an environmental monitor intervention
            transmission=ss.Pars(
                rel_trans=1e-3,  # Long-cycle exposure (to the environment) multiplier, targeted by interventions
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate determining the daily number of exposures for environment route
            )
        )
        self.update_pars(pars, **kwargs)

        # Track a variable that does not track the state of individual agents, and it's not a Result
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        return

    def define_states(self):
        """
        Define state variables.
        Overridden from ss.Demographics if needed.
        """
        pass

    def init_results(self):
        """
        Initialize the results for the EnvironmentalPool.
        """
        npts = self.sim.t.npts
        self.results += [
            ss.Result(
                name='cfu_conc',
                label='Current CFU concentration',
                dtype=ss.dtypes.float,
                shape=npts,
                scale=False
            ),
            ss.Result(
                name='cfu_num',
                label='Current number of CFUs',
                dtype=ss.dtypes.int,
                shape=npts,
                scale=False
            ),
        ]
        return

    def init_pre(self, sim):
        """
        Initialize the EnvironmentalPool with simulation information.
        
        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t-1
        return

    def init_svs(self):
        """
        Initialize StateVariable objects for the EnvironmentalPool.
        """
        npts = self.sim.t.npts

        self.sv += typ.StateVariable(
            name="cfu_conc",
            shape=npts,
            dtype=ss.dtypes.float
        )
        self.sv += typ.StateVariable(
            name="cfu_conc_buffer",
            shape=self.buffer_isteps,
            dtype=ss.dtypes.float
        )
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool with initial CFU concentrations.
        
        Args:
            sim (Sim): The simulation instance.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu   # Fill the history buffer
        self.sv.cfu_conc[sim.t.ti] = self.pars.init_cfu     # Fill initial condition
        return

    def update(self):
        """
        Update the environmental CFU concentrations for the current timestep.
        Applies decay to the previous concentration.
        """
        sim = self.sim
        ti = sim.t.ti
        p = self.pars

        # Calculate effective decay rate based on simulation timestep
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # Convert to yearly rate

        # Retrieve previous CFU concentration from the buffer
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        
        # Apply decay to update current CFU concentration
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.t.dt)  # Decay
        
        # TODO: Incorporate shedding into the environment if applicable
        # Example:
        # shedding = self.pars.transmission.shedding_rate * sim.people.infectious.count()
        # self.sv.cfu_conc[ti] += shedding
        
        return

    def update_results(self):
        """
        Update the results based on the current state variables.
        Stores the current CFU concentration and number of CFUs.
        """
        # Store current CFU concentration
        self.results['cfu_conc'][self.sim.t.ti] = self.sv.cfu_conc[self.sim.t.ti - 1]
        
        # Store current number of CFUs based on volume
        self.results['cfu_num'][self.sim.t.ti] = self.sv.cfu_conc[self.sim.t.ti - 1] * self.pars.volume
        return
