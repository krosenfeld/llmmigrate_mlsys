
"""
Define environments
"""

import numpy as np

import starsim.v2 as ss  # Updated import for starsim v2.2.0
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.BaseModel):  # Updated base class if necessary
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(pars=pars, metadata=metadata, **kwargs)  # Pass parameters to the base class
        self.default_pars(
            init_cfu=0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,        # Decay rate of environmental CFUs per day.
            volume=1,              # Volume of the environmental pool (units as defined).
            acceptable_level=600,  # CFU/volume, typically CFU/ml.
            transmission=ss.Parameters(  # Updated from ss.Pars to ss.Parameters
                rel_trans=1e-3,     # Relative transmission rate for long-cycle exposure
                shedding_rate=1.0,  # Rate at which infectious individuals shed CFUs per day
                env2ppl_exposure_rate=ss.Distribution.poisson(lam=2.0),  # Updated distribution method
            ),
        )
        self.update_pars(pars, **kwargs)

        # Track state variables
        self.sv = typ.StateVariables(self.name)

        self.buffer_isteps = 2  # Length of concentration buffer in timesteps

    def init_results(self):
        npts = self.sim.npts
        self.results.add_result(
            ss.Result(
                name='cfu_conc',
                data=np.zeros(npts, dtype=float),
                scale=False,
                label='Current CFU concentration'
            )
        )
        self.results.add_result(
            ss.Result(
                name='cfu_num',
                data=np.zeros(npts, dtype=int),
                scale=False,
                label='Current number of CFUs'
            )
        )

    def init_pre(self, sim):
        """Initialize with simulation information."""
        super().init_pre(sim)
        self.init_svs()
        self.init_env_pool(sim)

    def init_svs(self):
        """Initialize StateVariable objects."""
        self.sv.add_state_variable(
            typ.StateVariable(self.name, "cfu_conc", dtype=float)
        )
        self.sv.add_state_variable(
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)
        )

    def init_env_pool(self, sim):
        self.sv.set_state("cfu_conc_buffer", self.pars.init_cfu)  # Initialize buffer history
        self.sv.set_state_at_time("cfu_conc", sim.ti, self.pars.init_cfu)  # Set initial CFU concentration

    def update(self):
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate effective decay rate per timestep
        change_rate = p.decay_rate
        effective_rate = change_rate / tyd.day2year  # Convert daily rate to yearly rate

        # Retrieve previous CFU concentration from buffer
        prev_cfu = self.sv.get_state("cfu_conc_buffer", ti % self.buffer_isteps)
        # Update current CFU concentration with decay
        new_cfu = prev_cfu * np.exp(-effective_rate * sim.dt)
        self.sv.set_state_at_time("cfu_conc", ti, new_cfu)

    def update_results(self):
        current_cfu = self.sv.get_state("cfu_conc", self.sim.ti - 1)
        self.results['cfu_conc'].data[self.sim.ti] = current_cfu
        self.results['cfu_num'].data[self.sim.ti] = int(current_cfu * self.pars.volume)
