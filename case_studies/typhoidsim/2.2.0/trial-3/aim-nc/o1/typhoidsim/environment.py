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
    Updated to inherit from ss.Module (starsim v2.2.0).
    Preserves the core logic, style, and structure from the original code.
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        # Initialize the Module base class in starsim v2.2.0
        super().__init__(metadata=metadata, **kwargs)

        # Replace the old default_pars() call with direct parameter assignment
        # or your project's updated approach to parameter handling.
        self.pars = dict(
            init_cfu=0,            # Initial level of CFUs
            decay_rate=0.3,        # Decay rate (fraction per day)
            volume=1,              # Volume of the environmental pool
            acceptable_level=600,  # Not currently used
            transmission=dict(
                rel_trans=1e-3,    # Long-cycle exposure multiplier
                shedding_rate=1.0, # Shedding rate (infectious -> environment)
                # If starsim.poisson(...) changed in v2.2.0, update accordingly
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            ),
        )

        # Merge in user-provided parameters
        if pars is not None:
            self.pars.update(pars)
        self.pars.update(kwargs)

        # Track a variable not dependent on agent-level states
        self.sv = typ.StateVariables(self.name)

        # History buffer length for cfu concentration
        self.buffer_isteps = 2
        return

    def initialize(self, sim):
        """
        Called at the start of the simulation (starsim v2.2.0).
        Replaces init_pre or similar methods from previous versions.
        """
        super().initialize(sim)  # If the base class has its own initialize
        self.init_results(sim)
        self.init_svs(sim)
        self.init_env_pool(sim)
        return

    def init_results(self, sim):
        """
        Create any needed results or timeseries data structures for tracking.
        Replaces init_results() logic from the older code, 
        now using the updated v2.2.0 TimeSeries approach.
        """
        npts = sim.npts
        # If your project’s Results structure has changed, adapt accordingly
        self.results['cfu_conc'] = ss.TimeSeries(
            name='cfu_conc', length=npts, dtype=float, scale=False,
            label='Current CFU concentration'
        )
        self.results['cfu_num'] = ss.TimeSeries(
            name='cfu_num', length=npts, dtype=float, scale=False,
            label='Current number of CFUs'
        )
        return

    def init_svs(self, sim):
        """
        Create StateVariable objects (unchanged from older code).
        """
        npts = sim.npts
        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """
        Initialize concentrations in the environment.
        """
        self.sv.cfu_conc_buffer[:] = self.pars['init_cfu']
        self.sv.cfu_conc[sim.ti]   = self.pars['init_cfu']
        return

    def step(self, sim):
        """
        Called each timestep to update the environmental pool.
        Replaces the old update() method.
        """
        ti = sim.ti
        dt = sim.dt
        p = self.pars

        # Convert daily decay rate to yearly if needed
        change_rate = p['decay_rate']
        effective_rate = (change_rate / tyd.day2year)

        # Decay from the previous buffer value
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * dt)
        return

    def finalize_step(self, sim):
        """
        Record results at the end of each timestep.
        Replaces update_results() from older code.
        """
        ti = sim.ti
        # Use the concentration from the previous step (ti-1)
        cfu_conc_prev = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]

        self.results['cfu_conc'][ti] = cfu_conc_prev
        self.results['cfu_num'][ti]  = cfu_conc_prev * self.pars['volume']
        return