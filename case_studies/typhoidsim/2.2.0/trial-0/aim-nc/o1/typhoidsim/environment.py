import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Component):
    def __init__(self, pars=None, metadata=None, **kwargs):
        """
        Initialize EnvironmentalPool component.
        """
        super().__init__(name='EnvironmentalPool', **kwargs)

        # Define default parameters using starSim's Parameters class
        self.pars = ss.Parameters(
            init_cfu=0,                # Initial level of CFUs in the environment
            decay_rate=0.3,            # Decay rate in 1/day
            volume=1,                  # Volume of the environmental pool
            acceptable_level=600,      # Not used in this example, but kept for completeness
            transmission=ss.Parameters(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.PoissonDist(lam=2.0),
            ),
        )

        # If any external or user-supplied parameters are passed, update them
        if pars:
            self.pars.update(pars)
        # Store metadata if provided
        self.metadata = metadata or {}

        # Initialize state variable container; these store environment-level variables
        self.sv = typ.StateVariables(self.name)

        # Number of recent timesteps to buffer for concentration history
        self.buffer_isteps = 2
        return

    def initialize_results(self, sim):
        """
        Create results objects to store time series.
        """
        npts = sim.npts
        # Use starSim's modern results API; add_result creates storage for each timestep
        self.add_result('cfu_conc', npts=npts, dtype=float, scale=False, label='Current CFU concentration')
        self.add_result('cfu_num',  npts=npts, dtype=int,   scale=False, label='Current number of CFUs')
        return

    def initialize(self, sim):
        """
        Called at the start of a simulation to configure state variables, etc.
        """
        super().initialize(sim)
        self.init_svs(sim)
        self.init_env_pool(sim)
        return

    def init_svs(self, sim):
        """
        Set up StateVariable objects for internal tracking.
        """
        npts = sim.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc", npts, dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)
        ]
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental CFU concentration and buffer.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti] = self.pars.init_cfu
        return

    def step(self, sim):
        """
        Update logic at each simulation step.
        """
        ti = sim.ti
        p = self.pars

        # Convert decay rate to the appropriate timescale if needed
        effective_rate = p.decay_rate / tyd.day2year

        # Use the buffer to get the previous concentration
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Exponential decay over sim.dt
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def finalize_step(self, sim):
        """
        Finalize results storage and any post-step work.
        """
        ti = sim.ti
        # Store results from the previous timestep
        cfu_conc_val = self.sv.cfu_conc[ti - 1] if ti > 0 else self.sv.cfu_conc[ti]
        self.results['cfu_conc'].values[ti] = cfu_conc_val
        self.results['cfu_num'].values[ti]  = cfu_conc_val * self.pars.volume

        # Also update the buffer for the next step
        self.sv.cfu_conc_buffer[ti % self.buffer_isteps] = self.sv.cfu_conc[ti]
        return