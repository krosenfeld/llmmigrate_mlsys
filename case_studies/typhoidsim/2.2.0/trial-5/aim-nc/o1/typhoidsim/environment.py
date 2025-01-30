import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Process):
    """
    EnvironmentalPool simulates an environmental reservoir of CFUs (colony-forming units)
    that undergo daily decay and can receive new CFUs from shedding.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__(metadata=metadata)

        # Define default parameters – you may need to adapt these calls based on
        # starsim 2.2.x API changes regarding parameter handling.
        self.default_pars(
            init_cfu=0,              # Initial CFU concentration in the environment
            decay_rate=0.3,          # Daily decay rate of CFUs
            volume=1,                # Volume of environmental reservoir
            acceptable_level=600,    # Unused placeholder in this example
            transmission=ss.Pars(
                rel_trans=1e-3,                          # Exposure multiplier
                shedding_rate=1.0,                       # Shedding rate from infected people
                env2ppl_exposure_rate=ss.dists.Poisson(2.0),  # Poisson process for exposures
            ),
        )
        # Update with provided parameters
        self.update_pars(pars, **kwargs)

        # Create a container for local "state variables" (not per-agent).
        self.sv = typ.StateVariables(self.name)

        # Controls how many historical timesteps of CFU concentration we keep
        # (used for referencing older states).
        self.buffer_isteps = 2
        return

    def init_results(self, sim):
        """
        Define the time series or other outputs to be recorded.
        Adapt to newer starsim APIs as needed (e.g., self.results.add(...) ).
        """
        npts = sim.npts
        self.results.add('cfu_conc', length=npts, dtype=float, scale=False,
                         label='Current CFU concentration')
        self.results.add('cfu_num', length=npts, dtype=int, scale=False,
                         label='Current number of CFUs')
        return

    def initialize(self, sim):
        """
        Called at the beginning of the simulation. Replaces init_pre(...) from older versions.
        """
        super().initialize(sim)  # If the new API still requires or supports this call
        # Set up result storage
        self.init_results(sim)
        # Initialize state variables
        self.init_svs(sim)
        # Initialize environmental pool concentration history
        self.init_env_pool(sim)
        return

    def init_svs(self, sim):
        """
        Initialize StateVariable objects, including buffer history and per-timestep array.
        """
        npts = sim.npts
        self.sv += [typ.StateVariable(self.name, 'cfu_conc',        npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, 'cfu_conc_buffer', self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """
        Set the environment's initial CFU concentration.
        """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def step(self, sim):
        """
        Core update method called each timestep. Replaces update(...) from older versions.
        """
        ti = sim.ti
        p = self.pars
        # Convert daily decay rate to a per-year rate if dt is in years (as in some models).
        effective_rate = p.decay_rate / tyd.day2year

        # Retrieve the CFU concentration from the buffer (ti % buffer_isteps).
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def finalize_step(self, sim):
        """
        Record or 'collect' results after each timestep. Replaces update_results(...) in older code.
        """
        ti = sim.ti
        # Store results from the *previous* time step to maintain consistent indexing
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti-1]
        self.results['cfu_num'][ti]  = self.sv.cfu_conc[ti-1] * self.pars.volume
        return