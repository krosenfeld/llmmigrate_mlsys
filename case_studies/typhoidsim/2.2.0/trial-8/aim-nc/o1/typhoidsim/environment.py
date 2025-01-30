"Define environments"

import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    def __init__(self, pars=None, metadata=None, **kwargs):
        # Initialize the base class
        super().__init__(pars=pars, metadata=metadata, **kwargs)
        
        # Define default parameters
        defaults = dict(
            init_cfu=0,            # Initial level of CFUs in the environment
            decay_rate=0.3,        # Daily decay rate of CFUs (fraction decaying per day)
            volume=1,              # Volume of the environmental pool
            acceptable_level=600,  # Not currently used, included for potential interventions
            transmission=dict(
                rel_trans=1e-3,  # Long-cycle exposure multiplier
                shedding_rate=1.0, 
                # Param-based Poisson distribution specifying exposure behavior
                env2ppl_exposure_rate=ss.param(dist='poisson', lam=2.0),
            ),
        )
        
        # Merge default params with those provided by user
        self.pars = sc.mergedicts(defaults, pars, kwargs)

        # Track a variable that does not track the state of individual agents
        self.sv = typ.StateVariables(self.name)

        # How many previous steps of CFU concentration to store
        self.buffer_isteps = 2 
        return

    def initialize_results(self):
        """Set up the result objects for CFU concentration and count."""
        super().initialize_results()
        npts = self.sim.npts
        self.results['cfu_conc'] = ss.Result(
            name=self.name,
            key='cfu_conc',
            n=npts,
            dtype=float,
            scale=False,
            label='Current CFU concentration'
        )
        self.results['cfu_num'] = ss.Result(
            name=self.name,
            key='cfu_num',
            n=npts,
            dtype=int,
            scale=False,
            label='Current number of CFUs'
        )
        return

    def initialize(self, sim):
        """Initialize with the simulation information."""
        super().initialize(sim)
        self.initialize_svs()
        self.init_env_pool(sim)
        return

    def initialize_svs(self):
        """Initialize StateVariable objects."""
        npts = self.sim.npts
        self.sv += [
            typ.StateVariable(self.name, "cfu_conc", npts,  dtype=float),
            typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float),
        ]
        return

    def init_env_pool(self, sim):
        """Fill initial CFU concentration buffers."""
        self.sv.cfu_conc_buffer[:] = self.pars['init_cfu']  # Fill the history
        self.sv.cfu_conc[sim.ti]   = self.pars['init_cfu']  # Fill initial condition
        return

    def update(self):
        """Update environmental CFU concentration at each timestep."""
        sim = self.sim
        ti = sim.ti
        p = self.pars
        
        # Convert daily decay rate to yearly if needed (using typhoidsim defaults)
        effective_rate = p['decay_rate'] / tyd.day2year
        
        # Retrieve the CFU from an older buffer position
        prev_cfu = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]
        
        # Apply exponential decay (decay per dt)
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def update_results(self):
        """Record current CFU concentration and total count."""
        ti = self.sim.ti
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti-1]
        self.results['cfu_num'][ti]  = self.sv.cfu_conc[ti-1] * self.pars['volume']
        return