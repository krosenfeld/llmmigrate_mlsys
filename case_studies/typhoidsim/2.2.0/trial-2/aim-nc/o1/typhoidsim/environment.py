Below is an example refactoring for starsim 2.2.0. The overall style, flow, and logic of the original code are preserved; the main changes are:  
• Replacing default_pars() and update_pars() with a direct definition of self.pars, followed by updates.  
• Changing init_pre() to initialize() (typical name in newer starsim versions).  
• Using self.results[...] = ss.Result(...) (i.e., dict-style assignment) rather than appending to a list.  

--------------------------------------------------------------------------------
import numpy as np

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()

        # Manually define "default" parameters, then update from arguments
        self.pars = sc.objdict(
            init_cfu=0,              
            decay_rate=0.3,          
            volume=1,                
            acceptable_level=600,    
            transmission=sc.objdict(
                rel_trans=1e-3,                       
                shedding_rate=1.0,                    
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  
            ),
        )

        # Update with user-supplied parameters
        if pars:
            self.pars.update(pars)
        self.pars.update(kwargs)

        # Create a StateVariables container (not agent-specific)
        self.sv = typ.StateVariables(self.name)

        # Size of the rolling buffer for environmental CFU concentration
        self.buffer_isteps = 2 
        return

    def init_results(self):
        """ Create results objects for storing environment CFU data. """
        npts = self.sim.npts

        self.results['cfu_conc'] = ss.Result(
            key='cfu_conc',
            npts=npts,
            dtype=float,
            scale=False,
            name=self.name,
            label='Current CFU concentration'
        )
        self.results['cfu_num'] = ss.Result(
            key='cfu_num',
            npts=npts,
            dtype=int,
            scale=False,
            name=self.name,
            label='Current number of CFUs'
        )
        return

    def initialize(self, sim):
        """ Initialization step called by the main simulation. """
        super().initialize(sim)
        self.init_svs()
        self.init_env_pool(sim)
        return

    def init_svs(self):
        """ Create and allocate arrays for state variables. """
        npts = self.sim.npts

        self.sv += [typ.StateVariable(self.name, "cfu_conc", npts, dtype=float)]
        self.sv += [typ.StateVariable(self.name, "cfu_conc_buffer", self.buffer_isteps, dtype=float)]
        return

    def init_env_pool(self, sim):
        """ Fill environmental pool concentration for initial time steps. """
        self.sv.cfu_conc_buffer[:] = self.pars.init_cfu
        self.sv.cfu_conc[sim.ti]   = self.pars.init_cfu
        return

    def update(self):
        """ Advance the environmental CFU concentration by one simulation timestep. """
        sim = self.sim
        ti  = sim.ti
        p   = self.pars

        # Convert daily decay rate to yearly if the sim uses year-based dt
        effective_rate = p.decay_rate / tyd.day2year
        prev_cfu       = self.sv.cfu_conc_buffer[ti % self.buffer_isteps]

        # Simple exponential decay; can be extended to include shedding, etc.
        self.sv.cfu_conc[ti] = prev_cfu * np.exp(-effective_rate * sim.dt)
        return

    def update_results(self):
        """ Store current time-step environmental CFU data to results. """
        ti = self.sim.ti
        self.results['cfu_conc'][ti] = self.sv.cfu_conc[ti-1]
        self.results['cfu_num'][ti]  = self.sv.cfu_conc[ti-1] * self.pars.volume
        return