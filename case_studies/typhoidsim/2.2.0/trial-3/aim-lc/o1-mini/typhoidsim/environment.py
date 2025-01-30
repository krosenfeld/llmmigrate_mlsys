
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
    EnvironmentalPool is a Demographics module that tracks environmental CFU concentrations.

    Args:
        pars (ss.Pars or dict, optional): Parameters for the EnvironmentalPool.
            - init_cfu (float): Initial level of CFUs in the environment.
            - decay_rate (float): Decay rate of CFUs per day.
            - volume (float): Assumed volume of the environmental pool.
            - acceptable_level (float): CFU/volume, usually expressed in CFU/ml.
            - transmission (ss.Pars or dict): Transmission parameters.
                - rel_trans (float): Relative transmission multiplier.
                - shedding_rate (float): Rate at which infectious people shed CFUs to the environment (per day).
                - env2ppl_exposure_rate (ss.Dist): Distribution of daily exposures from environment route.

    **Example**::

        pool = EnvironmentalPool(
            pars=dict(
                init_cfu=100.0,
                decay_rate=0.3,
                volume=1.0,
                acceptable_level=600,
                transmission=dict(
                    rel_trans=1e-3,
                    shedding_rate=1.0,
                    env2ppl_exposure_rate=ss.poisson(lam=2.0),
                ),
            )
        )
        sim = ss.Sim(demographics=pool, diseases='sir', networks='random')
        sim.run()
        sim.plot()
    """

    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        
        # Define parameters using the new define_pars method
        self.define_pars(
            init_cfu=0.0,             # Initial level of CFUs in the environment.
            decay_rate=0.3,           # Decay rate of CFUs per day.
            volume=1.0,               # Assumed volume of the environmental pool. Units: to be defined
            acceptable_level=600,     # CFU/volume, usually expressed in CFU/ml (not used at the moment)
            transmission=ss.Pars(
                rel_trans=1e-3,        # Relative transmission multiplier
                shedding_rate=1.0,     # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures from environment
            ),
        )
        
        # Update parameters with any supplied arguments
        self.pars.update(pars, create=True, **kwargs)
        
        # Define state variables using ss.FloatArr
        self.cfu_conc = ss.FloatArr(
            name='cfu_conc',
            dtype=float,
            label='Current CFU concentration'
        )
        self.cfu_num = ss.FloatArr(
            name='cfu_num',
            dtype=int,
            label='Current number of CFUs'
        )
        self.cfu_conc_buffer = ss.FloatArr(
            name='cfu_conc_buffer',
            dtype=float,
            label='CFU concentration buffer'
        )
        
        # Add state variables to the module
        self.add_states(self.cfu_conc, self.cfu_conc_buffer, self.cfu_num)
        
        # Transmission parameters
        self.transmission = self.pars.transmission
        
        # Buffer settings
        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        
        return

    def init_results(self):
        """Initialize results for EnvironmentalPool."""
        npts = self.t.npts
        self.results += [
            ss.Result(
                name='cfu_conc',
                dtype=float,
                shape=npts,
                scale=False,
                label='Current CFU concentration'
            ),
            ss.Result(
                name='cfu_num',
                dtype=int,
                shape=npts,
                scale=False,
                label='Current number of CFUs'
            ),
        ]
        return

    def init_pre(self):
        """Initialize with simulation information."""
        super().init_pre()
        self.init_env_pool()  # Initialize the environmental pool of contagion at t=0
        return

    def init_env_pool(self):
        """Initialize environmental pool concentration."""
        # Initialize the buffer with initial CFU concentration
        for i in range(self.buffer_isteps):
            self.cfu_conc_buffer.set(i, self.pars.init_cfu)
        
        # Set initial concentration and number of CFUs
        self.cfu_conc.set(self.t.ti, self.pars.init_cfu)
        self.cfu_num.set(self.t.ti, self.pars.init_cfu * self.pars.volume)
        return

    def step(self):
        """Update environmental concentration with decay."""
        p = self.pars
        effective_rate = p.decay_rate / tyd.day2year  # Convert daily decay rate to yearly rate if needed

        current_ti = self.t.ti
        # Get previous concentration from buffer
        prev_cfu = self.cfu_conc_buffer.get(current_ti % self.buffer_isteps)
        # Update current concentration with decay
        new_cfu = prev_cfu * np.exp(-effective_rate * self.t.dt)
        self.cfu_conc.set(current_ti, new_cfu)
        # Update the buffer for history
        self.cfu_conc_buffer.set(current_ti % self.buffer_isteps, new_cfu)
        # Update the number of CFUs
        self.cfu_num.set(current_ti, int(new_cfu * p.volume))
        
        # TODO: Implement shedding into environment and exposures to people
        # Example (requires methods in People module):
        # shedded_cfu = self.sim.people.infected * p.shedding_rate * self.t.dt
        # self.cfu_conc.set(current_ti, self.cfu_conc.get(current_ti) + shedded_cfu)
        # exposures = self.transmission.env2ppl_exposure_rate.rvs(size=len(self.sim.people.uids))
        # self.sim.people.expose(exposures)
        
        return

    def update_results(self):
        """Update the results with the current concentration and number of CFUs."""
        ti = self.t.ti
        self.results['cfu_conc'][ti] = self.cfu_conc.get(ti)
        self.results['cfu_num'][ti] = self.cfu_num.get(ti)
        return

    def finalize(self):
        """Finalize the module after simulation completion."""
        # Typically, nothing additional is needed here unless post-processing is required
        super().finalize()
        return
