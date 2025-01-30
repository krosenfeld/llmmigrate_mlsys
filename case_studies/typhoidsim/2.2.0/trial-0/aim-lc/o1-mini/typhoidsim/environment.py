
"""
Define environments
"""

import numpy as np
import matplotlib.pyplot as plt

import starsim as ss
import sciris as sc

import typhoidsim.patterns as typ
import typhoidsim.defaults as tyd


__all__ = ['EnvironmentalPool']


class EnvironmentalPool(ss.Demographics):
    """
    Environmental transmission module for typhoid simulation.

    Tracks environmental levels of CFUs, their decay, and exposure to people.

    Args:
        pars (dict, optional): Parameters for the environmental pool.
        metadata (dict, optional): Metadata for the module.
        kwargs: Additional parameters.
    """
    def __init__(self, pars=None, metadata=None, **kwargs):
        super().__init__()
        self.define_pars(
            init_cfu=0.0,            # Initial level of CFUs in the environment.
            decay_rate=0.3,          # Decay rate of environmental CFUs per day (init_cfu * exp(-decay_rate * t))
            volume=1.0,              # Assumed volume of the environmental pool. Units to be defined.
            acceptable_level=600,    # CFU/volume, usually expressed in CFU/ml (not used at the moment) #TODO: to be used with an environmental monitor intervention
            transmission=ss.Pars(
                rel_trans=1e-3,     # Long-cycle exposure (to the environment) multiplier, targeted by interventions, mEL in Gauld et al 2018
                shedding_rate=1.0,  # Rate at which infectious people shed CFUs to the environment (per day)
                env2ppl_exposure_rate=ss.poisson(lam=2.0),  # Poisson rate for daily exposures from environment to people
            ),
        )
        self.update_pars(pars, **kwargs)

        # Define state variables for CFU concentration and buffer
        self.define_states(
            ss.FloatArr('cfu_conc', label='Current CFU concentration'),
            ss.FloatArr('cfu_conc_buffer', label='CFU concentration buffer', default=0.0),
        )

        self.buffer_isteps = 2  # Length of the concentration buffer in integer number of timesteps
        return

    def init_results(self):
        """
        Initialize results: current CFU concentration and number of CFUs.
        """
        npts = self.sim.npts
        self.define_results(
            ss.Result('cfu_conc', npts, dtype=float, scale=False, label='Current CFU concentration'),
            ss.Result('cfu_num', npts, dtype=int, scale=False, label='Current number of CFUs'),
        )
        return

    def init_pre(self, sim):
        """
        Initialize with simulation information.
        
        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        self.init_env_pool(sim)  # Initialize the environmental pool of contagion at t=0
        return

    def init_env_pool(self, sim):
        """
        Initialize the environmental pool concentration.
        
        Args:
            sim (Sim): The simulation instance.
        """
        self.cfu_conc_buffer[:] = self.pars.init_cfu  # Fill the history buffer
        self.cfu_conc[sim.ti] = self.pars.init_cfu     # Fill initial concentration
        return

    def update(self):
        """
        Update the CFU concentration in the environment.
        
        This method handles the decay of CFUs and incorporates shedding from infectious individuals.
        """
        sim = self.sim
        ti = sim.ti
        p = self.pars

        # Calculate the effective decay rate based on the simulation timestep
        # Convert daily decay rate to per-timestep decay rate
        dt_year = tyd.day2year * sim.pars.dt  # Convert timestep to years
        effective_rate = p.decay_rate * sim.pars.dt  # Fraction decayed per timestep

        # Decay existing CFUs
        prev_cfu = self.cfu_conc_buffer[ti % self.buffer_isteps]
        decayed_cfu = prev_cfu * np.exp(-effective_rate)
        
        # Shedding from infectious individuals
        shedding = sim.diseases['sir'].infectious * p.shedding_rate
        total_shedding = shedding.sum()
        
        # Update CFU concentration
        new_cfu = decayed_cfu + total_shedding * sim.pars.dt  # Assuming shedding adds linearly over the timestep
        self.cfu_conc_buffer[ti % self.buffer_isteps] = new_cfu  # Update the buffer
        self.cfu_conc[ti] = new_cfu  # Set the current concentration
        
        # Exposures from environment to people
        exposures = p.env2ppl_exposure_rate.rvs(sim.people.alive.count())  # Number of exposures
        cfu_per_exposure = new_cfu / p.env2ppl_exposure_rate.pars.lam  # Average CFUs per exposure
        exposure_cfu = exposures * cfu_per_exposure  # Total CFUs from exposures
        
        # Here you would typically distribute 'exposure_cfu' to the exposed individuals
        # This might involve updating people's infection status based on exposure_cfu
        # For example:
        # exposed_uids = ...  # Determine which individuals are exposed
        # sim.diseases['sir'].infected[exposed_uids] += exposure_cfu
        
        return

    def update_results(self):
        """
        Update results: current CFU concentration and number of CFUs.
        """
        # Record the concentration and number of CFUs from the previous timestep
        self.results['cfu_conc'][self.sim.ti] = self.cfu_conc[self.sim.ti - 1]
        self.results['cfu_num'][self.sim.ti] = int(self.cfu_conc[self.sim.ti - 1] * self.pars.volume)
        return

    def finalize(self):
        """
        Finalize the environmental pool results.
        """
        # Example: You might want to calculate cumulative CFUs or other final metrics
        self.results['cumulative_cfu'] = np.cumsum(self.results['cfu_num'])
        return


# Example usage:
if __name__ == "__main__":
    # Create a simulation with the EnvironmentalPool
    sim = ss.Sim(
        label='Typhoid Simulation with Environmental Pool',
        n_agents=1000,
        networks='random',
        demographics='births_deaths',
        diseases='sir',
        interventions=[],  # Add any interventions if necessary
        analyzers=[],      # Add any analyzers if necessary
    )
    
    # Add the EnvironmentalPool to the simulation
    env_pool = EnvironmentalPool(
        pars=dict(
            init_cfu=1000,
            decay_rate=0.1,
            volume=1.0,
            transmission=ss.Pars(
                rel_trans=1e-3,
                shedding_rate=1.0,
                env2ppl_exposure_rate=ss.poisson(lam=2.0),
            ),
        )
    )
    sim.networks += env_pool  # Assuming networks can hold both contact networks and environmental pools
    
    # Run the simulation
    sim.run()
    
    # Plot the results
    sim.plot()
    plt.show()
