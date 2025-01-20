
import matplotlib.pyplot as plt
import numpy as np # human 
import starsim as ss # human
import typhoidsim.defaults as tyd # human

class Plotter:
    def __init__(self):
        pass

    def plot_starsim(self, sim):
        fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))
        axs = axs.flatten()

        # Plot 1: Number of people in each state over time
        axs[0].plot(sim.results['unexposed'], label='Unexposed')
        axs[0].plot(sim.results['susceptible'], label='Susceptible')
        axs[0].plot(sim.results['prepatent'], label='Prepatent')
        axs[0].plot(sim.results['acute'], label='Acute')
        axs[0].plot(sim.results['subclinical'], label='Subclinical')
        axs[0].plot(sim.results['chronic'], label='Chronic')
        axs[0].plot(sim.results['recovered'], label='Recovered')
        axs[0].legend()

        # Plot 2: Number of people infected over time
        axs[1].plot(sim.results['infected'])
        axs[1].set_title('Number of Infected People Over Time')

        # Plot 3: Number of people dead over time
        axs[2].plot(sim.results['dead'])
        axs[2].set_title('Number of Dead People Over Time')

        # Plot 4: Prevalence of disease over time
        axs[3].plot(sim.results['prevalence'])
        axs[3].set_title('Prevalence of Disease Over Time')

        plt.tight_layout()
        plt.show()

class Monitor(ss.Analyzer):
    """
    # human : add class
    Base class for passive measurments / observation processes.

    Args:
    """

    def __init__(self, period=None, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def plot(self):
        raise NotImplementedError(tyd.sorry_mssg)

    def to_df(self):
        raise NotImplementedError(tyd.sorry_mssg)        

class StatesConsistencyMonitor(Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        typ = sim.diseases.typhoid

        # Mutually exclusive states
        mutually_exclusive_states = [
            ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
              typ.subclinical & typ.chronic & typ.recovered).any(),
            ~(typ.asymptomatic & typ.symptomatic).any(),
            ~(typ.susceptible & typ.infected).any(),
            ~(typ.unexposed & typ.infected).any()
        ]

        for state in mutually_exclusive_states:
            if not state:
                raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        # Collectively exhaustive states
        collectively_exhaustive_states = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                                          typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not collectively_exhaustive_states:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        check_all = np.array(mutually_exclusive_states + [collectively_exhaustive_states])
        if not check_all.all():
            self.success = False
        return
