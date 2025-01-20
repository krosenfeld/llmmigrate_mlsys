
import starsim as ss

class Monitor(ss.BaseMonitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def plot_results(self, sim, t_indices=None):
        # Plotting function for monitor results
        pass

class states_consistency_monitor(Monitor):
    """ Analyzer to track everything -- use for debug purposes """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive estates
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered
                      ).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not mut_exc_1:
            raise ValueError(
                'Individual Boolean States should be mutually exclusive but are not.')

        if not mut_exc_2:
            raise ValueError(
                'States Symptomatic and Asymptomatic should be mutually exclusive but are not.')

        if not mut_exc_3:
            raise ValueError(
                'States Susceptible and Infected should be mutually exclusive but are not.')

        if not mut_exc_4:
            raise ValueError(
                'States Immune and Infected should be mutually exclusive but are not.')

        # Collectively ehaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead
                    ).all()

        if not coll_exh:
            raise ValueError(
                'Individual Boolean States should be collectively exhaustive but are not.')

        checkall = np.array(
            [mut_exc_1, mut_exc_2, mut_exc_3, mut_exc_4, coll_exh])
        if not checkall.all():
            self.success = False
        return

class PlotMonitor(Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'plot_monitor'

    def plot_results(self, sim, t_indices=None):
        # Plotting function for monitor results
        pass

def plot_all_monitors(sim, monitors, t_indices=None):
    fig, axs = plt.subplots(nrows=len(monitors), ncols=1, figsize=(8, 6*len(monitors)))
    for i, mon in enumerate(monitors):
        mon.plot_results(sim, t_indices)
        axs[i].set_title(mon.name)
    plt.tight_layout()
    plt.show()

# Example usage
sim = ss.Simulation(...)
monitors = [states_consistency_monitor(), PlotMonitor()]
for mon in monitors:
    sim.add_monitor(mon)

sim.run()

plot_all_monitors(sim, monitors)
