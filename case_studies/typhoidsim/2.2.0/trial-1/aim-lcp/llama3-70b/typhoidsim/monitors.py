
class StarsimPlotter:
    def __init__(self, ss):
        self.ss = ss

    def plot_states(self, states, **kwargs):
        fig, ax = plt.subplots()
        for state in states:
            ax.plot(self.ss.time, getattr(self.ss, state), label=state)
        ax.set_xlabel('Time')
        ax.set_ylabel('Number of Individuals')
        ax.legend(**kwargs)
        return fig

    def plot_age_distribution(self, **kwargs):
        fig, ax = plt.subplots()
        ax.bar(self.ss.age_bins[:-1], self.ss.nags_per_age_bin, **kwargs)
        ax.set_xlabel('Age (years)')
        ax.set_ylabel('Number of Individuals')
        return fig

class StatesConsistencyMonitor(Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        typ = sim.diseases.typhoid

        # Mutually exclusive estates
        mutually_exclusive_states = [
            (typ.unexposed, typ.susceptible, typ.prepatent, typ.acute,
             typ.subclinical, typ.chronic, typ.recovered),
            (typ.asymptomatic, typ.symptomatic),
            (typ.susceptible, typ.infected),
            (typ.unexposed, typ.infected)
        ]

        for states in mutually_exclusive_states:
            if not ~(states[0] & states[1]).any():
                raise ValueError(f'States {", ".join([s.__name__ for s in states])} should be mutually exclusive but are not.')

        # Collectively exhaustive
        collectively_exhaustive_states = [
            (typ.unexposed, typ.susceptible, typ.prepatent, typ.acute,
             typ.subclinical, typ.chronic, typ.recovered, sim.people.dead)
        ]

        for states in collectively_exhaustive_states:
            if not (states[0] | states[1]).all():
                raise ValueError(f'States {", ".join([s.__name__ for s in states])} should be collectively exhaustive but are not.')

        return
