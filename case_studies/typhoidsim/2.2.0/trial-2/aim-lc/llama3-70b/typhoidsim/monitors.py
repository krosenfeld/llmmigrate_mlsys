
class starsim:
    ...

    def plot_results(self, results):
        """Plot the simulation results."""
        fig, axs = plt.subplots(nrows=1, ncols=len(results), figsize=(15, 5))
        for ax, (key, res) in zip(axs, results.items()):
            ax.plot(res)
            ax.set_title(key)
            ax.set_xlabel('Time')
            ax.set_ylabel('Value')

    def plot_water_quality(self):
        """Plot the water quality over time."""
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(self.water_quality)
        ax.set_title('Water Quality Over Time')
        ax.set_xlabel('Time')
        ax.set_ylabel('Water Quality')


class states_consistency_monitor(Monitor):
    """
    Analyzer to track everything -- use for debug purposes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive.
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive estates
        checks = [
            ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
               typ.subclinical & typ.chronic & typ.recovered).any(),
            ~(typ.asymptomatic & typ.symptomatic).any(),
            ~(typ.susceptible & typ.infected).any(),
            ~(typ.unexposed & typ.infected).any()
        ]

        for check in checks:
            if not check:
                raise ValueError('Individual Boolean States should be mutually exclusive but are not.')

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError('Individual Boolean States should be collectively exhaustive but are not.')

        self.success = all(checks + [coll_exh])
        return
