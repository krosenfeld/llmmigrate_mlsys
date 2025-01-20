
class Starsim:
    def __init__(self):
        # Initialize starsim object
        pass

    def plot_results(self, results, filename=None):
        """
        Plot simulation results.

        Parameters:
        - results (dict): Simulation results
        - filename (str): Optional filename for saving the plot
        """
        # Create a figure and axis object
        fig, ax = plt.subplots()

        # Loop through the results and plot each item
        for key, value in results.items():
            ax.plot(value, label=key)

        # Set title and labels
        ax.set_title("Simulation Results")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")

        # Add legend
        ax.legend()

        # Show the plot or save to file
        if filename:
            plt.savefig(filename)
        else:
            plt.show()


class Monitor:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = ''
        self.success = True

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        raise NotImplementedError


class StatesConsistencyMonitor(Monitor):
    """Analyzer to track everything -- use for debug purposes"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'

    def apply(self, sim):
        """
        Checks states that should be mutually exclusive and collectively exhaustive
        """
        typ = sim.diseases.typhoid

        # Mutually exclusive estates
        mut_exc_1 = ~(typ.unexposed & typ.susceptible & typ.prepatent & typ.acute &
                      typ.subclinical & typ.chronic & typ.recovered).any()
        mut_exc_2 = ~(typ.asymptomatic & typ.symptomatic).any()
        mut_exc_3 = ~(typ.susceptible & typ.infected).any()
        mut_exc_4 = ~(typ.unexposed & typ.infected).any()

        if not (mut_exc_1 and mut_exc_2 and mut_exc_3 and mut_exc_4):
            raise ValueError("Individual Boolean States should be mutually exclusive but are not.")

        # Collectively exhaustive
        coll_exh = (typ.unexposed | typ.susceptible | typ.prepatent | typ.acute |
                    typ.subclinical | typ.chronic | typ.recovered | sim.people.dead).all()

        if not coll_exh:
            raise ValueError("Individual Boolean States should be collectively exhaustive but are not.")

        self.success = mut_exc_1 and mut_exc_2 and mut_exc_3 and mut_exc_4 and coll_exh
        return


# Example usage
starsim = Starsim()
monitor = StatesConsistencyMonitor()

# Run simulation and get results
results = starsim.run_simulation()  # Replace with actual simulation code

# Plot results
starsim.plot_results(results, filename="simulation_results.png")

# Check states consistency
monitor.apply(starsim)
if not monitor.success:
    print("States consistency check failed!")
