
import starsim as ss

class Monitor(ss.Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'states_consistency'
        self.success = True
        return

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        """
        Checks states that should be mutually exlusive and collectively exhaustive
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

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        # Get the data
        data = sim.get_data()

        # Plot the data
        fig, axs = ss.subplots(nrows=1, ncols=2, figsize=(12, 6))
        axs[0].plot(data['time'], data['infections'])
        axs[0].set_title('Infections over Time')
        axs[0].set_xlabel('Time')
        axs[0].set_ylabel('Number of Infections')

        axs[1].plot(data['time'], data['recovered'])
        axs[1].set_title('Recovered over Time')
        axs[1].set_xlabel('Time')
        axs[1].set_ylabel('Number of Recovered')

        ss.show()
        return

class PlotAll(Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'plot_all'

    def update_results(self, sim):
        return self.apply(sim)

    def apply(self, sim):
        # Get the data
        data = sim.get_data()

        # Plot all the states
        fig, axs = ss.subplots(nrows=2, ncols=3, figsize=(15, 10))
        axs[0, 0].plot(data['time'], data['unexposed'])
        axs[0, 0].set_title('Unexposed over Time')
        axs[0, 0].set_xlabel('Time')
        axs[0, 0].set_ylabel('Number of Unexposed')

        axs[0, 1].plot(data['time'], data['susceptible'])
        axs[0, 1].set_title('Susceptible over Time')
        axs[0, 1].set_xlabel('Time')
        axs[0, 1].set_ylabel('Number of Susceptible')

        axs[0, 2].plot(data['time'], data['prepatent'])
        axs[0, 2].set_title('Prepatent over Time')
        axs[0, 2].set_xlabel('Time')
        axs[0, 2].set_ylabel('Number of Prepatent')

        axs[1, 0].plot(data['time'], data['acute'])
        axs[1, 0].set_title('Acute over Time')
        axs[1, 0].set_xlabel('Time')
        axs[1, 0].set_ylabel('Number of Acute')

        axs[1, 1].plot(data['time'], data['subclinical'])
        axs[1, 1].set_title('Subclinical over Time')
        axs[1, 1].set_xlabel('Time')
        axs[1, 1].set_ylabel('Number of Subclinical')

        axs[1, 2].plot(data['time'], data['chronic'])
        axs[1, 2].set_title('Chronic over Time')
        axs[1, 2].set_xlabel('Time')
        axs[1, 2].set_ylabel('Number of Chronic')

        ss.show()
        return
