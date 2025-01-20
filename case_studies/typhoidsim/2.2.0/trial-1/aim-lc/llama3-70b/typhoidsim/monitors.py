
def plot_states_over_time(sim):
    fig, ax = plt.subplots()
    for state in sim.states:
        ax.plot(sim.time, state.history)
    ax.set_xlabel('Time')
    ax.set_ylabel('Number of Individuals')
    ax.legend([state.name for state in sim.states])
    return fig

def plot_age_distribution(sim):
    fig, ax = plt.subplots()
    ax.bar(sim.age_bins, sim.age_distribution)
    ax.set_xlabel('Age (years)')
    ax.set_ylabel('Number of Individuals')
    return fig
