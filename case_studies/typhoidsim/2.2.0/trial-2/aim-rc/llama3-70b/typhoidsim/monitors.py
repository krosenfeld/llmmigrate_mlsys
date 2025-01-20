
import matplotlib.pyplot as plt

def plot_starsim_results(ss, figsize=(10, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    for key, res in ss.results.items():
        ax.plot(res, label=key)
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.legend()
    return fig
