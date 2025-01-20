import matplotlib.pyplot as plt # human
import numpy as np # human

class StarsimPlotter:
    def __init__(self, ss):
        self.ss = ss

    def plot_starsim(self, filename=None, **kwargs):
        fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))
        axs = axs.flatten()

        for ax, data in zip(axs, [self.ss.prevalence, self.ss.incidence, self.ss.vaccine_coverage, self.ss.hospitalization]):
            ax.plot(data)
            ax.set_title(data.name)

        if filename:
            plt.savefig(filename, **kwargs)
        else:
            plt.show()

    def plot_waterfall(self, data, filename=None, **kwargs):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.fill_between(range(len(data)), data, step="pre", alpha=0.4)
        ax.plot(data, drawstyle="steps")
        ax.set_title("Waterfall Plot")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")

        if filename:
            plt.savefig(filename, **kwargs)
        else:
            plt.show()

    def plot_stacked_bar(self, data, filename=None, **kwargs):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(range(len(data)), data, width=0.5)
        ax.set_title("Stacked Bar Plot")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")

        if filename:
            plt.savefig(filename, **kwargs)
        else:
            plt.show()

    def plot_kde(self, data, xticks=None, yticks=None, filename=None, **kwargs):
        from scipy.stats import gaussian_kde # human

        fig, ax = plt.subplots(figsize=(8, 6))
        kde = gaussian_kde(data)
        x = np.linspace(min(data), max(data), 1000)
        ax.plot(x, kde(x))
        if xticks:
            ax.set_xticks(xticks)
        if yticks:
            ax.set_yticks(yticks)
        ax.set_title("Kernel Density Estimate")
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")

        if filename:
            plt.savefig(filename, **kwargs)
        else:
            plt.show()
