"""
### We can also look at multiplie co-transmitting zombie phenotypes
* Separate fast and slow zombies in to separate "diseases"
* Being infected with one gives immunity to the other, using a "connector"
* Main difference is that fast (slow) create new fast (slow) zombies on infection, instead of just random
"""

import warnings
import starsim as ss  # starsim is the Starsim framwork
from zombie import (
    Zombie,
    DeathZombies,
    KillZombies,
    ZombieConnector,
)  # zombie is a custom zombie library, see zombie.py

# Numerical librarires and utilities
import numpy as np
import pandas as pd
import sciris as sc

# Plotting libraries
import seaborn as sns
from matplotlib import pyplot
import matplotlib.ticker as mtick

pyplot.rcParams["figure.dpi"] = 240

warnings.simplefilter(action="ignore", category=FutureWarning)


def run_multizombie(rand_seed):
    people = ss.People(n_agents=5_000)  # People

    # Start with parameters for slow zombies
    slow_zombie_pars = dict(
        init_prev=0.03,
        beta={"random": ss.beta(0.05), "maternal": ss.beta(0.5)},
        p_fast=ss.bernoulli(p=0),  # <--- Notice NONE are fast
        p_death_on_zombie_infection=ss.bernoulli(p=0.25),
        p_symptomatic=ss.bernoulli(p=1.0),
    )
    slow_zombie = Zombie(slow_zombie_pars, name="slow_zombie")

    # Now create fast zombies
    fast_zombie_pars = slow_zombie_pars.copy()
    fast_zombie_pars["p_fast"] = ss.bernoulli(p=1)  # <-- Notice ALL are fast
    fast_zombie = Zombie(fast_zombie_pars, name="fast_zombie")

    zombies = [fast_zombie, slow_zombie]

    connector = (
        ZombieConnector()
    )  # Interaction between slow and fast zombies (full cross protection)

    def choose_degree(self, sim, uids):
        mean_degree = np.full(fill_value=4, shape=len(uids))
        zombie = sim.diseases["fast_zombie"]
        is_fast = zombie.infected[uids] & zombie.fast[uids]
        mean_degree[is_fast] = 50
        return mean_degree

    networks = [
        ss.RandomNet(n_contacts=ss.poisson(lam=choose_degree)),
        ss.MaternalNet(),
    ]

    death_pars = dict(
        death_rate=15,  # per 1,000 per year
        p_zombie_on_natural_death=ss.bernoulli(p=0.2),
    )
    deaths = DeathZombies(**death_pars)
    births = ss.Pregnancy(fertility_rate=175)  # per 1,000 women 15-49 per year
    demog = [births, deaths]

    killzombies = KillZombies(year=2024, rate=0.1)

    sim_pars = dict(start=2024, stop=2040, dt=0.5, rand_seed=rand_seed, verbose=0)
    sim = ss.Sim(
        sim_pars,
        people=people,
        diseases=zombies,
        networks=networks,
        demographics=demog,
        interventions=killzombies,
        connectors=connector,
    )
    sim.run()

    # Package results by zombie speed
    dfs = []
    for speed in ["Fast", "Slow"]:
        res = sim.results.fast_zombie if speed == "Fast" else sim.results.slow_zombie
        df = pd.DataFrame(
            {
                "Year": sim.timevec,
                "Number of Zombies": res.n_infected,
                "Prevalence": res.prevalence,
                "Zombie-Cause Mortality": res.cum_deaths,
            }
        )
        df["rand_seed"] = rand_seed
        df["Speed"] = speed
        dfs.append(df)

    return pd.concat(dfs)


# ### Run variant simulations and plot results

n_repeats = 3
T = sc.tic()
results = sc.parallelize(
    run_multizombie, iterkwargs={"rand_seed": range(n_repeats)}, serial=True
)
print(f"That took: {sc.toc(T, output=True):.1f}s")
dfv = pd.concat(results)

# Manipulate the data and create a plot using the Seaborn library
ch = dfv.columns.drop(["Year", "Speed", "rand_seed"])
dfm = dfv.melt(
    id_vars=["Year", "Speed", "rand_seed"],
    value_vars=ch,
    var_name="Channel",
    value_name="Value",
)
g = sns.relplot(
    kind="line",
    data=dfm,
    col="Channel",
    hue="Speed",
    x="Year",
    y="Value",
    facet_kws=dict(sharey=False),
    height=3,
)
g.set(ylim=(0, None))
g.axes[0][1].yaxis.set_major_formatter(mtick.PercentFormatter(1))
pyplot.savefig("zombie_multi.png")
