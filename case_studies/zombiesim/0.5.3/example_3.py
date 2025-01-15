"""
# # But what do we actually know about zombies?
#
# ![ChatCPT](img/chat.png "ChatGPT Fast Zombies")
#
# Empirical data on Zombies is sparse. Here we analyze common hypotheses from the literature & scientific mechanisms:
#
# | | Scenario Name | Default Value | Scenario Description |
# | --- | --- | --- | --- |
# | 0 | Default assumptions| N/A | Same as above |
# | 1 | More fast zombies| 25% fast | 75% of zombies are fast |
# | 2 | Fast-->slow zombies | 25% fast, forever | 75% of zombies start fast, but decay after about 2y |
# | 3 | Finite infectious period | Infectious forever | Zombies remain infectious for about 5y |
# | 4 | All zombies asymptomatic | All symptomatic | All asymptomatic |
# | 5 | Less death on zombie infection | 25% die | 10% die on zombie infection |
# | 6 | More zombies on natural death | 20% | 50% of natural deaths transform into a zombie |
# | 7 | REALLY BAD | N/A | A worst case scenario |
"""

import warnings
import starsim as ss  # starsim is the Starsim framwork
from zombie import (
    Zombie,
    DeathZombies,
    KillZombies,
    zombie_vaccine,
)  # zombie is a custom zombie library, see zombie.py
from utils import choose_degree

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

scens = {
    "Default assumptions": {},
    "More fast zombies": {"zombie_pars": dict(p_fast=ss.bernoulli(p=0.75))},
    "Fast-->Slow zombies": {
        "zombie_pars": dict(
            p_fast=ss.bernoulli(p=0.75), dur_fast=ss.weibull(c=2, scale=2)
        )
    },
    "Finite infectious period": {
        "zombie_pars": dict(dur_inf=ss.normal(loc=5, scale=2))
    },
    "All zombies asymptomatic": {"zombie_pars": dict(p_symptomatic=ss.bernoulli(p=0))},
    "Less death on zombie infection": {
        "zombie_pars": dict(p_death_on_zombie_infection=ss.bernoulli(p=0.10))
    },
    "More zombies on natural death": {
        "death_pars": dict(p_zombie_on_natural_death=ss.bernoulli(p=0.5))
    },
    "REALLY BAD": {
        "zombie_pars": dict(
            p_fast=ss.bernoulli(p=1.0),
            p_symptomatic=ss.bernoulli(p=0),
            p_death_on_zombie_infection=ss.bernoulli(p=0.50),
        ),
        "death_pars": dict(p_zombie_on_natural_death=ss.bernoulli(p=1.0)),
    },
}


# ### Now make a function that configures and runs a zombie simulation, taking inputs from the user.  When the run is complete, results are returned as a dataframe.
def run_zombies(scen, rand_seed, zombie_pars=None, death_pars=None, intvs=[], **kwargs):
    people = ss.People(n_agents=5_000)  # People

    # Zombies
    zombie_defaults = dict(
        init_prev=0.03,
        beta={"random": 0.05, "maternal": 0.5},
        p_fast=ss.bernoulli(p=0.1),
        p_death_on_zombie_infection=ss.bernoulli(p=0.25),
        p_symptomatic=ss.bernoulli(p=1.0),
    )
    zombie_pars = sc.mergedicts(
        zombie_defaults, zombie_pars
    )  # Override defaults with user-specified parameters
    zombie = Zombie(zombie_pars)

    # Networks
    networks = [
        ss.RandomNet(n_contacts=ss.poisson(lam=choose_degree)),
        ss.MaternalNet(),
    ]

    # Deaths
    death_defaults = dict(
        death_rate=15,  # per 1,000 per year
        p_zombie_on_natural_death=ss.bernoulli(p=0.2),
    )
    death_pars = sc.mergedicts(death_defaults, death_pars)
    deaths = DeathZombies(**death_pars)

    # Births
    births = ss.Pregnancy(fertility_rate=175)  # per 1,000 women 15-49 per year
    demog = [births, deaths]

    # Interventions
    interventions = KillZombies(year=2024, rate=0.1)
    interventions = [interventions] + sc.promotetolist(
        intvs
    )  # Add interventions passed in

    # Create and run the simulation
    sim_pars = dict(
        start=2024, end=2040, dt=0.5, rand_seed=rand_seed, label=scen, verbose=0
    )
    sim = ss.Sim(
        sim_pars,
        people=people,
        diseases=zombie,
        networks=networks,
        demographics=demog,
        interventions=interventions,
    )
    sim.run()

    # Package results
    df = pd.DataFrame(
        {
            "Year": sim.yearvec,
            "Population": sim.results.n_alive,
            "Humans": sim.results.n_alive - sim.results.zombie.n_infected,
            "Zombies": sim.results.zombie.n_infected,
            "Zombie Prevalence": sim.results.zombie.prevalence,
            "Congential Zombies (cum)": sim.results.zombie.cum_congenital,
            "Zombie-Cause Mortality": sim.results.zombie.cum_deaths,
        }
    )
    df["rand_seed"] = rand_seed
    df["Scen"] = scen
    for key, val in kwargs.items():
        df[key] = val

    return df


# Now run all the scenarios, repeating each configuration 3 times (removed parallelization)
n_repeats = 3

results = []
cfgs = []

for skey, scen in scens.items():
    for rand_seed in range(n_repeats):
        cfgs.append({"scen": skey, "rand_seed": rand_seed} | scen)

print(f"Running {len(cfgs)} zombie simulations...")
T = sc.tic()
results += sc.parallelize(run_zombies, iterkwargs=cfgs, serial=True)
print(f"Completed in {sc.toc(T, output=True):.1f}s")
df = pd.concat(results).replace(np.inf, np.nan)

# Display the first few reows of the results data frame
print(df.head())

# Manipulate the data and create a plot using the Seaborn library
dfm = df.melt(
    id_vars=["Scen", "Year", "rand_seed"],
    value_vars=["Humans", "Zombies", "Zombie Prevalence", "Zombie-Cause Mortality"],
    var_name="Channel",
    value_name="Value",
)
g = sns.relplot(
    kind="line",
    data=dfm,
    col="Channel",
    x="Year",
    y="Value",
    hue="Scen",
    hue_order=scens.keys(),
    facet_kws=dict(sharey=False),
    col_wrap=2,
    height=4,
)
g.set(ylim=(0, None))
g.axes[2].yaxis.set_major_formatter(mtick.PercentFormatter(1))
pyplot.savefig("zombie_scenarios.png")


# ### That's alarming! What can we do to slow the spread of zombies?
# Let's consider a vaccine intervention, and see how well it works in each scenario.

# Create a vaccine product and campaign delivery
antizombie_vx = zombie_vaccine(efficacy=0.95)
vx_intv = ss.campaign_vx(
    product=antizombie_vx,
    years=[2028],  # Begin year
    prob=[0.6],  # Coverage
)

# Revise scenarios to see impact of the vaccine
scens_vx = {}
for skey, scen in scens.items():
    scens_vx[skey] = scen.copy()
    scens_vx[skey]["intvs"] = [vx_intv]

results = []
cfgs = []

for skey, scen in scens_vx.items():
    for rand_seed in range(n_repeats):
        cfgs.append(
            {"scen": skey, "rand_seed": rand_seed} | scen
        )  # Merge dicts with pipe operators

print(f"Running {len(cfgs)} zombie simulations with vaccine...")
T = sc.timer()
results += sc.parallelize(run_zombies, iterkwargs=cfgs, serial=True)
T.toc("That took")
df_vx = pd.concat(results)

# Combine results
df["Vx"] = False
df_vx["Vx"] = True
df_all = pd.concat([df, df_vx])

dfm = df_all.melt(
    id_vars=["Scen", "Vx", "Year", "rand_seed"],
    value_vars=["Humans", "Zombies", "Zombie Prevalence", "Zombie-Cause Mortality"],
    var_name="Channel",
    value_name="Value",
)
g = sns.relplot(
    kind="line",
    data=dfm,
    col="Channel",
    x="Year",
    y="Value",
    hue="Scen",
    hue_order=scens.keys(),
    style="Vx",
    facet_kws=dict(sharey=False),
    col_wrap=2,
)
g.set(ylim=(0, None))
g.axes[2].yaxis.set_major_formatter(mtick.PercentFormatter(1))
pyplot.savefig("zombie_scenarios_vx.png")

dfp = df_all.pivot(
    index=["Year", "Scen", "rand_seed"], columns="Vx", values="Zombie-Cause Mortality"
)
dfp["Lives Saved"] = dfp[False] - dfp[True]
pyplot.figure()
g = sns.barplot(data=dfp.reset_index(), x="Lives Saved", y="Scen", order=scens.keys())
pyplot.savefig("zombie_lives_saved.png")
