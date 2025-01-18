"""
### But we want ZOMBIES!!!

A deep meta-analysis of recent and historical literature reveals that there are at least three transmission routes:
1. Be attacked by a zombie, and survive!
2. Acquire zombiism congenitally through vertical transmission during the prenatal period.
3. Die of natural causes and be transformed into a zombie upon death.

**Zombie** is an extension of the SIR disease that adds some important features:
  * **p_fast** is the probability of zombie being fast, choosing 10% here based on my research. Fast zombies more contacts than slow zombies.
  * **dur_fast** is the duration of a zombie being fast before reverting to slow, default 1000 years.
  * **dur_inf** is the duration of zombie infection, default is 1000 years. Once a zombie, always a zombie!
  * **p_symptomatic** is the probability of showing symptoms, default assumption is 100%.
  * **p_death_on_zombie_infection** is the probability of death when converting to a zombie.

**DeathZombies** is an extension of the base **Deaths** demographic class that captures people at natural death and potentially makes them zombies
  * **p_zombie_on_natural_death** is the probability of becoming a zombie on death due to natural causes

The **Pregnancy** and **MaternalNet** modules work together to simulate pregnancy, forming network connections between mothers and pre-birth children on which disease (zombie) transmission can occur.

We include an intervention, **KillZombies** that kills only *symptomatic* zombies.

Configuring and running the simulation from 2024 to 2040 takes less than one second.
Showing built-in plots, although it is easy to generate alternative figures stored in sim.results.
"""

import warnings
import starsim as ss  # starsim is the Starsim framwork
from zombie import (
    Zombie,
    DeathZombies,
    KillZombies,
)  # zombie is a custom zombie library, see zombie.py
from utils import choose_degree  # utils is a custom utils library, see utils.py

# Plotting libraries
from matplotlib import pyplot

pyplot.rcParams["figure.dpi"] = 240


warnings.simplefilter(action="ignore", category=FutureWarning)

people = ss.People(n_agents=5_000)  # People, as before

# Configure and create an instance of the Zombie class
zombie_pars = dict(
    init_prev=0.03,
    beta={"random": ss.beta(0.05), "maternal": ss.beta(0.5)},
    p_fast=ss.bernoulli(p=0.1),
    p_death_on_zombie_infection=ss.bernoulli(p=0.25),
    p_symptomatic=ss.bernoulli(p=1.0),
)
zombie = Zombie(zombie_pars)

# We create two network layers, random and maternal
networks = [ss.RandomNet(n_contacts=ss.poisson(lam=choose_degree)), ss.MaternalNet()]

# Configure and create demographic modules
death_pars = dict(
    death_rate=15,  # per 1,000
    p_zombie_on_natural_death=ss.bernoulli(p=0.2),
)
deaths = DeathZombies(**death_pars)
births = ss.Pregnancy(fertility_rate=175)  # per 1,000 women 15-49 annually
demog = [births, deaths]

# Create an intervention that kills symptomatic zombies
interventions = KillZombies(year=2024, rate=0.1)

# And finally bring everything together in a sim
sim_pars = dict(start=2024, stop=2040, dt=0.5, verbose=0)
sim = ss.Sim(
    sim_pars,
    people=people,
    diseases=zombie,
    networks=networks,
    demographics=demog,
    interventions=interventions,
)

# Run the sim and plot results
sim.run()
sim.plot("zombie")
pyplot.savefig("zombie.png")
