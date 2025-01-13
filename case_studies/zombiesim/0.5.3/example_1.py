import starsim as ss # starsim is the Starsim framwork
from zombie import * # zombie is a custom zombie library, see zombie.py

# Numerical librarires and utilities
import numpy as np
import pandas as pd
import sciris as sc

# Plotting libraries
import seaborn as sns
from matplotlib import pyplot
import matplotlib.ticker as mtick
pyplot.rcParams['figure.dpi'] = 240

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# ### Basic SIR simulation using the Starsim framework
# 
# * We represent the population using 5,000 agents
# * 3% are selected at random to be "seed" infections.
# * The disease will transmit on a "random" network, contacts between agents will be recreated on every time step. The number of contacts will be Poisson distributed with a mean of 4.
# * The simulation runs in a fraction of a second.
# * We then plot some default channels.

people = ss.People(n_agents=5_000)

sir_pars = dict(
    beta = 0.1,
    init_prev = ss.bernoulli(p=0.03),
    dur_inf = ss.weibull(c=3, scale=10),
    p_death = ss.bernoulli(p=lambda _, sim, uids: sim.people.age[uids]/20),
)
sir = ss.SIR(sir_pars)

network = ss.RandomNet(n_contacts=ss.poisson(lam=4))
sim = ss.Sim(people=people, diseases=sir, networks=network)
sim.run()
sim.plot()
pyplot.savefig('sir.png')