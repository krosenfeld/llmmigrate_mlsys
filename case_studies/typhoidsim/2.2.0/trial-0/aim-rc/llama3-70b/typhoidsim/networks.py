
import starsim as ss # human
import numpy as np # human
import pandas as pd # human
from . import ingest as tyi # human

class Household:
    def __init__(self, size, head_age):
        self.size = size
        self.head_age = head_age

def get_household_size_distribution(location=None):
    if location is not None:
        # Get distribution from location data
        hhs_bins = tyi.get_household_size_distribution(location)
    else:
        # Default household size distribution
        hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        hhs_probs = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

    return ss.choice(p=hh_probs, a=hh_bins, name='Household size distribution', strict=False)

def select_household_heads(nhh_by_hs):
    if self.pars.location is not None:
        hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
    else:
        hh_head_age_dist = np.empty((101, 2), dtype=int)
        hh_head_age_dist[:, 0] = np.arange(0, 101)
        hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

    head_age_probs = hh_head_age_dist[:, 1]
    n_households = np.sum(nhh_by_hs)

    # Assumes we have all ages represented in head_age_probs
    probs = [head_age_probs[age] for age in self.sim.people.age]
    probs /= np.sum(probs)

    # Sample from array based on calculated probabilities
    head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)

    return head_uids

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs

def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households
    df = pd.DataFrame(np.outer(hh_size_dist[:, 1], hh_head_age_dist[:, 1]) * n_households,
                      columns=hh_head_age_dist[:, 0], index=hh_size_dist[:, 0])
    return df
