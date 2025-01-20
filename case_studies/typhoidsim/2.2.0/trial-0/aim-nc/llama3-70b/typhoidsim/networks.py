
import starsim as ss
import numpy as np

class HouseholdNetwork(ss.Network):
    def __init__(self, name, population_size):
        super().__init__(name)
        self.population_size = population_size
        self.household_size_dist = None
        self.hh_head_age_dist = None

    def generate_households(self):
        # Generate household size distribution
        hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]
        self.household_size_dist = ss.choice(p=hh_props, a=hh_bins, name='Household size distribution', strict=False)

        # Generate number of households by size
        av_household_size = np.sum(hhs_bins*hh_props)
        n_households = np.round(self.population_size / av_household_size)
        self.nhh_by_hs = np.zeros(len(hhs_bins), dtype=int)
        for idx, prop in enumerate(hh_props):
            self.nhh_by_hs[idx] = int(prop * n_households)

        # Adjust households to match population size
        delta_agents = self.population_size - np.sum([self.nhh_by_hs[s-1]*s for s in hhs_bins])
        while delta_agents != 0:
            new_household_size = self.household_size_dist.rvs(1)
            delta_agents, self.nhh_by_hs = adjust_households(delta_agents, self.nhh_by_hs, new_household_size)

    def select_household_heads(self):
        # Generate household head age distribution
        if self.hh_head_age_dist is None:
            hh_head_age_dist = np.empty((101, 2), dtype=float)
            hh_head_age_dist[:, 0] = np.arange(0, 101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]
        else:
            hh_head_age_dist = self.hh_head_age_dist

        # Sample household heads
        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(self.nhh_by_hs)
        probs = [head_age_probs[age] for age in range(101)]
        probs /= np.sum(probs)
        head_uids = np.random.choice(range(101), size=n_households, p=probs)

        return head_uids

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign*delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs

def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households
    df = pd.DataFrame(np.outer(hh_size_dist, hh_head_age_dist[:, 1]) * n_households,
                      columns=hh_head_age_dist[:, 0], index=hh_size_dist.index)
    return df

# Example usage:
network = HouseholdNetwork("Household Network", 10000)
network.generate_households()
head_uids = network.select_household_heads()
print(head_uids)
