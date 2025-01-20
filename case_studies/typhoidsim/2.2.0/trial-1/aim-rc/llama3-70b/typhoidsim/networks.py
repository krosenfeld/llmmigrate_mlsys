
class HouseholdSimulator:
    def __init__(self, location=None):
        self.location = location
        self.household_size_dist = self._get_household_size_dist()
        self.hh_head_age_dist = self._get_hh_head_age_dist()

    def _get_household_size_dist(self):
        if self.location is not None:
            # Load household size distribution from location-specific data
            hhs_bins, hhs_probs = tyi.get_household_size_distribution(self.location)
        else:
            # Default household size distribution
            hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            hhs_probs = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]
        return ss.choice(p=hhs_probs, a=hh_bins, name='Household size distribution', strict=False)

    def _get_hh_head_age_dist(self):
        if self.location is not None:
            # Load household head age distribution from location-specific data
            hh_head_age_bins, hh_head_age_probs = tyi.get_household_head_age_distribution(self.location)
        else:
            # Default household head age distribution
            hh_head_age_bins = np.arange(0, 101)
            hh_head_age_probs = np.random.dirichlet(np.ones(101), size=1)[0]
        return hh_head_age_bins, hh_head_age_probs

    def get_households_by_size(self, n_agents):
        av_household_size = np.sum(self.household_size_dist.a * self.household_size_dist.p)
        n_households = np.round(n_agents / av_household_size)
        nhh_by_hs = np.zeros(len(self.household_size_dist.a), dtype=ss_int_)

        for idx, prop in enumerate(self.household_size_dist.p):
            nhh_by_hs[idx] = int(prop * n_households)

        # Adjust households to match requested population size
        delta_agents = n_agents - np.sum([nhh_by_hs[s - 1] * s for s in self.household_size_dist.a])
        while delta_agents != 0:
            new_household_size = self.household_size_dist.rvs(1)
            delta_agents, nhh_by_hs = adjust_households(delta_agents, nhh_by_hs, new_household_size)

        return nhh_by_hs

    def select_household_heads(self, nhh_by_hs):
        n_households = np.sum(nhh_by_hs)
        head_age_probs = self.hh_head_age_dist[1]
        probs = [head_age_probs[age] for age in self.sim.people.age]
        probs /= np.sum(probs)

        # Sample from array based on calculated probabilities
        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households

    # Counts of unique combinations of household heads of a given age and household size
    df = pd.DataFrame(np.outer(hh_size_dist[:, 1], hh_head_age_dist[1]) * n_households,
                      columns=hh_head_age_dist[0], index=hh_size_dist[:, 0])
    return df
