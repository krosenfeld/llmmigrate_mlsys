
import starsim as ss
import numpy as np

class HouseholdNetwork(ss.Network):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.household_size_dist = None
        self.hh_head_age_dist = None

    def initialize(self, requested_n_agents, location=None):
        # Initialize household size distribution
        if location is not None:
            hhs_bins, hhs_probs = tyi.get_household_size_distribution(location)
        else:
            hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            hhs_probs = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

        self.household_size_dist = ss.choice(p=hhs_probs, a=hh_bins,
                                            name='Household size distribution',
                                            strict=False)

        # Calculate number of households
        av_household_size = np.sum(hhs_bins * hhs_probs)
        n_households = np.round(requested_n_agents / av_household_size)

        # Initialize household head age distribution
        if location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(location)
        else:
            hh_head_age_dist = np.empty((101, 2))
            hh_head_age_dist[:, 0] = np.arange(0, 101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        self.hh_head_age_dist = hh_head_age_dist

    def get_households(self):
        n_households_by_size = np.zeros(len(self.household_size_dist.a), dtype=int)
        for idx, prop in enumerate(self.household_size_dist.p):
            n_households_by_size[idx] = int(prop * self.n_agents)

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        head_age_probs = self.hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        # Sample from array based on calculated probabilities
        head_uids = np.random.choice(self.agents.uids, size=n_households, p=head_age_probs)
        return head_uids

    def adjust_households(self, delta_agents, nhh_by_hs, delta_hh_size):
        sign = -np.sign(delta_agents)
        delta_agents = delta_agents + sign * delta_hh_size
        nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
        return delta_agents, nhh_by_hs

    def generate_household_head_by_size_distribution(self, nhh_by_hs):
        n_households = np.sum(nhh_by_hs)
        hh_size_dist = nhh_by_hs / n_households

        df = pd.DataFrame(np.outer(hh_size_dist, self.hh_head_age_dist[:, 1]) * n_households,
                          columns=self.hh_head_age_dist[:, 0], index=hh_size_dist.index)

        return df
