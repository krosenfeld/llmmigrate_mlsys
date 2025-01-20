
class Starsim:
    def __init__(self, location=None):
        self.location = location

    def get_household_size_distribution(self):
        if self.location is not None:
            hhs_bins, hhs_props = tyi.get_household_size_distribution(self.location)
        else:
            hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

        return ss.choice(p=hhs_props, a=hhs_bins, name='Household size distribution', strict=False)

    def get_household_head_age_distribution(self):
        if self.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.location)
        else:
            hh_head_age_dist = np.empty((101, 2), dtype=object)
            hh_head_age_dist[:, 0] = np.arange(0, 101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        return hh_head_age_dist

    def adjust_households(self, delta_agents, nhh_by_hs, delta_hh_size):
        sign = -np.sign(delta_agents)
        delta_agents += sign * delta_hh_size
        nhh_by_hs[delta_hh_size - 1] += sign
        return delta_agents, nhh_by_hs

    def select_household_heads(self, nhh_by_hs):
        hh_head_age_dist = self.get_household_head_age_distribution()
        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        probs = [head_age_probs[age] for age in self.sim.people.age]
        probs /= np.sum(probs)

        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)
        return head_uids

    def generate_household_head_by_size_distribution(self, nhh_by_hs):
        hh_head_age_dist = self.get_household_head_age_distribution()
        n_households = np.sum(nhh_by_hs)
        hh_size_dist = nhh_by_hs / n_households
        df = pd.DataFrame(np.outer(hh_size_dist, hh_head_age_dist[:, 1]) * n_households,
                          columns=hh_head_age_dist[:, 0], index=hh_size_dist[:, 0])
        return df

    def get_number_of_households_by_size(self, requested_n_agents):
        av_household_size = np.sum(hhs_bins * hhs_props)
        n_households = np.round(requested_n_agents / av_household_size)
        nhh_by_hs = np.zeros(len(hhs_bins), dtype=int)

        for idx, prop in enumerate(hhs_props):
            nhh_by_hs[idx] = int(prop * n_households)

        resulting_n_agents = np.sum([nhh_by_hs[s - 1] * s for s in hhs_bins])
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = self.get_household_size_distribution().rvs(1)
            n_agents_diff, nhh_by_hs = self.adjust_households(n_agents_diff, nhh_by_hs, new_household_size)

        return nhh_by_hs
