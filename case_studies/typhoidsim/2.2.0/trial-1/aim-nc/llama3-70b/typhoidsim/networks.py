
import starsim as ss

class HouseholdNetwork(ss.Network):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def generate_households(self, requested_n_agents):
        # Define household size distribution
        hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

        household_size_dist = ss.choice(p=hhProps, a=hhBins, name='Household size distribution', strict=False)

        av_household_size = np.sum(hhs_bins * hhs_props)
        n_households = np.round(requested_n_agents / av_household_size)
        nhh_by_hs = np.zeros(len(hhs_bins), dtype=int)

        for idx, prop in enumerate(hhs_props):
            nhh_by_hs[idx] = int(prop * n_households)

        # Calculate number of agents we would have based on the household distributions
        resulting_n_agents = np.sum([nhh_by_hs[s - 1] * s for s in hhs_bins], dtype=int)

        # Check difference between requested population size and expected based on household data
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, nhh_by_hs = adjust_households(n_agents_diff, nhh_by_hs, new_household_size)

        return nhh_by_hs

    def select_household_heads(self, nhh_by_hs):
        # Define household head age distribution
        hh_head_age_dist = np.empty((101, 2), dtype=float)
        hh_head_age_dist[:, 0] = np.arange(0, 101)
        hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        # Assumes we have all ages represented in head_age_probs
        probs = [head_age_probs[age] for age in self.people.age]
        probs /= np.sum(probs)

        # Sample from array based on calculated probabilities
        head_uids = np.random.choice(self.people.uid, size=n_households, p=probs)

        return head_uids

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjusts the distribution of households sizes (and the total number of
    households as a consequence) based on a specified number of people that need
    to be added or removed.

    Args:
        delta_agents (int): Number of agents to be added or removed. If
        negative, people are added. If is positive, people are removed.
        nhh_by_hs (np.array): number of household of a given size (current distribution/count) .
        delta_hh_size (int): The size of the household to be added or removed.

    Returns:
       delta_agents (int): number of remaining agents to be added or removed
       nhh_by_hs (np.array): adjusted number of household of a given size.
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs

def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Args:
        nhh_by_hs (np.array): number of household of a given size (current distribution/count) .
        hh_head_age_dist (int): current distribution of household head ages.

    Returns:

    """
    import pandas as pd
    # Total number of households
    n_households = np.sum(nhh_by_hs)
    # Transform to probabilities
    hh_size_dist = nhh_by_hs / n_households

    # Counts of unique combinations of household heads of a given age and household size
    df = pd.DataFrame(np.outer(hh_size_dist[:, 1], hh_head_age_dist[:, 1]) * n_households,
                      columns=hh_head_age_dist[:, 0], index=hh_size_dist[:, 0])

    return df

# Example usage:
net = HouseholdNetwork()
nhh_by_hs = net.generate_households(10000)
head_uids = net.select_household_heads(nhh_by_hs)
