
# FILENAME: starsim/communitynet.py

"""
Define the CommunityNet class for age-assortative networks based on a 2D age-mixing pattern.
"""

import numpy as np
import sciris as sc
import starsim as ss
from starsim.distributions import multi_random

__all__ = ["CommunityNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.

    This network dynamically forms connections between individuals based on their age groups
    and an age-mixing matrix. It ensures that individuals are paired according to specified
    contact rates and age-based probabilities.

    Args:
        pars (dict, optional): Dictionary of parameters to override defaults.
        key_dict (dict, optional): Dictionary of additional edge attributes.
        **kwargs: Additional keyword arguments to update parameters.

    Parameters:
        age_mixing (dict, optional): Specifies the age mixing distribution with keys 'age_lb',
                                     'age_ub', and 'matrix'. If None, it is obtained
                                     from the specified location.
        location (str): Location identifier to fetch default age mixing distributions.
        dur (float or ss.Dist): Duration of the connections. If a distribution is provided,
                                 durations are sampled from it; otherwise, a constant duration is used.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing=None,          # Age mixing distribution
            location='Chile',        # Location to determine age mixing
            dur=0                      # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        if self.p.age_mixing is None:
            self.p.age_mixing = ss.ingest.get_age_mix_distribution(self.p.location)

        # Get and track useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.p.age_mixing['age_lb'])

        # Define additional states
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # Initialize age group sizes
        self.age_group_size = None

    def get_contact_rates(self):
        """
        Calculate the number of contacts per age group and the proportion matrix.

        Returns:
            tuple: (contact_rate_num_by_ag_gr, age_mix_matrix_probs)
        """
        contact_rate_matrix = self.p.age_mixing['matrix']  # Average contacts per day
        # Convert to proportions to represent the probability distribution
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Prevent division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Round contact rates to integer values
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """
        Initialization steps before the simulation starts.

        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        return

    def init_post(self):
        """
        Post-initialization steps after the simulation is set up.
        """
        self.get_age_groups()
        self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each individual to an age group and calculate the size of each group.
        """
        # Define age bins based on lower bounds and upper bound of the last group
        age_bins = np.concatenate([self.p.age_mixing['age_lb'], [self.p.age_mixing['age_ub'][-1]]])
        # Digitize ages to assign age groups
        self.age_group[:] = np.digitize(self.sim.people.age[:], bins=age_bins, right=False)

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate the fraction of the population in each age group
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts based on the age-mixing pattern.

        Args:
            born (BoolArr): Boolean array indicating active individuals.
            n_contacts (array): Number of contacts per individual.

        Returns:
            tuple: Arrays of source and target indices for new contacts.
        """
        available_uids = born.uids

        # Generate all possible unique pair indices (upper triangle)
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Fetch the corresponding UIDs
        i1 = available_uids[idx1]
        i2 = available_uids[idx2]

        # Combine UIDs to generate unique random values per edge
        r = ss.utils.combine_rands(i1, i2)  # Ensure this utility is properly defined in starsim.utils

        # Fetch the probability of connection based on age mixing
        edge_probs = self.age_mix_matrix_probs[self.age_group[i1],
                                              self.age_group[i2]]
        edge = r <= edge_probs.astype(ss_float_)

        source = idx1[edge]
        target = idx2[edge]
        return source, target

    def add_pairs(self):
        """
        Generate and add new pairs to the network based on the age-mixing pattern.

        Returns:
            int: Number of new pairs added.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        n_contacts = self.contact_rate_num_by_ag_gr[self.age_group[born.uids]]

        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        # Sample durations if a distribution is provided
        if isinstance(self.p.dur, ss.Dist):
            dur = self.p.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.p.dur)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return len(p1)

    # No step method needed as the external step_handler calls update accordingly.
