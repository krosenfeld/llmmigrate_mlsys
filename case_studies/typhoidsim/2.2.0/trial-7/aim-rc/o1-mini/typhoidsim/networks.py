
import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

from starsim import defaults as tyd
from starsim import ingest as tyi
from starsim import utils as tyu

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int

__all__ = ["CommunityNet"]


class CommunityNet(ss.DynamicNetwork):
    """ 
    Create an age-assortative network based on a 2D age-mixing pattern.
    
    This network forms connections between agents based on their age groups and
    a predefined age-mixing matrix. It ensures that agents are grouped into
    age cohorts and establishes connections according to the mixing probabilities.
    """
    
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=20  # Duration ensures that relationships persist for `dur` timesteps
        )
        self.update_pars(pars, **kwargs)

        # If age_mixing distribution is not provided, fetch based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Obtain contact rates and age group information
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define the 'age_group' state using an array that stores the age group index for each agent
        self.define_states(
            age_group=ss.Arr(name='age_group', default=0, dtype=ss_int_, label='Age group')
        )
        
        # Initialize the attribute to store the size of each age group
        self.age_group_size = None

        # Initialize two separate randint distributions for generating unique random numbers
        # These are essential for secure and non-repeating edge generation
        self.sim.dists += [
            ss.randint(name=f"{self.key}_rand1", low=0, high=np.iinfo(ss_int_).max),
            ss.randint(name=f"{self.key}_rand2", low=0, high=np.iinfo(ss_int_).max),
        ]

        return

    def get_contact_rates(self):
        """
        Calculate the average number of contacts per day for each age group and the
        proportion matrix representing the probability of contacting another age group.
        
        Returns:
            contact_rate_num (np.ndarray): Integer number of contacts per age group.
            contact_rate_probs (np.ndarray): Proportion matrix of contacts between age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day
        
        # Calculate the total contact rate per source age group to normalize probabilities
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Prevent division by zero
        
        # Normalize to get proportion of contacts to each destination age group
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        
        # Round the contact rates to the nearest integer
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """ Initialize pre-simulation steps """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        Perform post-initialization steps such as assigning age groups and adding initial pairs.
        
        Args:
            add_pairs (bool): Whether to add initial pairs after initialization.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each agent to an age group based on their age and calculate the size of each group.
        """
        # Digitize ages into age groups using predefined lower and upper bounds
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'], [self.pars.age_mixing['age_ub'][-1]]])
        )

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate the proportion of the population in each age group
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate potential contacts based on age mixing probabilities.
        
        Args:
            born (ss.BoolArr): Boolean array indicating agents that are alive and have age > 0.
            n_contacts (int): Number of contacts expected per agent.
        
        Returns:
            tuple: Two arrays containing source and target UIDs for each contact.
        """
        available_uids = born.uids

        # Get all possible unique pair indices (upper triangle to avoid duplicates)
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Retrieve unique random numbers for each potential contact pair
        randint1 = self.sim.dists[f"{self.key}_rand1"].rvs(p1=available_uids[idx1])
        randint2 = self.sim.dists[f"{self.key}_rand2"].rvs(p2=available_uids[idx2])

        # Combine the two random numbers to form a single random value for comparison
        r = tyu.combine_rands(randint1, randint2)

        # Fetch the corresponding age group indices for source and target
        age_group_p1 = self.age_group[available_uids[idx1]]
        age_group_p2 = self.age_group[available_uids[idx2]]
        
        # Retrieve the probability of contact between the respective age groups
        edge_probs = self.age_mix_matrix_probs[age_group_p1, age_group_p2]

        # Determine which contacts occur based on the generated random numbers
        edge = r <= edge_probs

        # Extract the UIDs for successful contacts
        p1 = available_uids[idx1][edge]
        p2 = available_uids[idx2][edge]
        return p1, p2

    def add_pairs(self):
        """
        Generate and append new contact pairs to the network based on the age mixing pattern.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Generate new contact pairs
        p1, p2 = self.get_contacts(born, n_contacts=len(born.uids))
        beta = np.ones(len(p1), dtype=ss_float_)  # Uniform transmission rate for all contacts

        # Determine the duration of each contact
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.ones(len(p1)) * self.pars.dur

        # Append the new contacts to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def plot_age_mixing_heatmap(self):
        """
        Visualize the age mixing matrix as a heatmap.
        
        This provides a graphical representation of the proportion of contacts between
        each pair of age groups.
        """
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 6))
        plt.imshow(self.age_mix_matrix_probs, origin='lower', cmap='viridis', aspect='auto')
        plt.colorbar(label='Proportion of contacts')
        plt.xlabel('Destination Age Group')
        plt.ylabel('Source Age Group')
        plt.title('Age Mixing Heatmap')
        plt.tight_layout()
        plt.show()
        return

    def step(self):
        """
        Execute a single simulation timestep:
        1. End existing pairs whose duration has elapsed.
        2. Reassign age groups based on any changes.
        3. Generate and add new contact pairs.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return
