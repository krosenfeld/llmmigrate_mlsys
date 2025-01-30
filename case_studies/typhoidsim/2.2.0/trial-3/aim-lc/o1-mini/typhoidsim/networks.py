
import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

from . import defaults as tyd
from . import ingest as tyi
from . import utils as tyu

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int

__all__ = ["CommunityNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    
    This network dynamically updates its connections based on age groups and mixing probabilities.
    
    **Parameters:**
        pars (dict): Parameters for the network, including:
            - age_mixing (str or dict): Predefined age mixing distribution or location to fetch it.
            - location (str): Geographic location to fetch age mixing distribution.
            - dur (int): Duration of connections; 0 ensures new random edges are formed each timestep.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define default parameters using the updated define_pars method
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        # If age_mixing is not provided, fetch it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Get and track useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define the age_group state using the updated Arr class
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # Initialize the size of each age group
        self.age_group_size = None

        return

    def get_contact_rates(self):
        """
        Get average number of total contacts per day for each age group and
        a matrix of the average proportion of contacts between age groups.
        
        Returns:
            contact_rate_num (np.ndarray): Number of contacts per age group.
            contact_rate_probs (np.ndarray): Proportion of contacts between age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day
        # Transform into proportion of contacts in each age bin
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Get integer number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """
        Pre-initialization steps before the simulation starts.
        
        Args:
            sim (Sim): The simulation instance.
        """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        Post-initialization steps after the simulation starts.
        
        Args:
            add_pairs (bool): Whether to add initial pairs immediately after initialization.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each person to an age group and calculate the size of each group.
        """
        # Digitize ages into age groups based on age_lb and age_ub with the updated Utils
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'],
                            self.pars.age_mixing['age_ub'][-1:]])
        )

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate the size of each age group as a fraction of the total population
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts based on age mixing probabilities.
        
        Args:
            born (ss.BoolArr): Array indicating living agents.
            n_contacts (np.ndarray): Number of contacts per agent.
        
        Returns:
            tuple: Arrays of source and target UIDs for contacts.
        """
        available_uids = born.uids

        # Get all possible upper triangle connections
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Calculate contact probabilities based on age mixing
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)
        edge_probs = probs[self.age_group[available_uids[idx1]],
                           self.age_group[available_uids[idx2]]]
        
        # Determine which edges are formed based on probabilities
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Generate and add new contact pairs based on the age mixing pattern.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        
        # Determine number of contacts per agent
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = sc.randround(self.pars.n_contacts / 2).astype(ss_int_)  # One-way contacts

        # Generate contacts
        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self):
       """
       [WIP]: Define mechanisms to create and manage households based on size distributions.
       """
       # Implementation pending based on specific requirements
       pass

    def init_location_hh_data(self):
        """ 
        Initialize location-specific household data.
        
        This method should set class attributes related to household distributions
        based on geographic location or other criteria.
        """
        # Implementation pending based on specific requirements
        pass

    def get_households(self):
        """
        Calculate the number of households of each size based on the population size
        and household size distribution.
        
        Returns:
            np.ndarray: Array counting households by size.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = tyi.get_household_size_distribution(self.pars.location)
            hhs_bins = hhs_dist[:, 0]
            hhs_props = hhs_dist[:, 1] / 100.0
        else:
            # Default household size distribution
            hhs_bins = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            hhs_props = np.array([0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06])

        # Create a household size distribution using the updated ss.choice
        household_size_dist = ss.choice(
            p=hhs_props, a=hhs_bins,
            name='Household size distribution',
            strict=False
        )

        av_household_size = np.sum(hhs_bins * hhs_bins)
        n_households = np.round(requested_n_agents / av_household_size)
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Calculate number of agents based on household distributions
        resulting_n_agents = np.sum([
            n_households_by_size[s - 1] * s for s in hhs_bins
        ], dtype=int)

        # Adjust households to match the requested number of agents
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff,
                n_households_by_size,
                new_household_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Select household heads based on age distributions.
        
        Args:
            nhh_by_hs (np.ndarray): Number of households by size.
        
        Returns:
            np.ndarray: UIDs of selected household heads.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
        else:
            # Default household head age distribution
            hh_head_age_dist = np.empty((101, 2))
            hh_head_age_dist[:, 0] = np.arange(0, 101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        # Calculate probabilities based on household head age distribution
        probs = head_age_probs[self.sim.people.age[:]]
        probs /= np.sum(probs)

        # Sample household heads based on probabilities
        head_uids = np.random.choice(
            self.sim.people.uids, size=n_households, p=probs
        )

        return head_uids
