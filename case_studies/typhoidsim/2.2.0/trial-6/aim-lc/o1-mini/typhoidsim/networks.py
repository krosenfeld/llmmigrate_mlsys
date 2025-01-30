
"""
Define CommunityNet and HouseholdNet classes compatible with the updated starsim library.
"""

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

__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.DynamicNetwork):
    """ 
    Create an age-assortative network based on a 2D age-mixing pattern.
    
    This network dynamically updates connections based on age groups and a predefined age mixing matrix.
    """
    
    def __init__(self, pars=None, key_dict=None, **kwargs):
        """
        Initialize the CommunityNet.
        
        Args:
            pars (dict or ss.Pars): Parameters for the network.
            key_dict (dict): Dictionary defining additional keys and their data types.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define default parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        
        # Update parameters with provided values
        self.update_pars(pars, **kwargs)
        
        # If age_mixing is not provided, fetch it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)
        
        # Get and track useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])
        
        # Add states to the network
        self.add_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        
        # Store the size of each age group
        self.age_group_size = None
        
        return
    
    def get_contact_rates(self):
        """
        Calculate contact rates and age mixing probabilities.
        
        Returns:
            tuple: (contact_rate_num_by_ag_gr, age_mix_matrix_probs)
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day
        # Convert to proportions
        total_rate = contact_rate_matrix.sum(axis=1, keepdims=True)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate
        
        # Integer number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        
        return contact_rate_num, contact_rate_probs
    
    def init_pre(self, sim):
        """
        Pre-initialization steps before the simulation starts.
        
        Args:
            sim (ss.Sim): The simulation instance.
        """
        super().init_pre(sim)
        return
    
    def init_post(self, add_pairs=True):
        """
        Post-initialization steps after the simulation starts.
        
        Args:
            add_pairs (bool): Whether to add initial pairs.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return
    
    def get_age_groups(self):
        """
        Assign each individual to an age group and calculate the size of each group.
        """
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]])
        )
        
        people = self.sim.people
        born = people.alive & (people.age > 0)
        
        # Calculate the size of each age group as a fraction of the active population
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return
    
    def get_contacts(self, born, n_contacts):
        """
        Generate contacts based on the age mixing matrix.
        
        Args:
            born (ss.uids): UIDs of active individuals.
            n_contacts (np.ndarray): Number of contacts per individual.
        
        Returns:
            tuple: Arrays of source and target UIDs.
        """
        available_uids = born.uids
        
        # Find upper triangle indices to avoid duplicate edges
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)
        
        # Get contact probabilities based on age groups
        probs = self.age_mix_matrix_probs[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]]
        ]
        
        # Determine which edges are formed
        edge = np.random.rand(len(probs)) <= probs
        
        source = available_uids[idx1[edge]]
        target = available_uids[idx2[edge]]
        return source, target
    
    def add_pairs(self):
        """
        Add new pairs to the network based on contact rates and age mixing.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        
        # Number of contacts per age group
        number_of_contacts = self.pars.n_contacts.rvs(born.uids) if isinstance(self.pars.n_contacts, ss.Dist) else np.full(len(born.uids), self.pars.n_contacts)
        
        # Round contacts and convert to integers
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)  # One-way contacts
        
        # Generate contacts
        p1, p2 = self.get_contacts(born, number_of_contacts)
        
        # Assign transmission probabilities
        beta = np.ones(len(p1), dtype=ss_float_)
        
        # Assign durations
        dur = self.pars.dur.rvs(p1) if isinstance(self.pars.dur, ss.Dist) else np.full(len(p1), self.pars.dur)
        
        # Append new edges to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return
    
    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the age mixing density using 2D Kernel Density Estimation.

        Args:
            to_plot (str): Whether to base the KDE on 'age' or 'age_group'.

        Returns:
            np.ndarray: Density matrix.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[tyd.min_age:tyd.max_age, tyd.min_age:tyd.max_age]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.age_group[self.p1]
            p2a = self.age_group[self.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        ages = np.vstack([X.ravel(), Y.ravel()])
        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde = np.reshape(kernel(ages).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the age mixing density.
        
        Args:
            to_plot (str): Whether to base the KDE on 'age' or 'age_group'.
        
        Returns:
            matplotlib.figure.Figure: The resulting plot.
        """
        import matplotlib.pyplot as plt

        if to_plot is None:
            to_plot = "age_group"

        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group[self.p1]
            p2a = self.age_group[self.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot) / self.age_group_size.reshape(-1, 1)

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, extent=[xmin, xmax, ymin, ymax], vmin=vmin, vmax=vmax)
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups), self.pars.age_mixing['age_group'], rotation=30)
            plt.yticks(np.arange(self.num_age_groups), self.pars.age_mixing['age_group'][::-1], rotation=30)

        cb = plt.colorbar(im)
        plt.suptitle('Community Network Age Mixing Density (Single Time Step)')
        ax.set_xlabel('Age of Individual (Years)')
        ax.set_ylabel('Age of Contact (Years)')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    Microstructured connectivity between agents. Households can change in size
    if one of their members dies.
    """
    
    def __init__(self, pars=None, key_dict=None, **kwargs):
        """
        Initialize the HouseholdNet.
        
        Args:
            pars (dict or ss.Pars): Parameters for the household network.
            key_dict (dict): Dictionary defining additional keys and their data types.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define default parameters
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20  # Average duration of a household in years
        )
        
        # Update parameters with provided values
        self.update_pars(pars, **kwargs)
        
        # Initialize the distribution
        self.dist = ss.Dist(distname='HouseholdNet')  # Default RNG
        
        return
    
    def init_post(self):
        """
        Post-initialization steps after the simulation starts.
        """
        self.add_pairs()
        return
    
    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        Optimized helper function for getting contacts.
        
        Args:
            inds (np.ndarray): Indices of individuals.
            n_contacts (np.ndarray): Number of contacts per individual.
        
        Returns:
            np.ndarray: Array of source UIDs.
        """
        total_number_of_half_edges = np.sum(n_contacts)
        count = 0
        source = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        for i in range(len(inds)):
            person_id = inds[i]
            n = n_contacts[i]
            source[count: count + n] = person_id
            count += n
        return source
    
    def get_contacts(self, inds, n_contacts):
        """
        Generate contacts based on household structure.
        
        Args:
            inds (ss.uids): UIDs of household heads.
            n_contacts (np.ndarray): Number of contacts per household head.
        
        Returns:
            tuple: Arrays of source and target UIDs.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Reset the RNG manually
        return source, target
    
    def update(self):
        """
        Update the household network by ending old connections and adding new ones.
        """
        self.end_pairs()
        self.add_pairs()
        return
    
    def add_pairs(self):
        """
        Add new household pairs based on the number of contacts and household size distribution.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        
        # Number of contacts per household head
        number_of_contacts = self.pars.n_contacts.rvs(born.uids) if isinstance(self.pars.n_contacts, ss.Dist) else np.full(len(born.uids), self.pars.n_contacts)
        
        # Round contacts and convert to integers
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)  # One-way contacts
        
        # Generate contacts
        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        
        # Assign transmission probabilities
        beta = np.ones(len(p1), dtype=ss_float_)
        
        # Assign durations
        dur = self.pars.dur.rvs(p1) if isinstance(self.pars.dur, ss.Dist) else np.full(len(p1), self.pars.dur)
        
        # Append new edges to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return
    
    def make_households(self):
        """
        [WIP] Assign household heads and generate household structures based on size distribution.
        
        This method should be implemented to handle microstructured household creation.
        """
        pass
    
    def select_household_heads(self, nhh_by_hs):
        """
        Select household heads based on household size distribution.
        
        Args:
            nhh_by_hs (np.ndarray): Number of households by size.
        
        Returns:
            ss.uids: UIDs of selected household heads.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
        else:
            hh_head_age_dist = np.empty((0, 2))  # Placeholder for default distribution
        
        if hh_head_age_dist.size == 0:
            # Default household head age distribution if none provided
            hh_head_age_dist = np.array([
                [0, 50.0],  # Example: age 0 has 50% probability
                [1, 30.0],
                [2, 20.0]
            ])
        
        head_age_probs = hh_head_age_dist[:, 1]
        head_age_probs /= head_age_probs.sum()  # Normalize to sum to 1
        
        # Sample household heads based on age probabilities
        n_households = np.sum(nhh_by_hs)
        head_uids = np.random.choice(
            self.sim.people.uids, 
            size=n_households, 
            p=head_age_probs
        )
        
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust the distribution of household sizes based on the number of agents to add or remove.
    
    Args:
        delta_agents (int): Number of agents to be added or removed.
        nhh_by_hs (np.ndarray): Current number of households by size.
        delta_hh_size (int): Household size to adjust.
    
    Returns:
        tuple: (remaining_delta_agents, updated_nhh_by_hs)
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Generate a distribution of household heads by size and age.
    
    Args:
        nhh_by_hs (np.ndarray): Number of households by size.
        hh_head_age_dist (np.ndarray): Distribution of household head ages.
    
    Returns:
        pd.DataFrame: DataFrame of household head counts by size and age.
    """
    import pandas as pd
    # Total number of households
    n_households = np.sum(nhh_by_hs)
    # Transform to probabilities
    hh_size_dist = nhh_by_hs / n_households
    
    # Calculate household head distribution
    head_distribution = np.outer(hh_size_dist, hh_head_age_dist[:, 1]) * n_households
    df = pd.DataFrame(head_distribution, columns=hh_head_age_dist[:, 0], index=hh_size_dist)
    
    return df
