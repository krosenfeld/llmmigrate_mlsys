
# FILENAME: starsim/networks.py

"""
Additional network classes for Starsim, including CommunityNet for age-assortative mixing.
"""

import numpy as np
import scipy.stats as spst
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int

__all__ = ["CommunityNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    
    This network dynamically forms partnerships based on predefined age-mixing matrices.
    
    Args:
        pars (dict or ss.Pars, optional): Parameters to initialize the network. Keys include:
            - age_mixing (dict, optional): Age mixing data with keys 'age_lb', 'age_ub', and 'matrix'.
              If None, obtained based on the 'location' parameter.
            - location (str, optional): Location identifier to fetch age mixing data if 'age_mixing' is None.
            - dur (float or ss.Dist, optional): Duration of partnerships. If a distribution, sampled per partnership.
        key_dict (dict, optional): Additional key-value pairs to define network attributes.
        **kwargs: Additional parameters passed to `ss.DynamcNetwork`.
    
    Attributes:
        contact_rate_num_by_ag_gr (ndarray): Array representing the number of contacts per age group.
        age_mix_matrix_probs (ndarray): Matrix representing the proportion of contacts between age groups.
        num_age_groups (int): Number of defined age groups.
        age_group_size (ndarray): Fractional size of each age group within the eligible population.
    """
    
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define default parameters
        self.define_pars(
            age_mixing=None,        # Age mixing data
            location=None,          # Location identifier to fetch age mixing data
            dur=0.0                  # Partnership duration; 0 ensures new edges each timestep
        )
        self.update_pars(pars, **kwargs)

        # Fetch age mixing data based on location if not provided
        if self.age_mixing is None:
            if self.location is None:
                errormsg = "Either 'age_mixing' or 'location' must be provided to initialize CommunityNet."
                raise ValueError(errormsg)
            self.age_mixing = self.fetch_age_mixing_distribution(self.location)
        
        # Extract contact rates and mixing probabilities
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.age_mixing['age_lb'])

        # Add necessary network states
        self.add_states(
            ss.FloatArr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        
        # Placeholder for age group sizes
        self.age_group_size = None

    def fetch_age_mixing_distribution(self, location):
        """
        Fetch age mixing distribution based on location.
        
        Args:
            location (str): Identifier for the location to fetch age mixing data.
        
        Returns:
            dict: Age mixing data containing 'age_lb', 'age_ub', and 'matrix'.
        
        Note:
            This function should be implemented to retrieve age mixing matrices for different locations.
            For demonstration, a synthetic age mixing matrix is returned.
        """
        # Placeholder implementation: Replace with actual data ingestion logic
        # Example synthetic data for demonstration purposes
        age_mixing = {
            'age_lb': [0, 15, 30, 45, 60],
            'age_ub': [15, 30, 45, 60, 100],
            'matrix': np.array([
                [10,  5,  2,  1,  0.5],
                [ 5, 20, 10,  5,  2],
                [ 2, 10, 15, 10,  5],
                [ 1,  5, 10, 20, 10],
                [0.5, 2,  5, 10, 15]
            ])
        }
        return age_mixing

    def get_contact_rates(self):
        """
        Calculate contact rates and mixing probabilities based on the age mixing matrix.
        
        Returns:
            tuple: 
                - contact_rate_num_by_ag_gr (ndarray): Total number of contacts per age group.
                - age_mix_matrix_probs (ndarray): Proportion of contacts between age groups.
        """
        contact_rate_matrix = self.age_mixing['matrix']  # Average contacts per day
        
        # Calculate total contacts per age group to normalize mixing probabilities
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Prevent division by zero
        age_mix_matrix_probs = contact_rate_matrix / total_rate[:, np.newaxis]
        
        # Calculate integer number of contacts per age group
        contact_rate_num_by_ag_gr = np.round(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        
        return contact_rate_num_by_ag_gr, age_mix_matrix_probs

    def init_pre(self, sim):
        """ Initialize pre-simulation setups """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """ Initialize post-simulation setups """
        self.assign_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def assign_age_groups(self):
        """ Assign each individual to an age group based on their age """
        age_lb = np.array(self.age_mixing['age_lb'])
        age_ub = np.array(self.age_mixing['age_ub'])
        bins = np.concatenate((age_lb, [age_ub[-1]]))  # Ensure the last bin is inclusive
        
        # Digitize ages into age groups
        self.age_group[:] = np.digitize(self.sim.people.age[:], bins) - 1  # Age groups start at 0
        
        # Identify eligible individuals
        eligible = self.sim.people.alive & (self.sim.people.age > 0)
        
        # Calculate fractional size of each age group
        self.age_group_size = np.bincount(self.age_group[eligible.uids],
                                          weights=np.ones(len(eligible.uids)) / len(eligible.uids))
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate potential contacts based on age mixing probabilities.
        
        Args:
            born (ss.Arr): Array indicating eligible individuals (alive and age > 0).
            n_contacts (ndarray): Number of contacts per individual.
        
        Returns:
            tuple: Arrays of source (p1) and target (p2) indices for new contacts.
        """
        available_uids = born.uids
        n_available = len(available_uids)
        
        # Generate all possible unique pairs (upper triangle to avoid duplicates)
        idx1, idx2 = np.triu_indices(n_available, k=1)
        
        if len(idx1) == 0:
            return np.array([], dtype=ss_int_), np.array([], dtype=ss_int_)
        
        # Retrieve age groups for source and target
        ag_p1 = self.age_group[available_uids[idx1]]
        ag_p2 = self.age_group[available_uids[idx2]]
        
        # Retrieve edge probabilities from age mixing matrix
        edge_probs = self.age_mix_matrix_probs[ag_p1, ag_p2]
        
        # Draw random numbers to determine if an edge exists
        random_values = np.random.uniform(size=len(edge_probs))
        edges = random_values <= edge_probs
        
        # Extract actual contacts
        p1 = available_uids[idx1[edges]]
        p2 = available_uids[idx2[edges]]
        
        return p1, p2

    def add_pairs(self):
        """
        Add new contact pairs based on age mixing and contact rates.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        
        if isinstance(self.pars.n_contacts, ss.Dist):
            # Sample number of contacts from a distribution
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            # Use a fixed number of contacts
            number_of_contacts = np.full(self.num_age_groups, self.pars.n_contacts)
        
        # Assign contacts per individual (one-way)
        number_of_contacts = np.round(number_of_contacts / 2).astype(ss_int_)
        
        p1, p2 = self.get_contacts(born, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)  # Transmission probability per contact
        
        # Sample duration from a distribution if provided
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur)
        
        # Append new contacts to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def update(self):
        """
        Update the network at each simulation step:
            1. End existing contacts if their duration has expired.
            2. Re-assign age groups based on current ages.
            3. Add new contacts based on age mixing.
        """
        self.end_pairs()
        self.assign_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the age mixing density using Kernel Density Estimation (KDE).
        
        Args:
            to_plot (str, optional): Specify whether to estimate based on 'age' or 'age_group'. 
        
        Returns:
            ndarray: KDE matrix representing age mixing density.
        """
        if to_plot in ['age', 'ages']:
            # Define the grid based on age ranges
            X, Y = np.mgrid[self.age_mixing['age_lb'][0]:self.age_mixing['age_ub'][-1]:1, 
                           self.age_mixing['age_lb'][0]:self.age_mixing['age_ub'][-1]:1]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            # Define the grid based on age groups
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
        Plot the age-group by age-group density matrix.
        
        Args:
            to_plot (str, optional): Specify whether to plot based on 'age' or 'age_group'.
        
        Returns:
            Figure: Matplotlib figure object containing the plot.
        """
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
            ax.plot(p1a, p2a, '.',
                    markerfacecolor='dodgerblue', alpha=0.1,
                    markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            # Plot density
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                          extent=[xmin, xmax, ymin, ymax],
                          vmin=vmin, vmax=vmax)

        if to_plot in ['age_group', 'age_groups', 'age_bins']:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                          vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_lb'],
                       rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_lb'][::-1],
                       rotation=30)
        cb = plt.colorbar(im)
        plt.suptitle('Community Network Age Mixing Density (Single Time Step)')
        ax.set_xlabel('Age of Individual (years)')
        ax.set_ylabel('Age of Contact (years)')
        return fig
