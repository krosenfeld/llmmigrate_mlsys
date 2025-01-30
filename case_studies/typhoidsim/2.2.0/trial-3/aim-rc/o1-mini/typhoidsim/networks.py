
import numpy as np
import numba as nb
import pandas as pd
import scipy.stats as spst

import sciris as sc
import starsim as ss

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int

__all__ = ["CommunityNet"]


class CommunityNet(ss.DynamicNetwork):
    """Create an age-assortative network based on a 2D age-mixing pattern."""

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define default parameters
        self.define_pars(
            age_mixing=None,          # Age mixing dictionary
            location='Chile',         # Location for default age mixing
            dur=0,                     # Duration of edges in years; 0 means persistent
        )
        self.update_pars(pars, **kwargs)

        # If age_mixing is not provided, generate it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = self.get_age_mix_distribution(self.pars.location)

        # Process contact rates based on age mixing matrix
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define states
        self.add_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # Initialize age group size
        self.age_group_size = None

        return

    def get_age_mix_distribution(self, location):
        """
        Retrieve the age mixing distribution based on location.
        If location-specific data is unavailable, default to a generic distribution.
        """
        # Placeholder for loading age mixing data based on location
        # In practice, this could load from a file or a predefined dataset
        # For demonstration, we'll use a default matrix

        # Example age mixing matrix for demonstration purposes
        # Rows: Source age groups, Columns: Destination age groups
        age_mix_matrix = np.array([
            [5, 2, 1],  # Age group 0
            [2, 5, 2],  # Age group 1
            [1, 2, 5],  # Age group 2
        ], dtype=ss_float_)

        age_mixing = {
            'age_lb': [0, 15, 30],       # Lower bounds of age groups
            'age_ub': [15, 30, 45],      # Upper bounds of age groups
            'matrix': age_mix_matrix     # Age mixing matrix
        }
        return age_mixing

    def get_contact_rates(self):
        """
        Calculate the number of contacts per age group and the probability matrix.
        
        Returns:
            contact_rate_num_by_ag_gr (np.ndarray): Number of contacts per source age group.
            age_mix_matrix_probs (np.ndarray): Probability matrix for destination age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Contacts per day per age group
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        age_mix_matrix_probs = contact_rate_matrix / total_rate[:, np.newaxis]
        contact_rate_num_by_ag_gr = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        return contact_rate_num_by_ag_gr, age_mix_matrix_probs

    def init_pre(self, sim):
        """Initialize pre-simulation setup."""
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """Initialize post-simulation setup."""
        self.assign_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def assign_age_groups(self):
        """Assign each individual to an age group based on their age."""
        # Define age bins
        age_lb = self.pars.age_mixing['age_lb']
        age_ub = self.pars.age_mixing['age_ub']
        bins = np.concatenate([age_lb, [age_ub[-1]]])  # Ensure last bin includes the upper bound

        # Digitize ages to assign age groups
        self.age_group[:] = self.digitize_ages(self.sim.people.age[:], bins)

        # Calculate the size of each age group
        born = self.sim.people.alive & (self.sim.people.age > 0)
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    @staticmethod
    @nb.njit(fastmath=True, cache=True)
    def digitize_ages(ages, bins):
        """
        Digitize ages into defined bins using a numba-optimized function.
        
        Args:
            ages (np.ndarray): Array of ages.
            bins (np.ndarray): Array of bin edges.
        
        Returns:
            age_group (np.ndarray): Array of age group indices.
        """
        age_group = np.zeros(len(ages), dtype=ss_int_)
        for i in range(len(ages)):
            assigned = False
            for j in range(len(bins) - 1):
                if bins[j] <= ages[i] < bins[j + 1]:
                    age_group[i] = j
                    assigned = True
                    break
            if not assigned:
                age_group[i] = len(bins) - 2  # Assign to the last bin if age >= last upper bound
        return age_group

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts based on age mixing probabilities.
        
        Args:
            born (ss.uids): UIDs of individuals who are alive and have an age > 0.
            n_contacts (np.ndarray): Number of contacts per individual.
        
        Returns:
            p1 (np.ndarray): Source UIDs for contacts.
            p2 (np.ndarray): Target UIDs for contacts.
        """
        available_uids = born.uids
        num_available = len(available_uids)

        # Generate upper triangle indices for potential contacts
        idx1, idx2 = np.triu_indices(n=num_available, k=1)

        # Calculate edge probabilities based on age mixing
        source_age_groups = self.age_group[available_uids[idx1]]
        target_age_groups = self.age_group[available_uids[idx2]]
        edge_probs = self.age_mix_matrix_probs[source_age_groups, target_age_groups]

        # Generate random numbers and determine if edges exist
        rand_vals = self.sim.rand.rvs(size=len(edge_probs))
        edges_exist = rand_vals <= edge_probs

        # Assign contacts
        p1 = available_uids[idx1[edges_exist]]
        p2 = available_uids[idx2[edges_exist]]

        return p1, p2

    def add_pairs(self):
        """
        Add new pairs to the network based on age mixing patterns.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Number of contacts per individual
        n_contacts = self.contact_rate_num_by_ag_gr[self.age_group[born.uids]]

        # Generate contacts
        p1, p2 = self.get_contacts(born, n_contacts)

        # Define transmission probabilities and durations
        beta = np.ones_like(p1, dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        # Append new edges to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return len(p1)

    def step(self):
        """Execute a simulation step: end existing pairs, reassign age groups, and add new pairs."""
        self.end_pairs()
        self.assign_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the age mixing density using Kernel Density Estimation (KDE).
        
        Args:
            to_plot (str): Specify 'age' or 'age_group' for plotting purposes.
        
        Returns:
            kde (np.ndarray): Estimated density matrix.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[
                self.sim.people.age.min():self.sim.people.age.max():100j,
                self.sim.people.age.min():self.sim.people.age.max():100j
            ]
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
        Plot the age-group by age-group density matrix.
        
        Args:
            to_plot (str): Specify 'age' or 'age_group' for plotting purposes.
        
        Returns:
            fig (plt.Figure): The generated plot figure.
        """
        kde = self.estimate_age_mixing_density(to_plot=to_plot)
        kde /= self.age_group_size.reshape(-1, 1)  # Normalize by age group size

        fig, ax = plt.subplots(figsize=(12, 10))
        vmin, vmax = 0.0, 0.5

        im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)

        if to_plot in ['age', 'ages']:
            ax.scatter(self.sim.people.age[self.p1], self.sim.people.age[self.p2],
                       c='dodgerblue', alpha=0.1, s=10)
            ax.set_xlabel('Age of Individual (years)')
            ax.set_ylabel('Age of Contact (years)')
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            age_labels = self.pars.age_mixing['age_group']
            ax.set_xticks(np.arange(self.num_age_groups))
            ax.set_yticks(np.arange(self.num_age_groups))
            ax.set_xticklabels(age_labels, rotation=45)
            ax.set_yticklabels(age_labels[::-1], rotation=45)
            ax.set_xlabel('Destination Age Group')
            ax.set_ylabel('Source Age Group')

        cb = plt.colorbar(im, ax=ax)
        cb.set_label('Contact Density')
        plt.title('Community Network Age Mixing Density (Single Time Step)')
        plt.tight_layout()
        return fig
