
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
    
    This network dynamically forms connections between agents based on their age groups
    and a predefined age-mixing matrix. The mixing pattern can vary by location and 
    supports customization through different age-mixing distributions.
    """
    
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define simulation parameters for the network
        self.define_pars(
            age_mixing=None,      # Age mixing distribution matrix
            location='Chile',    # Location to determine age mixing if not provided
            dur=0                 # Duration of connections (0 means new edges each timestep)
        )
        self.update_pars(pars, **kwargs)

        # If age_mixing is not provided, obtain it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Calculate contact rates based on age mixing
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Add necessary states to the network
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Initialize age group size
        self.age_group_size = None

    def get_contact_rates(self):
        """
        Calculate contact rates based on the age-mixing matrix.
        
        Returns:
            contact_rate_num_by_ag_gr (np.ndarray): Integer number of contacts per age group.
            age_mix_matrix_probs (np.ndarray): Proportion of contacts between age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day per age group
        # Avoid division by zero
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  
        # Calculate proportion of contacts between age groups
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Round the total number of contacts per age group to integers
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_post(self):
        """ Initialize the network after all modules are set up """
        self.get_age_groups()
        super().init_post()
        return

    def get_age_groups(self):
        """
        Assign each agent to an age group and calculate the size of each group.
        """
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]])
        )
        
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate the fraction size of each age group
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    @staticmethod
    @nb.njit(fastmath=True, parallel=False, cache=True)
    def get_source(available_uids, n_contacts):
        """
        Optimized helper function to generate source indices for contacts.
        
        Args:
            available_uids (np.ndarray): Array of available agent UIDs.
            n_contacts (np.ndarray): Number of contacts per agent.
        
        Returns:
            source (np.ndarray): Array of source agent UIDs for each contact.
        """
        total_number_of_half_edges = np.sum(n_contacts)
        count = 0
        source = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        for i, person_id in enumerate(available_uids):
            n = n_contacts[i]
            source[count: count + n] = person_id
            count += n
        return source

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts based on age mixing probabilities.
        
        Args:
            born (ss.BoolArr): Boolean array indicating alive agents.
            n_contacts (np.ndarray): Number of contacts per agent.
        
        Returns:
            p1 (np.ndarray): Array of source agent UIDs.
            p2 (np.ndarray): Array of target agent UIDs.
        """
        available_uids = born.uids

        # Get all possible connections in the networks (upper triangle to avoid duplicates)
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Generate source agents based on the number of contacts
        source = self.get_source(available_uids[idx1], n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Reset the RNG manually
        
        # Determine which connections are formed based on age mixing probabilities
        p_contacts = self.age_mix_matrix_probs[self.age_group[source], self.age_group[target]]
        edge = np.random.rand(len(p_contacts)) <= p_contacts

        p1 = source[edge]
        p2 = target[edge]
        return p1, p2

    def add_pairs(self):
        """
        Generate and append new contact pairs to the network based on age mixing.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Convert age into age group
        born_age_group = self.age_group[born.uids]

        # Total (integer) number of average contacts **per day** for each available age group
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)

        # Get the total number of contacts each person will have in one time step (1 day)
        # TODO: Introduce dispersion for more realistic contact variability
        n_contacts = n_contacts_by_age_grp[born_age_group]

        # Generate contacts
        p1, p2 = self.get_contacts(born, n_contacts)

        # Define connection properties
        beta = np.ones_like(p1, dtype=ss_float_)  # Equal transmissibility; modify as needed
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)  # Connection duration

        # Append to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def update(self):
        """
        Update the network each timestep by ending old connections and adding new ones.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the age-mixing density using a 2D Kernel Density Estimate (KDE).
        
        Args:
            to_plot (str): If 'age', use actual ages; if 'age_group', use age groups.
        
        Returns:
            kde (np.ndarray): 2D array representing the density.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[tyd.min_age : tyd.max_age, tyd.min_age : tyd.max_age]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0 : self.num_age_groups, 0 : self.num_age_groups]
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
            to_plot (str): If 'age', plot actual ages; if 'age_group', plot age groups.
        
        Returns:
            fig (matplotlib.figure.Figure): The generated plot figure.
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

        # Estimate density and normalize by age group size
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
                       self.pars.age_mixing['age_group'],
                       rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1],
                       rotation=30)
        cb = plt.colorbar(im)
        plt.suptitle('Community Network Age Mixing Density (Single Time Step)')
        ax.set_xlabel('Age of Individual (Years)')
        ax.set_ylabel('Age of Contact (Years)')
        return fig
