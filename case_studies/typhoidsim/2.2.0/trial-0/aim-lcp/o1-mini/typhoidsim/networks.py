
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
    
    This network connects individuals based on predefined age groups and a mixing matrix, ensuring
    that contacts within the network adhere to the specified age-mixing probabilities.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Get and track useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Initialize age_group_size to store the fraction of each age group
        self.age_group_size = None

    def get_contact_rates(self):
        """
        Calculate the integer number of contacts per age group and the mixing matrix probabilities.

        Returns:
            contact_rate_num (np.ndarray): Integer number of contacts per age group.
            contact_rate_probs (np.ndarray): Proportion of contacts between age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day
        # Normalize to get proportion of contacts per age group
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Get integer number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """ Perform pre-initialization steps. """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """ Perform post-initialization steps, such as assigning age groups and creating initial pairs. """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each individual to an age group based on their age and calculate the size of each age group.

        This assigns the 'age_group' state in the People module and calculates the fraction
        of the population in each age group.
        """
        people = self.sim.people
        if 'age_group' not in people.states:
            # Define the age_group state in People if not already defined
            people.define_states(
                ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
            )
        
        # Assign age groups based on age mixing bins
        age_bins = np.concatenate([self.pars.age_mixing['age_lb'],
                                   self.pars.age_mixing['age_ub'][-1:]])
        people.age_group[:] = tyu.digitize_ages(people.age[:], age_bins)

        # Identify alive individuals who are part of the population
        born = people.alive & (people.age > 0)

        # Calculate the fraction of the population in each age group
        self.age_group_size = np.bincount(
            people.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born):
        """
        Generate contacts based on age mixing probabilities.

        Args:
            born (ss.BoolArr): Boolean array indicating individuals who are alive and above age 0.

        Returns:
            source (np.ndarray): Array of source indices for connections.
            target (np.ndarray): Array of target indices for connections.
        """
        available_uids = born.uids

        # Get all possible upper-triangle connections to avoid duplicates
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Retrieve age groups for source and target
        p1_age_groups = self.sim.people.age_group[available_uids[idx1]]
        p2_age_groups = self.sim.people.age_group[available_uids[idx2]]

        # Calculate edge probabilities based on age mixing matrix
        edge_probs = self.age_mix_matrix_probs[p1_age_groups, p2_age_groups]
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Generate and add new pairs of individuals to the network based on age mixing patterns.

        This method creates connections between individuals by sampling based on the age-mixing matrix.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Get contacts based on current age groups
        p1, p2 = self.get_contacts(born)

        # Define edge attributes
        beta = np.ones(len(p1), dtype=ss_float_)  # Transmission probability (can be customized)
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)  # Duration of contacts

        # Append new edges to the network
        edge_dict = {
            'p1': p1,
            'p2': p2,
            'beta': beta,
            'dur': dur
        }
        self.append(edge_dict)
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the density of age mixing using Kernel Density Estimation (KDE).

        Args:
            to_plot (str): Determines whether to plot based on 'age' or 'age_group'.

        Returns:
            kde (np.ndarray): 2D array representing the density of age mixing.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[tyd.min_age:tyd.max_age, tyd.min_age:tyd.max_age]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.sim.people.age_group[self.p1]
            p2a = self.sim.people.age_group[self.p2]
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
            to_plot (str): Determines whether to plot based on 'age' or 'age_group'.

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
            p1a = self.sim.people.age_group[self.p1]
            p2a = self.sim.people.age_group[self.p2]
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
                       self.pars.age_mixing['age_group'],
                       rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1],
                       rotation=30)
        cb = plt.colorbar(im)
        plt.suptitle('Community Network age mixing density (single time step)')
        ax.set_xlabel('Age of individual (years)')
        ax.set_ylabel('Age of contact (years)')
        return fig
