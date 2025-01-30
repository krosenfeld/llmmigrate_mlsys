
import numpy as np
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
    and a predefined age-mixing matrix. It ensures that agents are paired according to
    the specified age-mixing probabilities, facilitating realistic simulation of social
    interactions and disease transmission dynamics.

    Args:
        pars (dict or None): Dictionary of parameters to initialize the network.
        key_dict (dict or None): Dictionary specifying the key data for the network.
        **kwargs: Additional keyword arguments passed to the parent class.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)

        # Define default parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration in timesteps; 0 ensures new edges each timestep
        )

        # Update parameters with supplied pars
        self.update_pars(pars, **kwargs)

        # If no age_mixing is supplied, get it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Retrieve contact rates and mixing probabilities
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define network-specific states
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Initialize age group size
        self.age_group_size = None

        return

    def get_contact_rates(self):
        """
        Compute the contact rates and mixing probabilities based on the age-mixing matrix.

        Returns:
            tuple: 
                - contact_rate_num_by_ag_gr (np.ndarray): Number of contacts per age group.
                - age_mix_matrix_probs (np.ndarray): Proportion of contacts between age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day

        # Normalize to get proportions of contacts in each age bin
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Prevent division by zero
        age_mix_matrix_probs = contact_rate_matrix / total_rate[:, np.newaxis]

        # Round the total number of contacts for each age group
        contact_rate_num_by_ag_gr = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)

        return contact_rate_num_by_ag_gr, age_mix_matrix_probs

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
        Post-initialization steps after setting up the simulation.

        Args:
            add_pairs (bool): Whether to add initial pairs to the network.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each agent to an age group based on their age and calculate the size
        of each age group.
        """
        age_bins = np.concatenate([self.pars.age_mixing['age_lb'], [self.pars.age_mixing['age_ub'][-1]]])
        self.age_group.values = tyu.digitize_ages(
            self.sim.people.age.values,
            age_bins
        )

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate the size of each age group as a fraction of the total population
        self.age_group_size = np.bincount(
            self.age_group.values[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts between agents based on age-mixing probabilities.

        Args:
            born (BoolArr): Boolean array indicating alive agents older than 0.
            n_contacts (np.ndarray): Number of contacts per age group.

        Returns:
            tuple of np.ndarray: Arrays of source and target agent UIDs.
        """
        available_uids = born.uids

        # Get all possible upper-triangle indices for pairing
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Retrieve age groups for source and target
        src_age_groups = self.age_group.values[available_uids[idx1]]
        dst_age_groups = self.age_group.values[available_uids[idx2]]

        # Determine probability of forming an edge based on age mixing
        edge_probs = self.age_mix_matrix_probs[src_age_groups, dst_age_groups]

        # Generate random numbers to decide if an edge is formed
        random_vals = self.dist.rng.random(len(edge_probs))
        connected = random_vals <= edge_probs

        # Extract connected pairs
        p1 = available_uids[idx1][connected]
        p2 = available_uids[idx2][connected]
        return p1, p2

    def add_pairs(self):
        """
        Add new pairs to the network based on the contact rates and age-mixing matrix.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Number of contacts per person based on age group
        n_contacts = self.contact_rate_num_by_ag_gr[self.age_group.values[born.uids]]

        # Generate contacts
        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)  # Transmission probability; can be customized

        # Assign durations to each connection
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        # Append the new connections to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return len(p1)

    def update(self):
        """
        Update the network by removing expired pairs and adding new pairs.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the density of age mixing using Kernel Density Estimation (KDE).

        Args:
            to_plot (str or None): Specifies whether to use raw ages or age groups.
                                    Options: 'age', 'ages', 'age_group', 'age_groups', 'age_bins'

        Returns:
            np.ndarray: 2D KDE matrix representing density.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[tyd.min_age:tyd.max_age, tyd.min_age:tyd.max_age]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.age_group.values[self.p1]
            p2a = self.age_group.values[self.p2]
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
            to_plot (str or None): Specifies whether to use raw ages or age groups.
                                    Options: 'age', 'ages', 'age_group', 'age_groups', 'age_bins'

        Returns:
            matplotlib.figure.Figure: The generated plot figure.
        """
        import matplotlib.pyplot as plt

        if to_plot is None:
            to_plot = "age_group"

        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group.values[self.p1]
            p2a = self.age_group.values[self.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot) / self.age_group_size.reshape(-1, 1)

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1,
                    markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            # Plot density
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                          extent=[xmin, xmax, ymin, ymax],
                          vmin=vmin, vmax=vmax)

        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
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
