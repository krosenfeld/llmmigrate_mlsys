
import numpy as np
import matplotlib.pyplot as plt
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
            age_mixing=None,  # Expected to contain 'matrix', 'age_lb', 'age_ub', 'age_group'
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        # Update parameters with provided pars
        self.update_pars(pars, **kwargs)

        # If age_mixing is not provided, retrieve it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = ss.ingest.get_age_mix_distribution(self.pars.location)

        # Extract contact rates and mixing probabilities
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Add age_group state to the network
        self.add_states(
            ss.Arr('age_group', dtype=ss_int_, default=0, label='Age group')
        )

        # Initialize the size of each age group
        self.age_group_size = None

    def get_contact_rates(self):
        """
        Calculate the number of contacts per age group and the proportion of contacts between age groups.

        Returns:
            tuple: (contact_rate_num_by_ag_gr, age_mix_matrix_probs)
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day between age groups
        # Calculate the proportion of contacts for each age group
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate[:, np.newaxis]
        # Calculate integer number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """Initialize the network before the simulation starts."""
        super().init_pre(sim)

    def init_post(self):
        """Post-initialization steps: assign age groups and add initial pairs."""
        self.get_age_groups()
        self.add_pairs()  # Add initial pairs

    def get_age_groups(self):
        """Assign each agent to an age group and calculate the size of each group."""
        age_lb = self.pars.age_mixing['age_lb']
        age_ub = self.pars.age_mixing['age_ub']

        # Define bin edges, including the last upper bound
        bin_edges = np.concatenate([age_lb, [age_ub[-1]]])

        # Digitize ages; assuming that age_group labels start at 0
        self.age_group[:] = np.digitize(self.sim.people.age[:],
                                       bins=bin_edges,
                                       right=False) - 1

        # Filter for alive and born agents
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate size of each age group as fraction of total born population
        self.age_group_size = np.bincount(self.age_group[born.uids],
                                          weights=np.ones(len(born.uids)) / len(born.uids))
        return

    def get_contacts(self, born, n_contacts):
        """Generate contacts based on age mixing probabilities."""
        available_uids = born.uids

        # Get all possible upper-triangle index pairs to avoid duplicate edges
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Get the age group for each person
        age_groups = self.age_group[available_uids]

        # Get the probability of contact for each pair based on age mixing
        p_contacts = self.age_mix_matrix_probs[age_groups[idx1], age_groups[idx2]]

        # Generate random numbers to determine if contacts are formed
        r = self.dist.rng.random(len(p_contacts))
        edge = r <= p_contacts

        # Extract the indices of those who form contacts
        p1 = idx1[edge]
        p2 = idx2[edge]
        return p1, p2

    def add_pairs(self):
        """Generate new contacts based on the current age mixing pattern."""
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Determine number of contacts based on parameter
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.ones(len(people)) * self.pars.n_contacts

        # Adjust number_of_contacts for one-way contacts
        number_of_contacts_adjusted = sc.randround(number_of_contacts / 2).astype(ss_int_)

        # Generate contacts based on age mixing
        p1, p2 = self.get_contacts(born.uids, number_of_contacts_adjusted)
        beta = np.ones_like(p1, dtype=ss_float_)

        # Determine durations
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        # Append new edges to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)

    def update(self):
        """Update the network by ending old pairs, reassigning age groups, and adding new pairs."""
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()

    def estimate_age_mixing_density(self, to_plot=None):
        """Perform a 2D KDE on ages or age groups of p1 and p2."""
        if to_plot in ['age', 'ages']:
            # Continuous age mixing
            X, Y = np.mgrid[ss.defaults.min_age:ss.defaults.max_age,
                            ss.defaults.min_age:ss.defaults.max_age]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            # Discrete age group mixing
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
        """Plot the age-group by age-group density matrix."""
        if to_plot is None:
            to_plot = "age_group"

        if to_plot in ['age', 'ages']:
            # Continuous age mixing
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            # Discrete age group mixing
            p1a = self.age_group[self.p1]
            p2a = self.age_group[self.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        # Estimate KDE
        kde = self.estimate_age_mixing_density(to_plot=to_plot)

        # Normalize KDE by age_group_size
        kde_normalized = kde / self.age_group_size.reshape(-1, 1)

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            # Plot scatter of ages
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            # Plot density heatmap
            im = ax.imshow(np.rot90(kde_normalized), cmap=plt.cm.Blues,
                          extent=[xmin, xmax, ymin, ymax],
                          vmin=vmin, vmax=vmax)
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            # Plot heatmap of age group mixing
            im = ax.imshow(np.rot90(kde_normalized), cmap=plt.cm.Blues,
                          vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'],
                       rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1],
                       rotation=30)

        # Add colorbar
        cb = plt.colorbar(im)
        plt.suptitle('Community Network age mixing density (single time step)')
        ax.set_xlabel('Age of individual (years)')
        ax.set_ylabel('Age of contact (years)')
        return fig
