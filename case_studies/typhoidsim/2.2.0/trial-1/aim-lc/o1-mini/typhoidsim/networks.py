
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
    
    This network organizes agents into age groups and forms connections based 
    on a predefined age-mixing matrix. Connections are updated dynamically 
    each timestep based on the mixing probabilities.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        
        # Define default parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        # If age mixing data is not provided, load it based on location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Get and track some useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define states using the new array-handling classes
        self.define_states(
            ss.IndexArr('age_group', default=0, label='Age group')
        )
        # Initialize the size of each age group
        self.age_group_size = None

        return

    def get_contact_rates(self):
        """
        Get the average number of total contacts per day for each age group
        and the corresponding age-mixing probability matrix.
        
        Returns:
            contact_rate_num_by_ag_gr (np.ndarray): Array of integer contact numbers per age group.
            age_mix_matrix_probs (np.ndarray): Matrix of contact proportions between age groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # Average contacts per day
        # Transform number of daily contacts into proportion of contacts in each age bin
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        age_mix_matrix_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Get integer number of contacts per age group
        contact_rate_num_by_ag_gr = sc.randround(contact_rate_matrix.sum(axis=1)).astype(ss_int_)
        return contact_rate_num_by_ag_gr, age_mix_matrix_probs

    def init_pre(self, sim):
        """ Pre-initialization hook to link the network with the simulation. """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """ Post-initialization to assign age groups and establish initial connections. """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """ 
        Assign each agent to an age group and calculate the size of each group.
        
        The age groups are determined based on the age_mixing parameters.
        """
        # Digitize ages into age groups
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]])
        )

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate the size of each age group as a fraction of the total population
        self.age_group_size = np.bincount(
            self.age_group.uids,
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts between agents based on age mixing probabilities.
        
        Args:
            born (ss.uids): UIDs of agents who are alive and born.
            n_contacts (np.ndarray): Number of contacts per age group.
        
        Returns:
            tuple: Two ss.uids arrays representing source and target agents.
        """
        available_uids = born.uids

        # Get all possible upper-triangle connections
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Calculate edge probabilities based on age mixing
        edge_probs = self.age_mix_matrix_probs[
            self.age_group.uids[available_uids[idx1]],
            self.age_group.uids[available_uids[idx2]]
        ]
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        # Assign sources and targets
        source = ss.uids(available_uids[idx1][connected])
        target = ss.uids(available_uids[idx2][connected])
        return source, target

    def add_pairs(self):
        """
        Generate and add new contact pairs to the network based on age mixing.
        
        This method determines the number of contacts each agent should have
        and establishes connections accordingly.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        
        # Determine number of contacts per person
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = self.pars.n_contacts * np.ones(len(people), dtype=ss_int_)
    
        # Convert to one-way contacts
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)  
    
        # Generate contacts based on age mixing
        p1, p2 = self.get_contacts(born, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur)
        
        # Append new connections to the network
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def update(self):
        """
        Update the network by ending old connections and forming new ones.
        This method is called each simulation timestep.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Estimate the age mixing density using Kernel Density Estimation (KDE).
        
        Args:
            to_plot (str, optional): Specifies whether to use 'age', 'ages', 
                                      'age_group', 'age_groups', or 'age_bins'.
        
        Returns:
            np.ndarray: The KDE matrix representing age mixing density.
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
        Plot the age-group by age-group density matrix.
        
        Args:
            to_plot (str, optional): Specifies whether to use 'age', 'ages', 
                                      'age_group', 'age_groups', or 'age_bins'.
        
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
