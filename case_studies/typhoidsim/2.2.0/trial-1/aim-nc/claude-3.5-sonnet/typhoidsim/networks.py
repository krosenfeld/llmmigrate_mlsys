Here's the refactored code updated to work with starsim v2.2.0. The main changes involve updating the class inheritance and method signatures while maintaining the same functionality:

```python
import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

from . import defaults as tyd
from . import ingest as tyi
from . import utils as tyu

__all__ = ["CommunityNet"]


class CommunityNet(ss.networks.Network):
    """ Create an age-assortative network based on a 2D age-mixing pattern."""
    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.default_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Get and track some useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        self.add_vars(
            age_group=dict(default=0, dtype=np.int64)
        )
        # Store the size of each age group
        self.age_group_size = None

        return

    def get_contact_rates(self):
        """
        Get average number of total number of contacts per day, per age group
        (num age groups x 1), and a matrix of the average proportion of
        contacts per day of each age group (num age groups x num age groups).
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # in average contacts per day
        # Transform number of daily contacts into proportion of contacts in each age bin
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Get integer number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def initialize(self, sim):
        super().initialize(sim)
        self.get_age_groups()
        self.add_pairs()
        return

    def get_age_groups(self):
        """ Find the age group each person belongs to, and the size of each group"""
        self.age_group[:] = tyu.digitize_ages(self.sim.people.age,
                                            np.concatenate([self.pars.age_mixing['age_lb'],
                                                          self.pars.age_mixing['age_ub'][-1:]]))

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Size in fraction of total population size
        self.age_group_size = np.bincount(self.age_group[born],
                                        weights=np.ones(len(born))/len(born))
        return

    def get_contacts(self, born, n_contacts):
        """ Generate contacts based on age mixing"""
        available_inds = np.where(born)[0]

        # Get all possible connections in the networks (upper triangle)
        idx1, idx2 = np.triu_indices(n=len(available_inds), k=1)

        # Weight age-group probabilities by the propoportion of each age group in this specific population
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        edge_probs = probs[self.age_group[available_inds[idx1]],
                         self.age_group[available_inds[