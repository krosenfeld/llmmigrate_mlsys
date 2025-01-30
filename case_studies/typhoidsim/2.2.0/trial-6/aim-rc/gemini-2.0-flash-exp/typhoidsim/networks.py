```python
import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

# from . import defaults as tyd # Removed relative imports
# from . import ingest as tyi # Removed relative imports
# from . import utils as tyu # Removed relative imports

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.DynamicNetwork):
    """ Create an age-assortative network based on a 2D age-mixing pattern."""
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = self.get_age_mix_distribution(self.pars.location)

        # Get and track some useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        self.define_states(
            ss.FloatArr('age_group', default=0, label='Age group')
        )
        # Store the size of each age group
        self.age_group_size = None

        return

    def get_age_mix_distribution(self, location):
      """
      Get age mixing distribution
      """
      if location == 'Chile':
        # Data for Chile, from Prem et al, 2017
        age_mix = {
          'age_lb': np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]),
          'age_ub': np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 100]),
          'age_group': ['0-4', '5-9', '10-14', '15-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54', '55-59',
                        '60-64', '65-69', '70-74', '75+'],
          'matrix': np.array([
              [9.70, 1.68, 0.49, 0.33, 0.17, 0.11, 0.08, 0.06, 0.04, 0.03, 0.02, 0.01, 0.00, 0.00, 0.00, 0.00],
              [1.68, 7.49, 2.15, 0.89, 0.45, 0.26, 0.16, 0.11, 0.09, 0.07, 0.04, 0.02, 0.01, 0.00, 0.00, 0.00],
              [0.49, 2.15, 6.85, 2.37, 1.08, 0.55, 0.33, 0.20, 0.14, 0.11, 0.07, 0.03, 0.01, 0.01, 0.00, 0.00],
              [0.33, 0.89, 2.37, 6.53, 2.58, 1.28, 0.65, 0.37, 0.23, 0.15, 0.09, 0.05, 0.02, 0.01, 0.00, 0.00],
              [0.17, 0.45, 1.08, 2.58, 5.99, 2.52, 1.34, 0.70, 0.40, 0.23, 0.13, 0.07, 0.03, 0.01, 0.01, 0.00],
              [0.11, 0.26, 0.55, 1.28, 2.52, 5.27, 2.34, 1.27, 0.71, 0.38, 0.21, 0.11, 0.05, 0.02, 0.01, 0.00],
              [0.08, 0.16, 0.33, 0.65, 1.34, 2.34, 4.71, 2.09, 1.23, 0.69, 0.35, 0.17, 0.08, 0.03, 0.01, 0.00],
              [0.06, 0.11, 0.20, 0.37, 0.70, 1.27, 2.09, 4.08, 1.84, 1.06, 0.59, 0.28, 0.12, 0.04, 0.02, 0.01],
              [0.04, 0.09, 0.14, 0.23, 0.40, 0.71, 1.23, 1.84, 3.43, 1.46, 0.88, 0.49, 0.21, 0.07, 0.03, 0.01],
              [0.03, 0.07, 0.11, 0.15, 0.23, 0.38, 0.69, 1.06, 1.46, 2.87, 1.20, 0.67, 0.30, 0.12, 0.05, 0.02],
              [0.02, 0.04, 0.07, 0.09, 0.13, 0.21, 0.35, 0.59, 0.88, 1.20, 2.05, 0.90, 0.47, 0.19, 0.08, 0.03],
              [0.01, 0.02, 0.03, 0.05, 0.07, 0.11, 0.17, 0.28, 0.49, 0.67, 0.90, 1.65, 0.73, 0.31, 0.13, 0.04],
              [0.00, 0.01, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.21, 0.30, 0.47, 0.73, 1.13, 0.48, 0.19, 0.07],
              [0.00, 0.00, 0.01, 0.01, 0.01, 0.02, 0.03, 0.04, 0.07, 0.12, 0.19, 0.31, 0.48, 0.71, 0.30, 0.15],
              [0.00, 0.00, 0.00, 0.00, 0.01, 0.01, 0.01, 0.02, 0.03, 0.05, 0.08, 0.13, 0.19, 0.30, 0.46, 0.25],
              [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.01, 0.02, 0.03, 0.04, 0.07, 0.15, 0.25, 0.28]
          ])
        }
        return age_mix

      else:
        raise ValueError(f"Unknown location {location}")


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

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """ Find the age group each person belongs to, and the size of each group"""
        people = self.sim.people
        ages = people.age[:]
        age_bins = np.concatenate([self.pars.age_mixing['age_lb'],
                                   self.pars.age_mixing['age_ub'][-1:]])
        self.age_group[:] = np.digitize(ages, age_bins) - 1


        born = people.alive & (people.age > 0)

        # Size in fraction of total population size
        self.age_group_size = np.bincount(self.age_group[born.uids].astype(int),
                                          weights=np.ones(len(born.uids))/len(born.uids))
        return

    def get_contacts(self, born, n_contacts):
        """ Generate contacts based on age mixing"""
        available_uids = born.uids

        # Get all possible connections in the networks (upper triangle)
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weight age-group probabilities by the propoportion of each age group in this specific population
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        edge_probs = probs[self.age_group[available_uids[idx1]].astype(int),
                           self.age_group[available_uids[idx2]].astype(int)]
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """ Generate contacts using a specific age mixing pattern """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Convert age into age group
        born_age_group = self.age_group[born.uids].astype(int)

        # Total (integer) number of average contacts **per day** for each available age group
        # TODO: this does not have to be stochastic, could be fixed
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)

        # Get the total number of contacts each person will have in one time step (1 day)
        # TODO: There could be a dispersion parameter, such that each person within one age group
        # could have a slightly different number of contacts
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1),  self.pars.dur)
        self.append(p1=born.uids[p1], p2=born.uids[p2], beta=beta, dur=dur)
        return

    def step(self):
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """Perform a 2d KDE on rither ages or age groups of p1 and p2"""

        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[0:100, 0:100]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.age_group[self.p1]
            p2a = self.age_group[self.p2]
        else:
            raise ValueError(f"Uknown option to_plot={to_plot}")

        ages = np.vstack([X.ravel(), Y.ravel()])
        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde = np.reshape(kernel(ages).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """ Plot the age-group by age-group density matrix """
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
            raise ValueError(f"Uknown option to_plot={to_plot}")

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


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP]: Microstructured connectivity between agents. Households can change in size
    if one of their members die.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        """ Initialize """
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20, # average duration of a household in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')  # Default RNG
        return

    def init_post(self):
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """ Optimized helper function for getting contacts """
        total_number_of_half_edges = np.sum(n_contacts)
        count = 0
        source = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        for i, person_id in enumerate(inds):
            n = n_contacts[i]
            source[count: count + n] = person_id
            count += n
        return source

    def get_contacts(self, inds, n_contacts):
        """
        Efficiently generate contacts

        Note that because of the shuffling operation, each person is assigned 2N contacts
        (i.e. if a person has 5 contacts, they appear 5 times in the 'source' array and 5
        times in the 'target' array). Therefore, the `number_of_contacts` argument to this
        function should be HALF of the total contacts a person is expected to have, if both
        the source and target array outputs are used (e.g. for social contacts)

        adjusted_number_of_contacts = np.round(number_of_contacts / 2).astype(cvd.default_int)

        Whereas for asymmetric contacts (e.g. staff-public interactions) it might not be necessary

        Args:
            inds: List/array of person indices
            number_of_contacts: List/array the same length as `inds` with the number of unidirectional
            contacts to assign to each person. Therefore, a person will have on average TWICE this number
            of random contacts.

        Returns: Two arrays, for source and target
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Reset the RNG manually # TODO, think if there's a better way
        return source, target

    def update(self):
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """ Generate contacts """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(
                born.uids)  # or people.uid?
        else:
            number_of_contacts = np.full(len(people), self.pars.n_contacts)

        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)  # One-way contacts

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur)

        self.append(p1=born.uids[p1], p2=born.uids[p2], beta=beta, dur=dur)
        return

    def make_households(self):
       # we have n_households, n_households by size
       # we know who is a household reference
       # we need to generate_household_head_by_size_distribution() based on current distibution
       # Then for every household size:
       # we have to find size-1 contacts for the household heads
       # make adjustments as needed.
       pass

    def init_location_hh_data(self):
        # Set class attributes to have the corresponding data
        pass

    def get_households(self):
        """
        Given a population of size n_agents, and a household size distribution
        calculate the number of households of each size.

        Returns:
            An array with the count of households of size 's' at .
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = self.get_household_size_distribution(self.pars.location)
            hhs_bins = hhs_dist[:, 0]
            hhs_props = hhs_dist[:, 1] / 100.0

        else:
            # Default household size distribution
            hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

        household_size_dist = ss.choice(p=hhs_props, a=hhs_bins,
                                        name='Household size distribution',
                                        strict=False)

        av_household_size = np.sum(hhs_bins*hhs_props)
        n_households = np.round(requested_n_agents / av_household_size)
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Calculate number of agents we would have based on the household distributions
        resulting_n_agents = np.sum([n_households_by_size[s - 1] * s for s in hhs_bins], dtype=int)

        # Check difference between requested population size and expected based on household data
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_size = self.adjust_households(n_agents_diff,
                                                                    n_households_by_size,
                                                                    new_household_size)

        return n_households_by_size

    def get_household_size_distribution(self, location):
        """
        Get household size distribution
        """
        if location == 'Chile':
            # Data for Chile, from Prem et al, 2017
            hh_dist = np.array([
                 [1, 25.0],
                 [2, 12.5],
                 [3, 12.5],
                 [4, 10.0],
                 [5, 10.0],
                 [6, 6.0],
                 [7, 6.0],
                 [8, 6.0],
                 [9, 6.0],
                 [10, 6.0]
            ])
            return hh_dist
        else:
            raise ValueError(f"Unknown location {location}")

    def select_household_heads(self, nhh_by_hs):
        # TODO: make this a function that returns probabilities, so it can be
        # used by household_head_dist = ss.bernoulli(), to determine whether
        # someone is a household head or not

        if self.pars.location is not None:
            hh_head_age_dist = self.get_household_head_age_distribution(self.pars.location)
        else:
            hh_head_age_dist = np.empty((101,2)) # Default, just to make the code work
            hh_head_age_dist[:, 0] = np.arange(0, 101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        # Assumes we have all ages represented in head_age_probs
        probs = [head_age_probs[age] for age in self.sim.people.age]
        probs /= np.sum(probs)

        # sample from array based on calculated probabilities
        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)

        return head_uids

    def get_household_head_age_distribution(self, location):
      """
      Get household head age distribution
      """
      if location == 'Chile':
        # Data for Chile, from Prem et al, 2017
        hh_head_dist = np.array([
            [0, 0.0000], [1, 0.0000], [2, 0.0000], [3, 0.0000], [4, 0.0000], [5, 0.0000], [6, 0.0000], [7, 0.0000],
            [8, 0.0000], [9, 0.0000], [10, 0.0000], [11, 0.0000], [12, 0.0000], [13, 0.0000], [14, 0.0000], [15, 0.0001],
            [16, 0.0001], [17, 0.0001], [18, 0.0001], [19, 0.0001], [20, 0.0001], [21, 0.0002], [22, 0.0003], [23, 0.0004],
            [24, 0.0005], [25, 0.0006], [26, 0.0008], [27, 0.0010], [28, 0.0012], [29, 0.0015], [30, 0.0018], [31, 0.0021],
            [32, 0.0025], [33, 0.0029], [34, 0.0033], [35, 0.0038], [36, 0.0043], [37, 0.0048], [38, 0.0054], [39, 0.0059],
            [40, 0.0065], [41, 0.0071], [42, 0.0077], [43, 0.0082], [44, 0.0087], [45, 0.0092], [46, 0.0096], [47, 0.0100],
            [48, 0.0103], [49, 0.0106], [50, 0.0108], [51, 0.0109], [52, 0.0110], [53, 0.0110], [54, 0.0109], [55, 0.0107],
            [56, 0.0105], [57, 0.0102], [58, 0.0098], [59, 0.0094], [60, 0.0089], [61, 0.0084], [62, 0.0079], [63, 0.0074],
            [64, 0.0068], [65, 0.0062], [66, 0.0057], [67, 0.0051], [68, 0.0046], [69, 0.0041], [70, 0.0036], [71, 0.0031],
            [72, 0.0027], [73, 0.0023], [74, 0.0019], [75, 0.0016], [76, 0.0013], [77, 0.0011], [78, 0.0009], [79, 0.0007],
            [80, 0.0005], [81, 0.0004], [82, 0.0003], [83, 0.0002], [84, 0.0002], [85, 0.0001], [86, 0.0001], [87, 0.0001],
            [88, 0.0001], [89, 0.0000], [90, 0.0000], [91, 0.0000], [92, 0.0000], [93, 0.0000], [94, 0.0000], [95, 0.0000],
            [96, 0.0000], [97, 0.0000], [98, 0.0000], [99, 0.0000], [100, 0.0000]
        ])
        return hh_head_dist
      else:
          raise ValueError(f"Unknown location {location}")


    def adjust_households(self, delta_agents, nhh_by_hs, delta_hh_size):
        """
        Adjusts the distribution of households sizes (and the total number of
        households as a consequence) based on a specified number of people that need
        to be added or removed.

        Args:
            delta_agents (int): Number of agents to be added or removed. If
            negative, people are added. If is positive, people are removed.
            nhh_by_hs (np.array): number of household of a given size (current distribution/count) .
            delta_hh_size (int): The size of the household to be added or removed.

        Returns:
           delta_agents (int): number of remaining agents to be added or removed
           nhh_by_hs (np.array): adjusted number of household of a given size.
        """
        sign = -np.sign(delta_agents)
        delta_agents = delta_agents + sign*delta_hh_size
        nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
        return delta_agents, nhh_by_hs


    def generate_household_head_by_size_distribution(self, nhh_by_hs, hh_head_age_dist):
        """
        Args:
            nhh_by_hs (np.array): number of household of a given size (current distribution/count) .
            hh_head_age_dist (int): current distribution of household head ages.

        Returns:

        """
        import pandas as pd