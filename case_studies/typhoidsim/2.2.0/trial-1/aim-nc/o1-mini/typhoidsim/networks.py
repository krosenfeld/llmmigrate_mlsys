
import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

from . import defaults as tyd
from . import ingest as tyi
from . import utils as tyu

# Update data type references if there have been changes in starsim v2.2.0
ss_float_ = ss.dtypes.Float
ss_int_ = ss.dtypes.Int

__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.networks.DynamicNetwork):
    """Create an age-assortative network based on a 2D age-mixing pattern."""

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.default_pars(
            age_mixing=None,
            location='Chile',
            duration=0  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Get and track some useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        self.add_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # Store the size of each age group
        self.age_group_size = None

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

    def init_post(self, add_pairs=True):
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()

    def get_age_groups(self):
        """Find the age group each person belongs to, and the size of each group"""
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]])
        )

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Size in fraction of total population size
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
    
    def get_contacts(self, born, n_contacts):
        """Generate contacts based on age mixing"""
        available_uids = born.uids

        # Get all possible connections in the networks (upper triangle)
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weight age-group probabilities by the proportion of each age group in this specific population
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        edge_probs = probs[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]]
        ]
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target
    
    def add_pairs(self):
        """Generate contacts using a specific age mixing pattern"""
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Convert age into age group
        born_age_group = self.age_group[born.uids]

        # Total (integer) number of average contacts **per day** for each available age group
        # TODO: this does not have to be stochastic, could be fixed
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)

        # Get the total number of contacts each person will have in one time step (1 day)
        # TODO: There could be a dispersion parameter, such that each person within one age group
        # could have a slightly different number of contacts
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        duration = np.full(len(p1), self.pars.duration)
        self.append(p1=p1, p2=p2, beta=beta, duration=duration)
    
    def update(self):
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()

    def estimate_age_mixing_density(self, to_plot=None):
        """Perform a 2D KDE on either ages or age groups of p1 and p2"""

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

        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde = np.reshape(kernel(np.vstack([X.ravel(), Y.ravel()])).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """Plot the age-group by age-group density matrix"""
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
            ax.scatter(p1a, p2a, c='dodgerblue', alpha=0.1, s=1, label='Contacts')
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            # Plot density
            im = ax.imshow(
                np.rot90(kde),
                cmap=plt.cm.Blues,
                extent=[xmin, xmax, ymin, ymax],
                vmin=vmin,
                vmax=vmax,
                alpha=0.6
            )
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

        if to_plot in ['age_group', 'age_groups', 'age_bins']:
            im = ax.imshow(
                np.rot90(kde),
                cmap=plt.cm.Blues,
                vmin=vmin,
                vmax=vmax
            )
            ax.set_xticks(np.arange(self.num_age_groups))
            ax.set_xticklabels(self.pars.age_mixing['age_group'], rotation=30)
            ax.set_yticks(np.arange(self.num_age_groups))
            ax.set_yticklabels(self.pars.age_mixing['age_group'][::-1], rotation=30)

        cb = plt.colorbar(im, ax=ax)
        cb.set_label('Density')
        plt.suptitle('Community Network Age Mixing Density (Single Time Step)')
        ax.set_xlabel('Age of Individual (Years)')
        ax.set_ylabel('Age of Contact (Years)')
        plt.legend()
        plt.tight_layout()
        return fig


class HouseholdNet(ss.networks.DynamicNetwork):
    """
    [WIP]: Microstructured connectivity between agents. Households can change in size
    if one of their members die.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        """Initialize"""
        super().__init__(key_dict=key_dict, **kwargs)
        self.default_pars(
            n_contacts=ss.distributions.Constant(mean=10),
            location=None,
            duration=20,  # Average duration of a household in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Distribution(distname='HouseholdNet')  # Updated RNG handling
        # Initialize additional states if necessary
        self.household_head = ss.Arr('household_head', default=-1, dtype=ss_int_, label='Household Head UID')

    def init_post(self):
        self.add_pairs()

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """Optimized helper function for getting contacts"""
        total_number_of_half_edges = np.sum(n_contacts)
        count = 0
        source = np.zeros((total_number_of_half_edges,), dtype=np.int64)
        for i in range(len(inds)):
            n = n_contacts[i]
            source[count: count + n] = inds[i]
            count += n
        return source

    def get_contacts(self, inds, n_contacts):
        """
        Efficiently generate contacts

        Note that because of the shuffling operation, each person is assigned 2N contacts
        (i.e., if a person has 5 contacts, they appear 5 times in the 'source' array and 5
        times in the 'target' array). Therefore, the `number_of_contacts` argument to this
        function should be HALF of the total contacts a person is expected to have, if both
        the source and target array outputs are used (e.g., for social contacts)

        Args:
            inds: List/array of person indices
            number_of_contacts: List/array the same length as `inds` with the number of unidirectional
            contacts to assign to each person. Therefore, a person will have on average TWICE this number
            of random contacts.

        Returns: Two arrays, for source and target
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.rng.jump()  # Reset the RNG manually
        return source, target

    def update(self):
        self.end_pairs()
        self.add_pairs()

    def add_pairs(self):
        """Generate contacts"""
        people = self.sim.people
        born = people.alive & (people.age > 0)
        if isinstance(self.pars.n_contacts, ss.distributions.Distribution):
            number_of_contacts = self.pars.n_contacts.rvs(len(people.uids))  # Sampling number of contacts
        else:
            number_of_contacts = np.full(len(people.uids), self.pars.n_contacts)

        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)  # One-way contacts

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.duration, ss.distributions.Distribution):
            duration = self.pars.duration.rvs(len(p1))
        else:
            duration = np.full(len(p1), self.pars.duration)

        self.append(p1=p1, p2=p2, beta=beta, duration=duration)

    def make_households(self):
        """
        Create households based on the current population and household size distribution.
        """
        nhh_by_hs = self.get_households()
        head_uids = self.select_household_heads(nhh_by_hs)
        # Assign household heads and create household pairs
        for hh_size, count in enumerate(nhh_by_hs, start=1):
            for _ in range(count):
                head_uid = head_uids.pop()
                members = self.sim.random.sample(self.sim.people.uids, hh_size - 1)
                # Create edges between head and members
                for member in members:
                    self.append(p1=head_uid, p2=member, beta=1.0, duration=self.pars.duration)

    def init_location_hh_data(self):
        """Set class attributes to have the corresponding data"""
        # Implementation depends on specific location data structure
        pass

    def get_households(self):
        """
        Given a population of size n_agents, and a household size distribution
        calculate the number of households of each size.

        Returns:
            An array with the count of households of size 's'.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = tyi.get_household_size_distribution(self.pars.location)
            hhs_bins = hhs_dist[:, 0].astype(int)
            hhs_props = hhs_dist[:, 1] / 100.0
        else:
            # Default household size distribution
            hhs_bins = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            hhs_props = np.array([0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06])

        household_size_dist = ss.distributions.Categorical(p=hhs_props, categories=hhs_bins, name='Household Size Distribution')

        av_household_size = np.sum(hhs_bins * hhs_props)
        n_households = int(np.round(requested_n_agents / av_household_size))
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Calculate number of agents we would have based on the household distributions
        resulting_n_agents = np.sum(n_households_by_size * hhs_bins)

        # Check difference between requested population size and expected based on household data
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)[0]
            n_agents_diff, n_households_by_size = adjust_households(
                delta_agents=n_agents_diff,
                nhh_by_hs=n_households_by_size,
                delta_hh_size=new_household_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Select household heads based on age distribution.

        Args:
            nhh_by_hs (np.array): Number of households by size.

        Returns:
            List of household head UIDs.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
            hh_head_ages = hh_head_age_dist[:, 0].astype(int)
            hh_head_probs = hh_head_age_dist[:, 1] / 100.0
        else:
            hh_head_ages = np.arange(0, 101)
            hh_head_probs = np.random.dirichlet(np.ones(101), size=1)[0]

        # Normalize probabilities
        hh_head_probs /= np.sum(hh_head_probs)

        # Extract ages and compute selection probabilities
        person_ages = self.sim.people.age
        probs = hh_head_probs[person_ages]
        probs /= np.sum(probs)

        n_households = int(np.sum(nhh_by_hs))
        head_uids = np.random.choice(
            self.sim.people.uids,
            size=n_households,
            replace=False,
            p=probs
        ).tolist()

        return head_uids


@nb.njit
def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjusts the distribution of household sizes (and the total number of
    households as a consequence) based on a specified number of people that need
    to be added or removed.

    Args:
        delta_agents (int): Number of agents to be added or removed. If
            negative, people are added. If positive, people are removed.
        nhh_by_hs (np.array): Number of households of a given size (current distribution/count).
        delta_hh_size (int): The size of the household to be added or removed.

    Returns:
        Tuple[int, np.array]: Updated delta_agents and nhh_by_hs.
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Generate a distribution of household heads by household size and age.

    Args:
        nhh_by_hs (np.array): Number of households by size.
        hh_head_age_dist (np.array): Distribution of household head ages.

    Returns:
        pd.DataFrame: Counts of household heads by age and household size.
    """
    import pandas as pd
    # Total number of households
    n_households = np.sum(nhh_by_hs)
    # Transform to probabilities
    hh_size_props = nhh_by_hs / n_households

    # Create a DataFrame with household sizes and head age distributions
    df = pd.DataFrame(
        np.outer(hh_size_props, hh_head_age_dist[:, 1]) * n_households,
        index=hh_size_dist[:, 0].astype(int),
        columns=hh_head_age_dist[:, 0].astype(int)
    )

    return df
