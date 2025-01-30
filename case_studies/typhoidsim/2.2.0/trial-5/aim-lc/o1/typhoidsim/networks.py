import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

from . import defaults as tyd
from . import ingest as tyi
from . import utils as tyu

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        # Define and update parameters
        self.define_pars(
            age_mixing = None,
            location   = 'Chile',
            dur        = 0,  # Duration of zero ensures that new edges form on each time step
        )
        self.update_pars(pars, **kwargs)

        # If no age mixing matrix was supplied, fetch defaults for the location
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # From that matrix, compute contact rates and mixing probabilities
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define the states used by this network
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Will store aggregated fraction of population in each age group
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Get average total number of contacts per day, per age group (num_age_groups x 1),
        plus a matrix with each row i giving the proportion of group i's contacts that
        fall into the other groups (num_age_groups x num_age_groups).
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # average contacts per day
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        After the sim and People are ready, compute each person's age group,
        then optionally add pairs.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Determine the age group for each active (alive) agent, and compute the
        fraction of the population in each group. Store these in self.age_group
        and self.age_group_size, respectively.
        """
        # Assign each person to an age bin
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'],
                            self.pars.age_mixing['age_ub'][-1:]])
        )

        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Calculate fraction of people in each group
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights = np.ones(len(born.uids))/len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate network edges for people in the array "born" using
        an age-based mixing matrix.
        """
        available_uids = born.uids

        # Build all possible links among those alive, returning upper triangle
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Combine population-specific distribution with the matrix-based probabilities
        # so that small or missing age groups don't distort the approach.
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        age1 = self.age_group[available_uids[idx1]]
        age2 = self.age_group[available_uids[idx2]]
        edge_probs = probs[age1, age2]

        # Random draw for each possible edge
        connected = np.random.rand(len(edge_probs)) <= edge_probs
        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Generate contacts for every alive adult in the sim, based on the
        age-group mixing pattern and contact rates.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # The total (integer) average number of daily contacts for each age group
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)

        # Assign each person their own daily contact count (within their age group)
        born_age_group = self.age_group[born.uids]
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Called each timestep to remove old edge relationships and form new ones.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE on either the raw ages or the age groups of p1 and p2.
        Used for diagnostic or debugging plots.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[tyd.min_age:tyd.max_age, tyd.min_age:tyd.max_age]
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        values = np.vstack([p1a, p2a])
        coords = np.vstack([X.ravel(), Y.ravel()])
        kernel = spst.gaussian_kde(values)
        kde = kernel(coords).reshape(X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the age-group-by-age-group (or raw-age) density matrix, for an
        optional debugging or demonstration of how the network was formed.
        """
        import matplotlib.pyplot as plt

        if to_plot is None:
            to_plot = "age_group"

        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot)
        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.',
                    markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(np.rot90(kde),
                           cmap=plt.cm.Blues,
                           extent=[xmin, xmax, ymin, ymax],
                           vmin=vmin, vmax=vmax)
        else:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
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
    [WIP] A microstructured connectivity between agents. Households can
    change size if a household member dies.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts = ss.constant(10),
            location   = None,
            dur        = 20,  # average duration (in years) of a household
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')  # Default RNG
        return

    def init_post(self):
        """
        Once everything is initialized, form initial pairs (households).
        """
        super().init_post()
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        Optimized helper function for generating contacts. Each person in 'inds'
        is assigned n_contacts[i] half-edges; the total is concatenated for everyone.
        """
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
        Efficiently create random contacts by pairing up the half-edges in
        random permutations.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # reset RNG states
        return source, target

    def step(self):
        """
        Update each timestep: end any outdated edges, then form new ones.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        Create new household contacts for all living, adult individuals.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # If user-supplied distribution applies, sample for each living agent
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(born.uids), self.pars.n_contacts)

        # Use half the number of edges to avoid double counting
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        # Duration can be fixed or drawn from a Dist
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self):
        """
        Stub for partially completed logic around forming households of different sizes.

        - We have n_households, each with a known size
        - We find all household heads
        - We add the other members to each household
        - Possibly re-check for mismatch if population requirements differ
        """
        pass

    def init_location_hh_data(self):
        """
        Stub for location-based household data. E.g., for a given region, load up
        the distribution of household sizes, etc.
        """
        pass

    def get_households(self):
        """
        Given a total population size, sample a set of household sizes that sum
        up to ~ the population size. Return an array with a count of households
        in each size bin.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = tyi.get_household_size_distribution(self.pars.location)
            hhs_bins = hhs_dist[:, 0]
            hhs_props = hhs_dist[:, 1] / 100.0
        else:
            hhs_bins = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            hhs_props = np.array([0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06])

        household_size_dist = ss.choice(
            p  = hhs_props,
            a  = hhs_bins,
            name='Household size distribution',
            strict=False
        )

        # Rough average size
        av_household_size = np.sum(hhs_bins * hhs_bins)
        n_households = np.round(requested_n_agents / av_household_size)

        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)
        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Count how many agents we have based on that distribution
        resulting_n_agents = int(np.sum([
            n_households_by_size[s - 1] * s for s in hhs_bins
        ]))

        # Adjust in case we are over or under the requested population
        n_agents_diff = resulting_n_agents - requested_n_agents
        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff, n_households_by_size, new_household_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Stub for picking "household heads" from a location-based distribution
        of possible head ages, and matching them to the number of households
        needed for each size class.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
        else:
            # Fallback: uniform distribution for 101 possible ages
            hh_head_age_dist = np.empty((101, 2))
            hh_head_age_dist[:, 0] = np.arange(101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        # Probability is allocated among living agents
        probs = [head_age_probs[int(age)] for age in self.sim.people.age]
        probs = np.array(probs, dtype=float)
        probs /= np.sum(probs)

        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjusts distribution of household sizes to align with the updated population.

    Args:
        delta_agents (int): how many agents remain to be added or removed
            (negative => add, positive => remove)
        nhh_by_hs (array): number of households in each size bin
        delta_hh_size (int): size class to add or remove

    Returns:
        (delta_agents, nhh_by_hs): the updated difference in agents and updated array
                                   of household sizes
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example of generating a table with the count frequencies for each combination
    of household size and head-of-household age.

    Args:
        nhh_by_hs (array): one entry per size s, with the number of households
                           that size
        hh_head_age_dist (array): distribution over ages for household heads

    Returns:
        A table (DataFrame) with the approximate count for each (size, age).
    """
    import pandas as pd

    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households

    # Outer product with age distribution
    df = pd.DataFrame(
        np.outer(hh_size_dist, hh_head_age_dist[:, 1]) * n_households,
        columns = hh_head_age_dist[:, 0],
        index   = np.array(range(1, len(hh_size_dist) + 1))
    )
    return df