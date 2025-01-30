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

__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.

    This network uses a location-specific age-mixing matrix to form edges
    that vary by the age of the two contacting agents.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        # Initialize the DynamicNetwork
        super().__init__(key_dict=key_dict)
        # Define and update parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0,  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        # If no age mixing is provided, pull from local data
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Pre-calculate some useful quantities
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define states, e.g. which age group each person is in
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # This will store the fraction of the population in each age group
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Get the average number of contacts per day for each age group
        (returning an array of shape (n_groups,)) and a matrix of
        probabilities for an agent from one age group to contact someone
        in another (shape (n_groups, n_groups)).
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # average contacts per day
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Round to integers for the number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        Once the simulation has been linked and People are created,
        assign everyone to age groups and optionally create the contacts.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Find the age group each person belongs to, and compute the fraction
        of the population in each age group (used for weighting).
        """
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([
                self.pars.age_mixing['age_lb'],
                self.pars.age_mixing['age_ub'][-1:]
            ])
        )
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Weighted by the subset that's alive
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate who-contacts-whom based on a matrix of age-group probabilities
        combined with the fraction of the population in each age group.

        Returns arrays "source" and "target" of indices to connect.
        """
        available_uids = born.uids
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weight the age-group probabilities by the fraction of this population in each group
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
        """
        Generate contacts using the age-mixing pattern and assign them as edges.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        born_age_group = self.age_group[born.uids]

        # For each age group, how many contacts per day do we have
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Update the network each timestep: end existing pairs and create new ones.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D Gaussian KDE of either raw ages or age groups
        between p1 and p2 in this network, returning a 2D array.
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
        Plot the age-group by age-group density matrix for a single timestep,
        optionally for raw ages or for discrete age groups.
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

        kde = self.estimate_age_mixing_density(to_plot=to_plot)
        # If using discrete age groups, weighting by group sizes can be done,
        # but here we demonstrate a direct usage.

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.',
                    markerfacecolor='dodgerblue', alpha=0.1,
                    markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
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
        plt.suptitle('Community Network age mixing density (single time step)')
        ax.set_xlabel('Age of individual (years)')
        ax.set_ylabel('Age of contact (years)')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP] Microstructured connectivity between agents. Households are created
    based on a distribution, and connections within them can persist with
    a specified average duration.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20,  # average duration in years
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
        """Optimized helper function for getting contacts."""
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
        Generate contacts in a manner similar to a random pairing,
        but conceptually adapted for a household context.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # manually jump the RNG
        return source, target

    def step(self):
        """
        Update the network each timestep: end existing pairs and create new ones.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        Generate and append household (or microcommunity) edges.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(born), self.pars.n_contacts)

        # Each contact is counted once for source and once for target
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self):
        """
        For more detailed household modeling, form or adjust existing
        households. Not yet implemented.
        """
        pass

    def init_location_hh_data(self):
        """
        If location-based data are being used, initialize them here.
        Not yet implemented.
        """
        pass

    def get_households(self):
        """
        Partition the population into households of varying sizes.
        Not yet fully implemented.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = tyi.get_household_size_distribution(self.pars.location)
            hhs_bins = hhs_dist[:, 0]
            hhs_props = hhs_dist[:, 1] / 100.0
        else:
            hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

        household_size_dist = ss.choice(
            p=hhs_props, a=hhs_bins,
            name='Household size distribution',
            strict=False
        )
        av_household_size = np.sum(hhs_bins * hhs_bins)
        n_households = np.round(requested_n_agents / av_household_size)
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)
        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Calculate number of agents we would get with the current distribution
        resulting_n_agents = np.sum([
            n_households_by_size[s - 1] * s for s in hhs_bins
        ], dtype=int)

        # Adjust
        n_agents_diff = resulting_n_agents - requested_n_agents
        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff,
                n_households_by_size,
                new_household_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Choose household heads from the population based on location
        data, if available. Each agent has a probability of being a
        household head depending on their age distribution.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
        else:
            # Default
            hh_head_age_dist = np.empty((101, 2))
            hh_head_age_dist[:, 0] = np.arange(101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)

        # Probability by age
        probs = [head_age_probs[int(age)] for age in self.sim.people.age]
        probs = np.array(probs) / np.sum(probs)

        head_uids = np.random.choice(
            self.sim.people.uids,
            size=n_households,
            p=probs
        )
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust the distribution of household sizes (and thus total households)
    based on a specified number of people to add (negative) or remove (positive).

    Args:
        delta_agents (int): >0 means too many people, so remove them;
                            <0 means not enough people, so add them
        nhh_by_hs (np.array): Current number of households per size
        delta_hh_size (int): The size of household to be removed or added

    Returns:
        tuple: (delta_agents, nhh_by_hs) updated after the adjustment
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Combine the number of households by size and a distribution of head ages
    to create a table of how many heads of each age exist for each household size.

    Args:
        nhh_by_hs (np.array): number of households for each size
        hh_head_age_dist (np.array): distribution of household head ages

    Returns:
        A DataFrame with the (household_size, head_age) distribution
    """
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households

    df = pd.DataFrame(
        np.outer(hh_size_dist, hh_head_age_dist[:, 1]) * n_households,
        columns=hh_head_age_dist[:, 0],
        index=np.arange(1, len(hh_size_dist) + 1)
    )
    return df