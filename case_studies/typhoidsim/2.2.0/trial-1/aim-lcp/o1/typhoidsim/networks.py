import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

# Local imports, if needed (left as-is to maintain structure)
from . import defaults as tyd
from . import ingest as tyi
from . import utils as tyu

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.

    This class demonstrates how to create a dynamic network whose edges are
    re-generated each timestep based on an age mixing matrix.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        # Initialize
        super().__init__(key_dict=key_dict, **kwargs)

        # Define and update parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures random edges formed each step
        )
        self.update_pars(pars, **kwargs)

        # If age_mixing isn't provided, fetch it
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Prepare contact rates
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define an integer state for each agent's age group
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Store fraction of each age group in the population
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Obtain average number of total daily contacts per age group, plus an age-mixing matrix
        giving the fraction of within/between-group contacts.
        """
        # This matrix is in average contacts per day
        contact_rate_matrix = self.pars.age_mixing['matrix']
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # Avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)

        # Now, get integer approximate for how many daily contacts each age group has
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """ Called before population is initialized; link the sim """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        Called after population is created (and is typically used to generate edges).
        """
        # Classify each agent into an age group
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Digitize each person into an age group based on the age bins provided.
        Also records how large each age group is (float fraction of the population).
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
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Based on the age-group mixing matrix, generate the edges for the step.
        """
        available_uids = born.uids

        # Indices for all possible upper-triangle pairings
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted by the local fraction of each age group in the sim
        # plus the user-specified age-mixing matrix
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
        """ Create edges for this timestep. """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        born_age_group = self.age_group[born.uids]
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Step the network: end old edges, then re-classify age groups and add new edges.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE on either precise ages or integer age groups of p1 and p2.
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

        coords = np.vstack([X.ravel(), Y.ravel()])
        data = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(data)
        kdevals = np.reshape(kernel(coords).T, X.shape)
        return kdevals

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the age-group by age-group (or precise ages) density matrix for the
        edges in the current step.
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
        if to_plot in ['age_group', 'age_groups', 'age_bins'] and self.age_group_size is not None:
            # Adjust by fraction of population in each group to rescale
            # (this step is optional depending on interpretation)
            kde = kde / self.age_group_size.reshape(-1, 1)

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                           extent=[xmin, xmax, ymin, ymax],
                           vmin=vmin, vmax=vmax)

        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'], rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1], rotation=30)

        cb = plt.colorbar(im)
        plt.suptitle('Community Network age mixing density (single time step)')
        ax.set_xlabel('Age of individual (years)')
        ax.set_ylabel('Age of contact (years)')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP] Example of microstructured connectivity, e.g. households.

    For demonstration: each agent forms random "household" ties with a certain
    distribution of household sizes. Then each step, old edges are ended and new
    ties formed.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        """
        Initialize the household network. Demonstrates how a dynamic
        network might manage repeated link changes, e.g. from births or deaths.
        """
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20  # average duration in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')
        return

    def init_post(self):
        """ Called after people are created. """
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        Helper function for quickly generating half-edges for random pairing.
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
        Efficiently generate random pairings from half-edges. By default,
        use this to produce households for the "born" population.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()
        return source, target

    def step(self):
        """
        On each step, remove old edges and form new ones, representing
        reformation of households or internal household changes.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        Create edges for the living, "born" population. Each agent gets roughly
        n_contacts half-edges (split for one- vs two-direction).
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(born.uids), self.pars.n_contacts)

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
        Placeholder for logic to explicitly create discrete households, e.g.
        grouping agents to form complete subgraphs. Not implemented.
        """
        pass

    def init_location_hh_data(self):
        """
        Placeholder for logic to fetch location-based data for household size.
        """
        pass

    def get_households(self):
        """
        Example placeholder for generating a set of integer household sizes.

        If a location is specified, fetch the real distribution, else use a
        default. Reconcile total agent counts with the sum of household sizes.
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
            p=hhs_props,
            a=hhs_bins,
            name='Household size distribution',
            strict=False
        )

        av_household_size = np.sum(hhs_bins * hhs_bins)  # placeholder
        n_households = np.round(requested_n_agents / av_household_size)
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        resulting_n_agents = np.sum([
            n_households_by_size[s - 1] * s for s in hhs_bins
        ], dtype=int)

        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff, n_households_by_size, new_household_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Simple example: choose household heads by sampling from an age distribution.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
        else:
            hh_head_age_dist = np.zeros((101, 2))
            hh_head_age_dist[:, 0] = np.arange(0, 101)
            # For demonstration, random distribution over ages
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]
        n_households = np.sum(nhh_by_hs)
        # Weighted by each agent's age
        probs = [head_age_probs[int(age)] for age in self.sim.people.age]
        probs = np.array(probs, dtype=ss_float_)
        probs /= probs.sum()

        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Utility for adjusting the household distribution to reconcile
    the difference between the requested population size and
    the sum of the household sizes.
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Another placeholder for advanced logic to combine household sizes
    with an age distribution for household heads.
    """
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households  # fraction by household size

    # Example of combining them into a grid
    df = pd.DataFrame(
        np.outer(hh_size_dist[:, 1], hh_head_age_dist[:, 1]) * n_households,
        columns=hh_head_age_dist[:, 0],
        index=hh_size_dist[:, 0]
    )
    return df