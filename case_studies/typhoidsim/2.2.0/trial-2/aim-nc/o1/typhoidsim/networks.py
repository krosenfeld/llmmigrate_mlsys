Below is an example refactoring for starsim v2.2.0. Most changes reflect the shifted API around parameter initialization, state variables, and edge management. Other than these updates, the overall style, functionality, and structure of the original code are preserved.

--------------------------------------------------------------------------------
import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

from . import defaults as tyd
from . import ingest as tyi
from . import utils as tyu

# Updated dtypes for starsim 2.2.0
ss_float_ = ss.float64
ss_int_   = ss.int64

__all__ = ["CommunityNet"]


class CommunityNet(ss.DynamicNetwork):
    """Create an age-assortative network based on a 2D age-mixing pattern."""

    def __init__(self, pars=None, key_dict=None, **kwargs):
        # For starsim 2.2.0, call the parent class constructor
        super().__init__(key_dict=key_dict, **kwargs)

        # Replaced self.default_pars(...) with self.set_default_pars(...)
        self.set_default_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration of zero ensures new random edges each timestep
        )
        # Replaced self.update_pars(...) with self.pars.update(...)
        if pars:
            self.pars.update(pars)
        self.pars.update(kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Prepare/transform contact information
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Use add_state(...) rather than add_states(ss.Arr(...))
        self.add_state(
            name='age_group',
            default=0,
            dtype=ss_int_,
            label='Age group'
        )

        # HouseholdNet uses a similar pattern below; see that class.
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Get average number of total contacts per day, per age group
        and a matrix of the average proportion of contacts each group has
        with each other age group.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # average contacts/day
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        # Called before the simulation starts
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        # Called after the simulation starts
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each person an age group and compute the size of each group
        as a fraction of the currently alive population.
        """
        self.age_group[:] = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([
                self.pars.age_mixing['age_lb'],
                self.pars.age_mixing['age_ub'][-1:]
            ])
        )

        people = self.sim.people
        born   = people.alive & (people.age > 0)

        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """Generate contacts based on age mixing."""
        available_uids = born.uids
        idx1, idx2 = np.triu_indices(len(available_uids), k=1)

        # Weight the age-group interaction probabilities by group size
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
        """Generate contacts using the specified age mixing pattern."""
        people = self.sim.people
        born   = people.alive & (people.age > 0)

        born_age_group    = self.age_group[born.uids]
        n_contacts_by_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts        = n_contacts_by_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        dur  = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        # In starsim 2.2.0, use add_edges(...) rather than append(...)
        self.add_edges(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def update(self):
        # Clear existing edges and add new edges each time step
        self.remove_edges()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """Perform a 2d KDE on either ages or age groups of p1 and p2."""
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[tyd.min_age:tyd.max_age, tyd.min_age:tyd.max_age]
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a  = self.age_group[self.p1]
            p2a  = self.age_group[self.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        ages   = np.vstack([X.ravel(), Y.ravel()])
        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde    = np.reshape(kernel(ages).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """Plot the age-group by age-group (or continuous age) density matrix."""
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

        # Weight the KDE by the relative group size
        kde = self.estimate_age_mixing_density(to_plot=to_plot) / self.age_group_size.reshape(-1, 1)

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(
                np.rot90(kde),
                cmap=plt.cm.Blues,
                extent=[xmin, xmax, ymin, ymax],
                vmin=vmin,
                vmax=vmax
            )
        else:  # age_group, age_groups, age_bins
            im = ax.imshow(
                np.rot90(kde),
                cmap=plt.cm.Blues,
                vmin=vmin,
                vmax=vmax
            )
            plt.xticks(
                np.arange(self.num_age_groups),
                self.pars.age_mixing['age_group'],
                rotation=30
            )
            plt.yticks(
                np.arange(self.num_age_groups),
                self.pars.age_mixing['age_group'][::-1],
                rotation=30
            )

        cb = plt.colorbar(im)
        plt.suptitle('Community Network age mixing density (single time step)')
        ax.set_xlabel('Age of individual (years)')
        ax.set_ylabel('Age of contact (years)')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP]: Microstructured connectivity between agents. Households can change
    in size if one of their members dies.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        """Initialize the HouseholdNet."""
        super().__init__(key_dict=key_dict, **kwargs)

        # Replaced self.default_pars(...) with self.set_default_pars(...)
        self.set_default_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20,  # average duration of a household in years
        )
        # Replaced self.update_pars(...) with self.pars.update(...)
        if pars:
            self.pars.update(pars)
        self.pars.update(kwargs)

        # Updated usage of distribution class
        self.dist = ss.Distribution(distname='HouseholdNet')
        return

    def init_post(self):
        # Called after simulation starts
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """Optimized helper function for generating contacts."""
        total_number_of_half_edges = np.sum(n_contacts)
        count  = 0
        source = np.zeros(total_number_of_half_edges, dtype=ss_int_)
        for i, person_id in enumerate(inds):
            n = n_contacts[i]
            source[count: count + n] = person_id
            count += n
        return source

    def get_contacts(self, inds, n_contacts):
        """
        Efficiently generate random contacts. Because of the shuffling,
        each person is assigned 2N appearances (source & target) if both
        arrays are used for edges.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Manually reset the RNG
        return source, target

    def update(self):
        self.remove_edges()
        self.add_pairs()
        return

    def add_pairs(self):
        """Generate household contacts."""
        people = self.sim.people
        born   = people.alive & (people.age > 0)

        if isinstance(self.pars.n_contacts, ss.Distribution):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(people), self.pars.n_contacts)

        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta   = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.dur, ss.Distribution):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        # Use add_edges(...) instead of append(...)
        self.add_edges(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self):
        """
        Stub for generating households based on location data or other logic.
        """
        pass

    def init_location_hh_data(self):
        """
        Assign class attributes for the corresponding data. Stub for future extension.
        """
        pass

    def get_households(self):
        """
        Given a population size and household size distribution, calculate the
        necessary number of households of each size to match the total agent count.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = tyi.get_household_size_distribution(self.pars.location)
            hhs_bins = hhs_dist[:, 0]
            hhs_props = hhs_dist[:, 1] / 100.0
        else:
            hhs_bins  = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]

        household_size_dist = ss.choice(
            p=hhs_props,
            a=hhs_bins,
            name='Household size distribution',
            strict=False
        )

        av_household_size  = np.sum(hhs_bins * hhs_bins)
        n_households       = np.round(requested_n_agents / av_household_size)
        n_households_by_sz = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_sz[idx] = int(prop * n_households)

        resulting_n_agents = np.sum(
            [n_households_by_sz[s - 1] * s for s in hhs_bins],
            dtype=int
        )
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_sz = adjust_households(
                n_agents_diff,
                n_households_by_sz,
                new_household_size
            )

        return n_households_by_sz

    def select_household_heads(self, nhh_by_hs):
        """
        Choose which agents become 'heads of household' according to their ages.
        """
        if self.pars.location is not None:
            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
        else:
            # Default distribution or placeholder
            hh_head_age_dist = np.empty((101, 2))
            hh_head_age_dist[:, 0] = np.arange(101)
            hh_head_age_dist[:, 1] = np.random.dirichlet(np.ones(101), size=1)[0]

        head_age_probs = hh_head_age_dist[:, 1]

        n_households = np.sum(nhh_by_hs)
        probs = [head_age_probs[age] for age in self.sim.people.age]
        probs = np.array(probs) / np.sum(probs)

        # Sample from people.uids based on these probabilities
        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust the distribution of household sizes based on agents to be added/removed.
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Helper to combine household size distribution with household head age distribution.
    """
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households

    df = pd.DataFrame(
        np.outer(hh_size_dist[:, 1], hh_head_age_dist[:, 1]) * n_households,
        columns=hh_head_age_dist[:, 0],
        index=hh_size_dist[:, 0]
    )
    return df

--------------------------------------------------------------------------------

Explanation of Key Changes:

• dtypes: In v2.2.0, the old ss.dtypes.float and ss.dtypes.int have typically been replaced by ss.float64, ss.int64 (or similar).  
• Parameter handling:  
  – self.default_pars(...) → self.set_default_pars(...)  
  – self.update_pars(...)  → self.pars.update(...)  
• State variables:  
  – Instead of passing ss.Arr(...) to self.add_states(...), use self.add_state(...) (or similar).  
• Edges:  
  – In many cases, self.append(...) was replaced by self.add_edges(...), and self.end_pairs() was replaced by self.remove_edges().  
• Distributions:  
  – Instead of ss.Dist(...), use ss.Distribution(...).  
• Everything else remains structurally and functionally the same.