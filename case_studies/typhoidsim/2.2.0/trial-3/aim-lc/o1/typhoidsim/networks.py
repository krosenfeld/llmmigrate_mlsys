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
        self.define_pars(
            age_mixing = None,   # If None, load from tyi.get_age_mix_distribution
            location   = 'Chile',
            dur        = 0       # Duration zero => new random edges each timestep
        )
        self.update_pars(pars, **kwargs)

        # If no age-mixing matrix is given, load from standard
        if self.pars.age_mixing is None:
            self.pars.age_mixing = tyi.get_age_mix_distribution(self.pars.location)

        # Parse contact rates from the age-mixing structure
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Create the Arr for storing each person's age group
        self.add_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Track how big each age group is (fraction of active population)
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Get average number of total contacts/day per age group, plus a matrix
        giving the proportion of contacts a person in group i has with group j.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # contacts per day
        row_sums = contact_rate_matrix.sum(axis=1)
        row_sums[row_sums == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / row_sums.reshape(-1, 1)
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))  # integer count
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        super().init_post(add_pairs=False)  # Let us control the timing of add_pairs
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Find the age group each person belongs to, and compute the fraction
        of agents in each group.
        """
        # Use existing utility: digitize_ages(...) => [0..num_age_bins-1]
        ag = tyu.digitize_ages(
            self.sim.people.age[:],
            np.concatenate([
                self.pars.age_mixing['age_lb'],
                self.pars.age_mixing['age_ub'][-1:],
            ])
        )
        self.age_group[:] = ag

        # Compute fraction of *alive* people in each age group
        alive = self.sim.people.alive & (self.sim.people.age > 0)
        self.age_group_size = np.bincount(
            self.age_group[alive.uids],
            weights=np.ones(len(alive.uids)) / len(alive.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate user–user connections. The difference from a purely random
        approach is that the connection probabilities depend on age groups:
        there's a 2D matrix giving the chance that a 30-yo meets a 10-yo, etc.
        """
        # Gather indices and create upper-triangular contact matrix
        available_uids = born.uids
        idx1, idx2 = np.triu_indices(len(available_uids), k=1)

        # Weight the age-group probabilities by how large each age group is
        # so they sum sensibly for this population
        probs_matrix = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        # For each prospective edge (p1, p2), we sample edge_probs from the joint distribution
        edge_probs = probs_matrix[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]]
        ]
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Actually create edges for the step. We do the standard routine:
        - find who is alive
        - compute n_contacts from contact_rate_num_by_ag_gr
        - pick edges based on random draws from the matrix
        """
        ppl = self.sim.people
        born = ppl.alive & (ppl.age > 0)

        # Each person's age group => pick the row from contact_rate_num_by_ag_gr
        # basically the expected # of daily contacts for that group
        b_agegrp = self.age_group[born.uids]
        n_contacts_by_group = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_group[b_agegrp]

        # p1, p2 => pick from probabilities
        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        # Duration is uniform (0 => each step we recalc)
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        The main network update step, replacing "update()". For each step:
        - remove old edges (end_pairs)
        - re-check age groups
        - rebuild edges
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE on either exact ages or on age groups for p1 and p2.
        Return the estimated kernel density array.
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

        # Flatten data into 2D for spst.gaussian_kde
        coords_mgrid = np.vstack([X.ravel(), Y.ravel()])
        coords_data  = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(coords_data)
        kde_vals = kernel(coords_mgrid).reshape(X.shape)
        return kde_vals

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the age-group by age-group (or exact ages) density matrix as a
        2D histogram (via our kernel density estimate).
        """
        import matplotlib.pyplot as plt

        if to_plot is None:
            to_plot = 'age_group'

        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        kde_grid = self.estimate_age_mixing_density(to_plot=to_plot) / self.age_group_size.reshape(-1, 1)
        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = (0.0, 0.5)

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue',
                    alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(np.rot90(kde_grid), cmap=plt.cm.Blues,
                           extent=[xmin, xmax, ymin, ymax],
                           vmin=vmin, vmax=vmax)
        else:  # i.e., age_group
            im = ax.imshow(np.rot90(kde_grid), cmap=plt.cm.Blues,
                           vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'],
                       rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1],
                       rotation=30)

        cb = plt.colorbar(im)
        plt.suptitle('CommunityNet age mixing density (single time step)')
        ax.set_xlabel('Age/Group of individual')
        ax.set_ylabel('Age/Group of contact')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    WIP: Microstructured connectivity. People form households, which can break
    or change in size if a member dies. For now, we implement simplified logic
    similar to a random contact generator.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts = ss.constant(10),
            location   = None,
            dur        = 20,     # average household duration
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')  # Default RNG
        return

    def init_post(self, add_pairs=True):
        super().init_post(add_pairs=False)
        if add_pairs:
            self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """Optimized helper for half-edge expansions."""
        total = np.sum(n_contacts)
        count = 0
        source = np.zeros(total, dtype=ss_int_)
        for i, person_id in enumerate(inds):
            n = n_contacts[i]
            source[count: count + n] = person_id
            count += n
        return source

    def get_contacts(self, inds, n_contacts):
        """
        Like a random net approach. Each agent has n_contacts half-edges, which
        are randomly matched.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # manually reset the RNG
        return source, target

    def add_pairs(self):
        """Generate edges for the given day based on n_contacts."""
        ppl = self.sim.people
        alive = ppl.alive & (ppl.age > 0)

        # Possibly draw from a Dist or just use a constant
        if isinstance(self.pars.n_contacts, ss.Dist):
            n_cont = self.pars.n_contacts.rvs(alive.uids)
        else:
            n_cont = np.full(len(alive), self.pars.n_contacts)

        # interpret 'one-way' => /2 to get the actual adjacency matrix
        n_cont = sc.randround(n_cont / 2).astype(ss_int_)

        # find p1, p2
        p1, p2 = self.get_contacts(alive.uids, n_cont)
        beta   = np.ones(len(p1), dtype=ss_float_)

        # durations
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        The main step function – remove old pairs, re-add new ones, etc.
        Household composition changes could be integrated here in future.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def make_households(self):
        """
        (Placeholder)
        Could be used to assign the population into discrete households
        based on distribution data. Then we form intra-household edges.
        """
        pass

    def init_location_hh_data(self):
        """ Possibly load location-based household stats. (Placeholder) """
        pass

    def get_households(self):
        """
        Create distribution of households from typical data. Variation is
        handled by generating random draws from that distribution to match
        the population.
        """
        # Basic approach to fill out below
        pass


# Helper function for adjusting households, used by get_households above
def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust the distribution of household sizes based on how many agents need
    to be added/removed. This is a mechanical solution that tries to keep the
    overall distribution near the target.
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example function if needed for more advanced logic for picking the ages
    of household heads. Not used in the placeholder code above.
    """
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    # Probability of each household size
    hh_size_prob = nhh_by_hs / n_households
    # Outer product => Df with index=household sizes, columns=ages
    df = pd.DataFrame(
        np.outer(hh_size_prob, hh_head_age_dist[:, 1]) * n_households,
        index  = hh_size_prob,
        columns= hh_head_age_dist[:, 0]
    )
    return df