import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet"]


##############################################################################
# Placeholder references to external logic
# (Please implement or replace these with your own data or logic)
##############################################################################

MIN_AGE = 0
MAX_AGE = 100

def get_age_mix_distribution(location):
    """
    Placeholder function to retrieve age-mixing distributions.
    Replace with your own logic to return an object/dict containing:
      - 'matrix': a 2D NumPy array [n_age_groups x n_age_groups]
      - 'age_lb': 1D array of age bin lower bounds
      - 'age_ub': 1D array of age bin upper bounds
      - 'age_group': (optional) descriptive labels
    """
    raise NotImplementedError(f"get_age_mix_distribution() not implemented; please supply logic for location='{location}'")


def get_household_size_distribution(location):
    """
    Placeholder function to retrieve location-specific household size distribution.
    Expected to return an array of shape (m, 2) with [household_size, percentage].
    """
    raise NotImplementedError(f"get_household_size_distribution() not implemented; please supply logic for location='{location}'")


def get_household_head_age_distribution(location):
    """
    Placeholder function to retrieve location-specific household-head age distribution.
    Expected to return an array of shape (k, 2) with [age, probability].
    """
    raise NotImplementedError(f"get_household_head_age_distribution() not implemented; please supply logic for location='{location}'")


def digitize_ages(ages, bins):
    """
    Placeholder function for age digitization. Usually np.digitize with optional checks.
    """
    return np.digitize(ages, bins) - 1  # e.g. bin index starts at 0 by default


##############################################################################
# Main classes
##############################################################################

class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    Assumes the existence of an age_mixing structure with keys:
        - 'matrix':     2D array [n_age_groups x n_age_groups]
        - 'age_lb':     1D array of lower bounds
        - 'age_ub':     1D array of upper bounds
        - 'age_group':  1D array/list of string labels (optional)
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)

        # Define default parameters
        self.define_pars(
            age_mixing = None,    # Will fetch from placeholder if None
            location   = 'Chile', # Example default
            dur        = 0,       # Duration=0 => new edges formed on each step
        )
        self.update_pars(pars, **kwargs)

        # If no matrix was provided, fetch from a placeholder function
        if self.pars.age_mixing is None:
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Get mixture rates
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define states
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Get average number of total contacts per "unit time" (e.g. per day)
        for each age group, plus a matrix of the proportion of contacts going
        to each (src->dst) age group.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # shape: n x n
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)

        # Convert float daily contacts to integer daily rates
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """ Initialization step before the simulation starts. """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """ Initialization step after the sim is mostly set up (e.g. after People init). """
        super().init_post(add_pairs=False)  # Let us explicitly add pairs below
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Find each person’s age group, store it in self.age_group,
        and measure each group size (fraction of total).
        """
        alive = self.sim.people.alive
        self.age_group[:] = digitize_ages(
            self.sim.people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]])
        )

        # Size in fraction among those who are alive & age>0
        born = alive & (self.sim.people.age > 0)
        denom = len(born.uids)
        if not denom:
            self.age_group_size = np.zeros(self.num_age_groups)
        else:
            self.age_group_size = np.bincount(
                self.age_group[born.uids],
                weights=np.ones(len(born.uids))/denom
            )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate contacts based on age mixing.

        Args:
            born (BoolArr): mask of who is "alive & age>0"
            n_contacts: an array with the number of contacts for each agent
                        (not directly used in this method but included for
                        potential future expansions).
        Returns:
            source, target: arrays of equal length giving edges
        """
        available_uids = born.uids

        # All possible edges: upper triangle
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted by self.age_mix_matrix_probs plus the local group size
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)
        edge_probs = probs[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]],
        ]
        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Build the actual edges for this network, using the precomputed
        age_mixing distribution.
        """
        people = self.sim.people
        born   = people.alive & (people.age > 0)

        # E.g. daily contact load for each age group
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        # Each individual's daily contacts, based on their group
        person_contacts = n_contacts_by_age_grp[self.age_group[born.uids]]

        # Actually create edges
        p1, p2 = self.get_contacts(born, person_contacts)
        beta   = np.ones(len(p1), dtype=ss_float_)
        dur    = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Overridden step() method:
        - end expired edges
        - recalc age groups for newly born or newly aged people
        - add pairs
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE on either actual ages or age-group indices of p1/p2.
        Args:
            to_plot: either 'age'/'ages' or 'age_group'/'age_bins'
        Returns:
            kde: 2D array of kernel density estimates
        """
        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
            X, Y = np.mgrid[MIN_AGE:MAX_AGE, MIN_AGE:MAX_AGE]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
        else:
            raise ValueError(f"Unknown to_plot={to_plot}")

        # KDE
        points = np.vstack([p1a, p2a])
        grid   = np.vstack([X.ravel(), Y.ravel()])
        kernel = spst.gaussian_kde(points)
        kde    = np.reshape(kernel(grid).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the age→age or age_group→age_group density matrix from the
        current set of edges. Requires matplotlib.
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
            raise ValueError(f"Unknown to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot)

        fig, ax = plt.subplots(figsize=(10, 8))
        # Plot edges as scatter
        ax.plot(p1a, p2a, '.', color='dodgerblue', alpha=0.1, markersize=2)

        # Display the kernel density
        if to_plot in ['age', 'ages']:
            # Assume X range is [MIN_AGE, MAX_AGE]
            extent = [MIN_AGE, MAX_AGE, MIN_AGE, MAX_AGE]
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, extent=extent,
                           origin='upper', alpha=0.3)
        else:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, alpha=0.3)

        cb = plt.colorbar(im)

        if to_plot in ['age', 'ages']:
            ax.set_xlabel('Age of p1')
            ax.set_ylabel('Age of p2')
        else:
            ax.set_xlabel('Age group of p1')
            ax.set_ylabel('Age group of p2')

        plt.suptitle('Age mixing density')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP]: an example microstructured connectivity between agents, forming
    households that can endure or dissolve as members die, etc.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            n_contacts = ss.constant(10),
            location   = None,
            dur        = 20,  # average duration of a household in years
        )
        self.update_pars(pars, **kwargs)
        # Create an RNG distribution just for this network
        self.dist = ss.Dist(distname='HouseholdNet')
        return

    def init_post(self, add_pairs=True):
        super().init_post(add_pairs=False)
        if add_pairs:
            self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """Optimized helper function for getting contacts"""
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
        Efficiently generate random contacts, half for p1, half for p2,
        plus a permutation to link them.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Reset the RNG manually
        return source, target

    def step(self):
        """ Example step to remove old edges and add new """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """ Generate contacts """
        people = self.sim.people
        born   = people.alive & (people.age > 0)

        # Compute how many contacts each agent has
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(born.uids), self.pars.n_contacts)

        # Convert from total to half edges
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta   = np.ones(len(p1), dtype=ss_float_)
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self):
        raise NotImplementedError("make_households() not implemented yet")

    def init_location_hh_data(self):
        raise NotImplementedError("init_location_hh_data() not implemented yet")

    def get_households(self):
        """
        Example logic for building a distribution of households by sampling from
        a household size distribution, ensuring the total matches n_agents.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = get_household_size_distribution(self.pars.location)  # shape [k,2]
            hhs_bins  = hhs_dist[:, 0].astype(int)
            hhs_props = hhs_dist[:, 1]/100.0
        else:
            # Default example
            hhs_bins  = np.arange(1,11)
            hhs_props = np.array([0.25, 0.125, 0.125, 0.10,0.10, 0.06,0.06,0.06,0.06,0.06])

        household_size_dist = ss.choice(p=hhs_props, a=hhs_bins, name='Household size dist', strict=False)

        av_household_size  = np.sum(hhs_bins*hhs_bins)
        n_households       = int(np.round(requested_n_agents / av_household_size))
        n_households_by_sz = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_sz[idx] = int(prop * n_households)

        # Compare final #agents
        resulting_n_agents = np.sum([n_households_by_sz[s-1]*s for s in hhs_bins], dtype=int)
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_sz = self.adjust_households(n_agents_diff,
                                                                       n_households_by_sz,
                                                                       new_size)

        return n_households_by_sz

    @staticmethod
    def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
        """
        Adjusts the distribution (counts) of households of each size,
        based on a known delta in population count.
        """
        sign = -np.sign(delta_agents)
        delta_agents += sign*delta_hh_size
        nhh_by_hs[delta_hh_size - 1] += sign
        return delta_agents, nhh_by_hs

    def select_household_heads(self, nhh_by_sz):
        """
        Example selection logic for picking "household heads" based on location-specific data.
        """
        if self.pars.location is not None:
            hh_head_age_dist = get_household_head_age_distribution(self.pars.location)
            # shape e.g. [num_ages, 2]: [age, probability]
        else:
            # trivial fallback
            hh_head_age_dist = np.zeros((101,2), dtype=ss_float_)
            hh_head_age_dist[:,0] = np.arange(101)
            # random dirichlet
            hh_head_age_dist[:,1] = np.random.dirichlet(np.ones(101), size=1)[0]

        n_households  = np.sum(nhh_by_sz)
        head_age_probs = hh_head_age_dist[:,1]
        # Weighted sample among sim's people
        ages = self.sim.people.age[:]
        # Probability is the fraction of each agent's age over sum
        # (Simplified example)
        weights = head_age_probs[np.round(ages).astype(int)]
        weights /= weights.sum()

        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=weights)
        return head_uids


##############################################################################
# Additional helper functions
##############################################################################

def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example function: given counts of households by size, plus a distribution for
    the household-head ages, produce a 2D array enumerating how many households
    with a certain size have a certain age (all placeholders).
    """
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    # Turn to probabilities
    hh_size_dist = nhh_by_hs / n_households

    # Outer product of size distribution with head-age distribution
    df = pd.DataFrame(
        np.outer(hh_size_dist, hh_head_age_dist[:,1]) * n_households,
        index  = hh_size_dist,   # household sizes
        columns= hh_head_age_dist[:,0]  # ages
    )
    return df


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    A stand-alone version of the household adjustment logic, if needed externally.
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign*delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs