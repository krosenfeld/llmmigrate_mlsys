import numpy as np
import numba as nb
import scipy.stats as spst

import sciris as sc
import starsim as ss

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet"]

###############################################################################
# Placeholder utility functions and sample data
###############################################################################

def placeholder_get_age_mix_distribution(location):
    """
    Placeholder for an age mixing distribution based on a location.
    It should return a dict with:
      - 'age_lb': array of lower bounds for age bins
      - 'age_ub': array of upper bounds for age bins
      - 'age_group': list/string labels
      - 'matrix': 2D matrix of average contacts per day
    """
    # Example for illustration only — use real data for production
    return dict(
        age_lb=np.array([0, 5, 15, 30, 50, 65]),
        age_ub=np.array([5, 15, 30, 50, 65, 100]),
        age_group=['0–4', '5–14', '15–29', '30–49', '50–64', '65+'],
        matrix=np.array([[1.0, 0.5, 0.3, 0.2, 0.1, 0.1],  # Example "contact rates"
                         [0.5, 1.2, 1.0, 0.6, 0.3, 0.2],
                         [0.3, 1.0, 1.8, 0.9, 0.4, 0.3],
                         [0.2, 0.6, 0.9, 1.5, 0.8, 0.5],
                         [0.1, 0.3, 0.4, 0.8, 1.3, 0.6],
                         [0.1, 0.2, 0.3, 0.5, 0.6, 1.0]])
    )

def placeholder_get_household_size_distribution(location):
    """
    Placeholder for a household size distribution, returning np.array of shape (n,2),
    where column 0 is the household size, and column 1 is the % distribution.
    """
    # Example data: more smaller households, fewer large households
    # Example for location-based data
    return np.array([
        [1, 25],
        [2, 30],
        [3, 20],
        [4, 15],
        [5, 10],
    ], dtype=float)

def placeholder_get_household_head_age_distribution(location):
    """
    Placeholder for a household head age distribution, returning np.array of shape (n,2),
    where column 0 is an age, and column 1 is the probability of that age being the HH head.
    """
    # Example uniformly distributed from 20–60
    ages = np.arange(20, 61)
    pvals = np.ones_like(ages, dtype=float)
    pvals /= pvals.sum()
    return np.column_stack((ages, pvals))

def placeholder_digitize_ages(ages, bins):
    """
    Placeholder for a digitize function — explicitly returns bin indices for ages.
    Returns array of the same shape as ages.
    """
    return np.digitize(ages, bins, right=False) - 1  # shift so first bin is index 0

# Default min/max ages for the density plots
DEFAULT_MIN_AGE = 0
DEFAULT_MAX_AGE = 100

###############################################################################
# CommunityNet
###############################################################################

class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            # Any parameters not part of the default star-sim set
            age_mixing    = None,
            location      = 'Chile',
            dur           = 0.0,  # 0 => new random edges are formed every step
        )
        self.update_pars(pars, **kwargs)

        # Provide a default age mixing if not supplied
        if self.pars.age_mixing is None:
            self.pars.age_mixing = placeholder_get_age_mix_distribution(self.pars.location)

        # Convert age contact matrix into a contact rate distribution
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define a new state "age_group" for each person
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Age group fractions used for weighting
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Convert the specified contact matrix into:
          - contact_rate_num: daily contact count per age group
          - contact_rate_probs: row-stochastic occupant proportion
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # daily contacts among age groups
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        super().init_post()
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Determine which age group each person is in, store in self.age_group,
        and store fraction of population per group in self.age_group_size.
        """
        # Digitize ages
        bins = np.concatenate([self.pars.age_mixing['age_lb'],
                               self.pars.age_mixing['age_ub'][-1:]])
        self.age_group[:] = placeholder_digitize_ages(self.sim.people.age[:], bins)

        # Restrict to people who are alive and above age 0
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Age group fraction
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Produce random edges according to the given age-mixing matrix,
        connecting newly "born" or alive & valid agents.
        """
        available_uids = born.uids

        # Get all possible pair indices
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted by age group distribution => modifies the matrix
        # so that small age groups do not "overconnect"
        # i.e., multiply row i by fraction of group i in the population
        weighted_probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        # Prob of edges between i & j is age-dependent
        # pull out the age-group from each index
        group_i = self.age_group[available_uids[idx1]]
        group_j = self.age_group[available_uids[idx2]]
        edge_probs = weighted_probs[group_i, group_j]

        connected = np.random.random(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Add edges to the network based on age group mixing.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Map each person's group -> how many contacts
        born_age_group = self.age_group[born.uids]
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_age_grp[born_age_group]

        # Create edges
        p1, p2 = self.get_contacts(born, n_contacts)
        beta_vals = np.ones(len(p1), dtype=ss_float_)
        dur_vals  = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta_vals, dur=dur_vals)
        return

    def step(self):
        """
        Each timestep ends existing edges, re-checks age groups, and re-adds edges.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D kernel density estimate (KDE) on either absolute ages or age groups
        from p1/p2. Returns a 2D array 'kde' of shape (X.shape).

        If to_plot='age', uses self.sim.people.age;
           to_plot='age_group', uses self.age_group.
        """
        if to_plot in ['age', 'ages']:
            p1_vals = self.sim.people.age[self.edges.p1]
            p2_vals = self.sim.people.age[self.edges.p2]
            Xgrid, Ygrid = np.mgrid[DEFAULT_MIN_AGE:DEFAULT_MAX_AGE,
                                    DEFAULT_MIN_AGE:DEFAULT_MAX_AGE]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1_vals = self.age_group[self.edges.p1]
            p2_vals = self.age_group[self.edges.p2]
            Xgrid, Ygrid = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
        else:
            raise ValueError(f"Unknown option for to_plot='{to_plot}'")

        combined_grid = np.vstack([Xgrid.ravel(), Ygrid.ravel()])
        data_vals = np.vstack([p1_vals, p2_vals])

        kernel = spst.gaussian_kde(data_vals)
        kde = kernel(combined_grid).reshape(Xgrid.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the 2D density matrix for age mixing. If to_plot='age_group', show the
        matrix for binned age groups; if 'age', show continuous ages.
        """
        import matplotlib.pyplot as plt
        if to_plot is None:
            to_plot = 'age_group'

        if to_plot in ['age', 'ages']:
            p1_vals = self.sim.people.age[self.edges.p1]
            p2_vals = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1_vals = self.age_group[self.edges.p1]
            p2_vals = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option for to_plot='{to_plot}'")

        kde = self.estimate_age_mixing_density(to_plot=to_plot)

        fig, ax = plt.subplots(figsize=(10, 6))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1_vals, p2_vals, '.',
                    markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1_vals.min(), p1_vals.max()
            ymin, ymax = p2_vals.min(), p2_vals.max()
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                           extent=[xmin, xmax, ymin, ymax],
                           vmin=vmin, vmax=vmax)
            ax.set_xlabel('Age (years)')
            ax.set_ylabel('Age of contact (years)')

        else:  # age_group or age_bins
            im = ax.imshow(np.rot90(kde),
                           cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'], rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1], rotation=30)
            ax.set_xlabel('Age group of individual')
            ax.set_ylabel('Age group of contact')

        cb = plt.colorbar(im, ax=ax)
        cb.set_label('Density')

        plt.suptitle('Community Network age mixing density', weight='bold')
        plt.tight_layout()
        return fig


###############################################################################
# HouseholdNet
###############################################################################

class HouseholdNet(ss.DynamicNetwork):
    """
    Microstructured connectivity among agents (households). WIP example that
    uses a random assignment approach to household membership.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts = ss.constant(10),
            location   = None,
            dur        = 20,  # average multi-year household duration
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')
        return

    def init_post(self):
        super().init_post()
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        Create a repeated array of person IDs based on the number of contacts
        each person has chosen to make. (One-directional.)
        """
        total_number_of_half_edges = np.sum(n_contacts)
        count = 0
        source = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        for i, person_id in enumerate(inds):
            n = n_contacts[i]
            source[count : count + n] = person_id
            count += n
        return source

    def get_contacts(self, inds, n_contacts):
        """
        Shuffle the half-edges to form random pairings for next adjacency.
        Each person i gets n_contacts[i] half-edges in 'source', matched randomly with 'target'.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Force next call to use a different RNG state
        return source, target

    def step(self):
        """
        Update the household network each timestep by ending old pairs and creating new random pairs.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        Generate contacts for the newly "alive" population. (Conceptual approach only.)
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)
        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(born.uids), self.pars.n_contacts)

        # Convert from two-way to one-way
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    ###################################################################
    # Example placeholders for extended household logic
    ###################################################################

    def make_households(self):
        """
        Example method for a more advanced approach: dividing the population
        into real household groups instead of random pairing. Not fully implemented.
        """
        pass

    def init_location_hh_data(self):
        """
        Set class attributes for the location’s household distributions or other data.
        """
        pass

    def get_households(self):
        """
        Example placeholder. For a specified location, produce a distribution
        of household sizes consistent with that region. Then ensure that the
        total number of agents matches your sim’s population.
        """
        requested_n_agents = self.sim.pars.n_agents
        # e.g., get distribution
        hhs_dist = placeholder_get_household_size_distribution(self.pars.location)
        # ...
        # Return a vector of #households of each size
        return np.array([0])  # placeholder

    def select_household_heads(self, nhh_by_hs):
        """
        Example placeholder. For each household group of size s, assign a "head"
        based on an age or other distribution, e.g. female or older adult.
        """
        hh_head_age_dist = placeholder_get_household_head_age_distribution(self.pars.location)
        n_households = np.sum(nhh_by_hs)
        # ...
        # Return set of UIDs
        return np.array([], dtype=ss_int_)

    ###########################################################################
    # Utility function: example approach to adjusting HH distribution if needed
    ###########################################################################

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust distribution (or total #) of households if the # of agents is over/under.
    sign <0 => remove households, sign>0 => add households
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] = nhh_by_hs[delta_hh_size - 1] + sign
    return delta_agents, nhh_by_hs

def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Illustrative approach: 2D array representing #households for each (size X head-age).
    Not used by default but can be adapted for more complex logic.
    """
    import pandas as pd
    n_households = np.sum(nhh_by_hs)
    hh_size_prop = nhh_by_hs / n_households

    # Example "outer product": scale each household size fraction by each head-age fraction
    df = pd.DataFrame(
        np.outer(hh_size_prop, hh_head_age_dist[:, 1]) * n_households,
        columns=hh_head_age_dist[:, 0],
        index=np.arange(1, len(nhh_by_hs) + 1)
    )
    return df