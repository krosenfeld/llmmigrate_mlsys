import numpy as np
import numba as nb
import scipy.stats as spst
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet", 
           "adjust_households", "generate_household_head_by_size_distribution"]


##############################################################################
# Placeholder or helper functions -- adapt to your own logic or data sources #
##############################################################################

def get_age_mix_distribution(location):
    """
    Placeholder for retrieving an age mixing distribution.

    You can adapt this to fetch real data, e.g. from a file or database;
    the returned object should be a dictionary with e.g.:
        {
          'matrix': np.array(...),  # contact-rate matrix
          'age_lb': np.array(...),
          'age_ub': np.array(...),
          'age_group': [...]
        }
    """

    # Minimal example: a 3x3 matrix of random mixing for demonstration
    # location is unused
    age_mix = {
        'matrix': np.array([
            [1.0, 0.5, 0.2],
            [0.5, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ]),
        'age_lb': np.array([   0,  15, 60]),
        'age_ub': np.array([ 15,  60,100]),
        'age_group': ['0-14','15-59','60+']
    }
    return age_mix


def get_household_size_distribution(location):
    """
    Placeholder for retrieving a household-size distribution for a given location.
    Must return a 2D array [size, proportion], e.g.:
        [[1, 25], [2, 20], ... ] sums to 100 in 2nd column if it's percentages
    """
    arr = np.array([
       [1, 35],
       [2, 30],
       [3, 20],
       [4, 10],
       [5,  5],
    ], dtype=float)
    return arr


def get_household_head_age_distribution(location):
    """
    Placeholder for retrieving distribution of household-head ages.
    Must return a 2D array [Age, Probability].
    """
    # Here, simply uniform over 100 ages.
    age_vals = np.arange(101)
    probs = np.full_like(age_vals, 1/101, dtype=float)
    return np.column_stack((age_vals, probs))


def digitize_ages(ages, bins):
    """
    Helper function to assign each person an index of which bin (age group) they belong to.
    Returns array of age-group indices for each person's age.
    """
    return np.digitize(ages, bins) - 1  # e.g. bin 0 => -1 => handle as needed


MIN_AGE, MAX_AGE = 0, 100  # For the 2D KDE


##############################################################################
#                           CommunityNet Class                               #
##############################################################################

class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    This example uses a user-supplied (or default) set of contact rates
    across age groups to determine who contacts whom.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        """
        Args:
            pars (dict): optional dictionary of parameters, typically including:
                - age_mixing (dict): dictionary with contact-rate matrix
                - location (str): label for location-based distribution
                - dur (float): average duration for edges (0 = recreate each step)
            key_dict (dict): optional dictionary specifying dtypes for edges
            kwargs (dict): additional parameters
        """
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing = None,
            location   = 'Chile',
            dur        = 0.0,
        )
        self.update_pars(pars, **kwargs)

        # If not provided, fetch or define a default age-mixing distribution
        if self.pars.age_mixing is None:
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Parse the mixing data
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define the "age_group" state variable for each agent
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )

        # Will store fraction of population in each age group
        self.age_group_size = None
        return


    def get_contact_rates(self):
        """
        Returns:
            - contact_rate_num: integer array of total contacts/day summed over each age group
            - contact_rate_probs: fraction of those daily contacts going to each other age group
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid div by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        contact_rate_num   = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs


    def init_pre(self, sim):
        """
        Called before the sim is initialized fully. Typically needed for
        reading any parameters that require sim context (if relevant).
        """
        super().init_pre(sim)
        return


    def init_post(self, add_pairs=True):
        """
        Called after the sim is initialized. We use it to figure out which
        age group each agent belongs to, and potentially form the first pairs.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return


    def get_age_groups(self):
        """
        Assign each person to an age group and calculate how many are in each group.
        """
        people = self.sim.people
        alive_mask = people.alive & (people.age > 0)

        # Assign each agent's age group
        self.age_group[:] = digitize_ages(
            people.age[:],
            np.concatenate([self.pars.age_mixing['age_lb'],
                            self.pars.age_mixing['age_ub'][-1:]])
        )

        # Fraction of total population in each group, restricted to "alive, age>0"
        self.age_group_size = np.bincount(
            self.age_group[alive_mask.uids],
            weights=np.ones(len(alive_mask.uids)) / len(alive_mask.uids)
        )
        return


    def get_contacts(self, born, n_contacts):
        """
        Uses the age mix matrix probabilities to determine whether an edge forms
        between two individuals. Weighted by self.age_group_size so that repeated
        edges are more likely in bigger groups.
        """
        available_uids = born.uids
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted by population fraction
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1,1)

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
        Called each step (or once) to form edges for the entire population.
        For demonstration, we interpret the daily contact rates as the
        "number of half-edges" each agent has, then pair them.
        """
        people  = self.sim.people
        born    = people.alive & (people.age > 0)

        # For each living person, find how many contacts they get
        born_age_group = self.age_group[born.uids]
        n_contacts_by_ag_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_ag_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        # Create edges
        beta = np.ones(len(p1), dtype=ss_float_)
        dur  = np.full(len(p1), self.pars.dur, dtype=ss_float_)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return


    def step(self):
        """
        Called each simulation step. Typically for dynamic networks,
        you remove old pairs, update states, and add new ones.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return


    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D Kernel Density Estimation on either:
            - raw ages of p1, p2
            - or age_group values of p1, p2
        """
        if to_plot is None:
            to_plot = 'age_group'
        p1a = None
        p2a = None

        if to_plot in ['age','ages']:
            # Use raw ages
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
            x_grid, y_grid = np.mgrid[MIN_AGE:MAX_AGE, MIN_AGE:MAX_AGE]
        elif to_plot in ['age_group','age_groups','age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
            x_grid, y_grid = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        values = np.vstack([p1a, p2a])
        coords = np.vstack([x_grid.ravel(), y_grid.ravel()])

        kernel = spst.gaussian_kde(values)
        kde    = np.reshape(kernel(coords).T, x_grid.shape)
        return kde


    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot a density matrix for the age or age-group pairs.
        """
        if to_plot is None:
            to_plot = "age_group"

        if to_plot in ['age','ages']:
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group','age_groups','age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot)

        fig, ax = plt.subplots(figsize=(10, 7))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age','ages']:
            ax.plot(p1a, p2a, '.', color='dodgerblue', alpha=0.1, markersize=1)
            ax_min, ax_max = min(p1a.min(),p2a.min()), max(p1a.max(),p2a.max())

            im = ax.imshow(np.rot90(kde), cmap='Blues', extent=[ax_min, ax_max, ax_min, ax_max],
                           vmin=vmin, vmax=vmax, interpolation='none')

        else:  # 'age_group' etc.
            im = ax.imshow(np.rot90(kde), cmap='Blues', vmin=vmin, vmax=vmax)
            xticks = np.arange(self.num_age_groups)
            plt.xticks(xticks, self.pars.age_mixing['age_group'], rotation=30)
            plt.yticks(xticks, self.pars.age_mixing['age_group'][::-1], rotation=30)

        cb = plt.colorbar(im, ax=ax)
        cb.set_label('Density')
        ax.set_title('CommunityNet: age mixing density')
        ax.set_xlabel('Age or Age group (p1)')
        ax.set_ylabel('Age or Age group (p2)')
        fig.tight_layout()
        return fig



##############################################################################
#                           HouseholdNet Class                                #
##############################################################################

class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP] Example: microstructured connectivity between agents in "households."
    A future implementation might provide logic to handle births, partner
    formation, children leaving home, etc.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts = ss.constant(10),
            location   = None,
            dur        = 20,  # average duration for a "household" in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')  # RNG distribution
        return

    def init_post(self):
        super().init_post()
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        Number of 'half-edges' each person has is n_contacts[i].
        E.g., 5 half-edges => 5 potential connections to fill.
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
        Shuffle the half-edges to form partnerships. For each half-edge "source[i]",
        the "target[i]" is a random one, resulting in a random pairing among
        the living individuals in 'inds'.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        # Advance RNG to ensure no repeated state
        self.dist.jump()
        return source, target

    def step(self):
        """
        Called on each timestep: remove ended edges, add new ones, etc.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        Each timestep, for demonstration, we decide how many "household" relationships
        exist, in a simple random way. In practice, you'd configure a more realistic
        approach to forming households.
        """
        people   = self.sim.people
        born     = people.alive & (people.age > 0)

        # Each living person is assigned n_contacts half-edges
        if isinstance(self.pars.n_contacts, ss.Dist):
            n_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            n_val      = int(self.pars.n_contacts)
            n_contacts = np.full(len(born.uids), n_val, dtype=ss_int_)

        # Halve them, since each pair uses 2 half-edges
        n_contacts = sc.randround(n_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, n_contacts)
        beta   = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self):
        """
        Stub for assigning agents to households. Could be extended to handle
        multi-person households, etc.
        """
        pass

    def init_location_hh_data(self):
        """
        Placeholder for reading location-based household data
        """
        pass

    def get_households(self):
        """
        Example function for computing how many households of each size
        should be created to match a distribution. Returns an array indicating
        how many households of each size to create.  This is a demonstration
        approach only.
        """
        requested_n_agents = self.sim.pars.n_agents

        if self.pars.location is not None:
            hhs_dist = get_household_size_distribution(self.pars.location)
        else:
            # Use a default
            hhs_dist = get_household_size_distribution('Default')

        # Example approach
        hhs_bins  = hhs_dist[:,0]
        hhs_props = (hhs_dist[:,1] / 100.0)
        household_size_dist = ss.choice(p=hhs_props, a=hhs_bins, name='Household sizes', strict=False)

        av_household_size = np.sum(hhs_bins * hhs_bins)
        n_households      = np.round(requested_n_agents / av_household_size)
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)

        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Tally the number of agents
        resulting_n_agents = np.sum([
            n_households_by_size[int(sz - 1)] * sz for sz in hhs_bins
        ], dtype=int)

        # Adjust as needed
        n_agents_diff = resulting_n_agents - requested_n_agents
        while n_agents_diff != 0:
            new_hh_size = household_size_dist.rvs(1)
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff, n_households_by_size, new_hh_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Example for assigning a 'head of household' by sampling from an age dist.

        This entire approach is just a placeholder for demonstration.
        """
        if self.pars.location is not None:
            hh_head_age_dist = get_household_head_age_distribution(self.pars.location)
        else:
            hh_head_age_dist = get_household_head_age_distribution('Default')

        head_age_probs = hh_head_age_dist[:,1]
        n_households   = np.sum(nhh_by_hs)

        # Probability that a given age is a "head" age
        ages = self.sim.people.age
        probs = np.array([head_age_probs[int(age)] for age in ages], dtype=float)
        probs /= probs.sum()

        head_uids = np.random.choice(
            self.sim.people.uids, size=n_households, p=probs
        )
        return head_uids


##############################################################################
#             Methods for adjusting or generating household dist             #
##############################################################################

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust the distribution of households by adding or removing one household
    of size `delta_hh_size`, thus adding or removing that many people.

    Args:
        delta_agents (int): how many agents still need adding/removal (negative => need more agents)
        nhh_by_hs (np.array): array of existing household counts by size
        delta_hh_size (int): size of the household to add or remove

    Returns:
        (new_delta, new_nhh_by_hs)
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[int(delta_hh_size - 1)] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example function for combining household-size distribution with
    household-head-age distribution, returning a cross-tab or matrix
    of [household size] x [household-head age].
    """
    import pandas as pd

    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / float(n_households)

    # Example: combine them in a simple outer product
    df = pd.DataFrame(
        np.outer(hh_size_dist, hh_head_age_dist[:,1]) * n_households,
        index=hh_size_dist.shape if hh_size_dist.ndim>0 else [hh_size_dist],
        columns=hh_head_age_dist[:,0]
    )
    return df