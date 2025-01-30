import numpy as np
import numba as nb
import scipy.stats as spst
import sciris as sc
import starsim as ss

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet"]


##############################################################################
# Placeholder references for local modules "tyd", "tyi", "tyu"               #
##############################################################################

# min_age and max_age placeholders for demonstration:
MIN_AGE = 0
MAX_AGE = 100

def get_age_mix_distribution(location):
    """
    Placeholder function for "tyi.get_age_mix_distribution(location)".
    Replace with your own function or data ingestion mechanism.

    Returns a dictionary with fields 'matrix', 'age_lb', 'age_ub', 'age_group'.
    """
    # Example age mixing distribution for demonstration only
    return {
        'matrix': np.array([
            [1.0, 0.2, 0.0],
            [0.2, 1.5, 0.3],
            [0.0, 0.3, 0.5]
        ]),
        'age_lb': np.array([0, 20, 60]),
        'age_ub': np.array([20, 60, 120]),
        'age_group': ['0-19', '20-59', '60+'],
    }

def get_household_size_distribution(location):
    """
    Placeholder for "tyi.get_household_size_distribution(location)".
    Returns an array of shape (n,2), with the first column = size, second = fraction or percentage.
    """
    # Example distribution for demonstration
    # For sizes [1,2,3,4,5...], some percentages or weights
    return np.array([
        [1, 30],
        [2, 25],
        [3, 20],
        [4, 15],
        [5, 10],
    ], dtype=float)

def get_household_head_age_distribution(location):
    """
    Placeholder for "tyi.get_household_head_age_distribution(location)".
    Suppose it returns age in col0 and fraction-of-heads for col1.
    """
    # Example distribution: for ages 0..100 in steps of 10, just uniform
    ages = np.arange(0, 101, 10)
    vals = np.ones_like(ages, dtype=float)
    vals /= vals.sum()
    out = np.column_stack([ages, vals])
    return out

def digitize_ages(ages, bins):
    """
    Placeholder for "tyu.digitize_ages(ages, bins)".
    Preferably, you can directly use np.digitize if it suits your logic.
    """
    return np.digitize(ages, bins, right=False)

##############################################################################


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    Extends starsim.DynamicNetwork with custom logic.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)

        # Define and set default parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration=0 ensures that edges are re-formed each time step
        )
        self.update_pars(pars, **kwargs)

        # If none specified, fetch a placeholder distribution
        if self.pars.age_mixing is None:
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Non-stored values: contact rates and probabilities
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define a People-level state for age group
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # For storing the fraction of each age group among the currently "born" agents
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        From the age mixing dictionary, build:
          1) contact_rate_num: integer daily contact counts per age group (sum across columns)
          2) a probability matrix (age_mix_matrix_probs) for cross-group mixing
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # average contacts per day
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid divide-by-zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Convert total daily contact rate into int
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """
        Pre-initialization with sim info if needed.
        """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        Post-initialization, create the states needed, then optionally form edges.
        """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Compute an integer "age_group" for each agent and the fraction of each group
        among the current set of alive, non-newborn agents.
        """
        # Using a placeholder function to assign bins
        ages = self.sim.people.age[:]
        bins = np.concatenate([self.pars.age_mixing['age_lb'],
                               self.pars.age_mixing['age_ub'][-1:]])
        self.age_group[:] = digitize_ages(ages, bins)

        # Now compute fraction in each group among the "born" (alive & age>0)
        people = self.sim.people
        born = people.alive & (people.age > 0)
        # Weighted fraction
        self.age_group_size = np.bincount(self.age_group[born.uids],
                                          weights=np.ones(len(born.uids)) / len(born.uids))
        return

    def get_contacts(self, born, n_contacts):
        """
        Example logic: create edges among "born" agents.
        We'll build an upper-triangle array of pairs (idx1, idx2) and choose edges
        with probability based on the cross-age-group matrix.
        """
        available_uids = born.uids
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted by fraction of each group in this sim
        # age_mix_matrix_probs is from (matrix) / sum(matrix for row).
        # We multiply by the local group fractions to scale further
        group_probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        # Probability for edges
        p1_groups = self.age_group[available_uids[idx1]]
        p2_groups = self.age_group[available_uids[idx2]]
        edge_probs = group_probs[p1_groups, p2_groups]

        connected = np.random.rand(len(edge_probs)) <= edge_probs

        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Actually create the edges. If you want dynamic edges each day, do so in step().
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # We have "contact_rate_num_by_ag_gr" for each age group
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        born_age_group = self.age_group[born.uids]
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Dynamic step each integration step. Remove old edges, re-check groups, re-add edges, etc.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE on either the ages or the age groups of p1 and p2.
        """
        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[MIN_AGE:MAX_AGE, MIN_AGE:MAX_AGE]
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        # KDE
        xy_values = np.vstack([p1a, p2a])
        coords = np.vstack([X.ravel(), Y.ravel()])
        kernel = spst.gaussian_kde(xy_values)
        kde = kernel(coords).reshape(X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the resulting 2D KDE from ages or groups. This is just an example.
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

        kde = self.estimate_age_mixing_density(to_plot=to_plot)
        fig, ax = plt.subplots(figsize=(10, 7))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                           extent=[xmin, xmax, ymin, ymax],
                           vmin=vmin, vmax=vmax)
        else:
            # age group or bins
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'], rotation=30)
            plt.yticks(np.arange(self.num_age_groups),
                       self.pars.age_mixing['age_group'][::-1], rotation=30)

        cb = plt.colorbar(im)
        plt.suptitle('Community Network age mixing density (single time step)')
        ax.set_xlabel('Age or age group of p1')
        ax.set_ylabel('Age or age group of p2')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP] Example micro-structured connectivity assuming "households" exist.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)

        # Example parameters
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20  # average "household" duration in years
        )
        self.update_pars(pars, **kwargs)

        # Use a dedicated distribution for random draws
        self.dist = ss.Dist(distname='HouseholdNet')
        return

    def init_post(self):
        """
        Called after sim is linked, create initial pairs if needed.
        """
        super().init_post()
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        For each person, replicate person_id "n_contacts" times, building a list
        of "half-edges" to be randomly matched with others.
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
        Return arrays p1 and p2, shuffling the "source" array to yield pairs.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # For reproducible CRN usage, force a jump here
        return source, target

    def step(self):
        """
        Called each integration step. If households are meant to be stable, you might
        skip re-adding pairs. Here, we remove existing edges and re-add, for demonstration.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        For demonstration, treat "household" connections as random. In practice,
        you'd define your household logic here (size distribution, membership, etc.).
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            # Just a constant
            number_of_contacts = np.full(len(born), self.pars.n_contacts, dtype=ss_int_)

        # For one-way edges, half the desired total
        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, number_of_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    ###########################################################################
    # Example methods showing how one might define actual households          #
    ###########################################################################

    def make_households(self):
        """
        Placeholder for logic to create household membership based on location,
        distribution of household sizes, etc.
        """
        pass

    def init_location_hh_data(self):
        """
        Possibly load or set location-based household data, e.g. from a CSV or from
        a local dictionary, to help define household size distributions, etc.
        """
        pass

    def get_households(self):
        """
        Example logic for building a certain number of households. In practice, a
        more sophisticated method might be needed.
        """
        requested_n_agents = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = get_household_size_distribution(self.pars.location)
        else:
            # A default distribution
            hhs_dist = np.array([[1, 30], [2, 25], [3, 20], [4, 15], [5, 10]], dtype=float)

        # Convert from percentages to fraction
        hhs_dist[:, 1] /= 100.0
        # Weighted choice on household sizes
        sizes   = hhs_dist[:, 0]
        probs   = hhs_dist[:, 1]
        # Approx average HH size
        avg_hh_size = np.sum(sizes * probs)
        n_households         = int(np.round(requested_n_agents / avg_hh_size))
        n_households_by_size = np.round(n_households * probs).astype(ss_int_)
        # Could refine if there's mismatch in total

        return n_households_by_size

    def select_household_heads(self, n_hh_by_size):
        """
        An example of how you might choose which agent becomes a household head.
        """
        if self.pars.location is not None:
            hh_head_age_dist = get_household_head_age_distribution(self.pars.location)
        else:
            # fallback
            hh_head_age_dist = np.column_stack([np.arange(0, 101), np.ones(101)])
            hh_head_age_dist[:, 1] /= hh_head_age_dist[:, 1].sum()

        # total # of households to fill
        n_households = n_hh_by_size.sum()

        # Suppose we create a probability array based on the agent's age
        ages = self.sim.people.age
        raw_probs = np.zeros_like(ages, dtype=float)

        # For demonstration, uniform across all living agents
        alive_inds = self.sim.people.alive.uids
        raw_probs[alive_inds] = 1.0
        raw_probs /= raw_probs.sum()

        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=raw_probs)
        return head_uids


def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Example function that might adjust the distribution of households if there's a mismatch.
    Kept for demonstration; not used above.
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Another demonstration function for combining distributions. Not used above.
    """
    import pandas as pd

    # Convert to fractions
    n_households = np.sum(nhh_by_hs)
    hh_props = nhh_by_hs / n_households
    # Then outer product with distribution of head ages
    df = pd.DataFrame(
        np.outer(hh_props, hh_head_age_dist[:, 1]) * n_households,
        index=hh_props.index if hasattr(hh_props, 'index') else None,
        columns=hh_head_age_dist[:, 0] if hh_head_age_dist.ndim == 2 else None
    )
    return df 