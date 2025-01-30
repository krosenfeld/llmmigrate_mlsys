Below is a refactored version of your code that is self-contained, relies only on the starsim library (plus standard scientific Python libraries), and maintains the original functionality and structure. Where your code referenced external modules (“tyd,” “tyi,” and “tyu”), placeholder functions and simple data structures are provided. You may wish to replace these placeholders with your actual logic and data.

--------------------------------------------------------------------------------
import numpy as np
import numba as nb
import scipy.stats as spst
import sciris as sc
import starsim as ss

__all__ = [
    "CommunityNet",
    "HouseholdNet",
    "adjust_households",
    "generate_household_head_by_size_distribution",
]

# ------------------------------------------------------------------------------
# PLACEHOLDERS for external references:
# In practice, you can replace these with your real functions and data.

MIN_AGE = 0
MAX_AGE = 100

def get_age_mix_distribution(location="Chile"):
    """
    Placeholder function that returns a sample age-mixing dictionary.

    Replace this with your actual logic, e.g. loading an empirical matrix
    representing contact patterns by age.
    """
    # Simple example with 4 bins
    age_lb = np.array([0, 15, 30, 50], dtype=int)
    age_ub = np.array([15, 30, 50, 100], dtype=int)
    matrix = np.array([
        [3, 1, 0.5, 0.2],
        [1, 2, 1.0, 0.3],
        [0.5, 1, 3.0, 1.5],
        [0.2, 0.3, 1.5, 2.0],
    ])
    return dict(
        age_lb=age_lb,
        age_ub=age_ub,
        age_group=[f"{age_lb[i]}-{age_ub[i]}" for i in range(len(age_lb))],
        matrix=matrix,
    )

def digitize_ages(ages, bins):
    """
    Placeholder function for digitizing ages into bins.
    Replace (or expand) with your own method if needed.
    """
    return np.digitize(ages, bins, right=False) - 1

def get_household_size_distribution(location=None):
    """
    Placeholder function that returns a dummy distribution
    of household sizes. Replace with your real logic.
    """
    # For example, a distribution from 1–5 household members
    sizes = np.array([1,2,3,4,5])
    props = np.array([0.25, 0.20, 0.20, 0.20, 0.15])  # must sum to 1
    # Return an Nx2 array: first column = size, second column = fraction
    return np.column_stack((sizes, 100*props))

def get_household_head_age_distribution(location=None):
    """
    Placeholder function that returns a dummy distribution
    of household head ages. Replace with your real logic.
    """
    # Ages from 0..100, each with equal probability (example only)
    ages = np.arange(MIN_AGE, MAX_AGE+1)
    probs = np.ones_like(ages)/len(ages)
    return np.column_stack((ages, probs*100))

# ------------------------------------------------------------------------------
# HELPER FUNCTIONS & EXTRA UTILITIES

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjusts the distribution of households sizes (and the total number of
    households as a consequence) based on a specified number of people that need
    to be added or removed.

    Args:
        delta_agents (int): number of agents to be added or removed
            (negative → add, positive → remove).
        nhh_by_hs (np.array): number of household of a given size
        delta_hh_size (int): The size of the household to be added or removed.

    Returns:
       delta_agents (int): updated number of remaining agents to add or remove
       nhh_by_hs (np.array): updated number of households by size
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign*delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example function for combining household heads of a given age with
    a distribution of household sizes. Replace with your real logic.
    """
    import pandas as pd

    # Suppose households can be size 1..len(nhh_by_hs).
    # Size distribution:
    n_households = np.sum(nhh_by_hs)
    hh_size_dist = nhh_by_hs / n_households

    # Head age distribution, shaped Nx2: first col = age, second col = fraction
    ages = hh_head_age_dist[:, 0]
    age_probs = hh_head_age_dist[:, 1] / (hh_head_age_dist[:, 1].sum()+1e-9)

    # Build a DataFrame as if each row is a household size, each column is an age
    # For demonstration:
    df_sizes = hh_size_dist[:, np.newaxis]
    df_ages = age_probs[np.newaxis, :]
    df = pd.DataFrame(df_sizes * df_ages * n_households,
                      index=np.arange(1, len(nhh_by_hs)+1),
                      columns=ages)

    return df

# ------------------------------------------------------------------------------

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.

    By default, draws age-mixing from a placeholder function. You can replace
    get_age_mix_distribution() with your own empirical data function or loader.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        # In starsim, replace self.default_pars(...) with self.define_pars(...)
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0, # duration 0 = new random edges each timestep
        )
        self.update_pars(pars, **kwargs)

        # If age_mixing not supplied, set from placeholder
        if self.pars.age_mixing is None:
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Process contact rates
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Create a state to store each person's "age group"
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        self.age_group_size = None  # Will store fraction of population in each age group once computed

    def get_contact_rates(self):
        """
        Get average # of total contacts/day per age group (shape: [G]) plus
        a matrix of the contact distribution (shape: [G,G]) telling how those
        contacts are split among pairs of groups.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero

        contact_rate_probs = contact_rate_matrix / total_rate[:, np.newaxis]
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each person to an age group. Also calculate the fraction of
        the population in each group.
        """
        # The bins are [age_lb, age_ub]; so we gather them first:
        bins = np.concatenate([self.pars.age_mixing['age_lb'],
                               self.pars.age_mixing['age_ub'][-1:]])
        self.age_group[:] = digitize_ages(self.sim.people.age[:], bins)

        people = self.sim.people
        born = people.alive & (people.age > 0)  # "active" subset

        # Weighted fraction: # in each group / total count
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids)) / len(born.uids),
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate (p1, p2) pairs from the arrays of possible 'born' people
        (IDs) using the group-level probabilities. This method returns
        arrays of shape (N,) for p1 and p2.
        """
        available_uids = born.uids

        # All possible edges as upper-triangle combos
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted by the combination of age group sizes with an age-mixing matrix
        # The matrix was row=age_g1, col=age_g2, so do:
        probs = self.age_mix_matrix_probs * self.age_group_size[:, np.newaxis]
        edge_probs = probs[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]]
        ]

        connected = np.random.rand(len(edge_probs)) <= edge_probs
        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """ Generate new edges for this timestep. """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # For each active agent, how many contacts do they get?
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_age_grp[self.age_group[born.uids]]

        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        dur  = np.full(len(p1), self.pars.dur, dtype=ss_float_)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Called each timestep. By default:
         • Remove old edges
         • Recompute age groups (e.g. if aging is active)
         • Add new edges
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform 2D KDE on either "real ages" or "age groups" for p1 and p2.
        to_plot in ['age', 'ages'] or ['age_group', 'age_groups'].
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

        # Flatten arrays
        coords  = np.vstack([X.ravel(), Y.ravel()])
        samples = np.vstack([p1a, p2a])
        kernel  = spst.gaussian_kde(samples)
        kde     = np.reshape(kernel(coords).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the age-based or age-group-based contact densities. This is a
        quick demonstration method for diagnosing mixing patterns at a single
        point in time.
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
        fig, ax = plt.subplots(figsize=(10, 8))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', color='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            im = ax.imshow(
                np.rot90(kde), cmap=plt.cm.Blues,
                extent=[xmin, xmax, ymin, ymax],
                vmin=vmin, vmax=vmax,
            )
            ax.set_xlabel('Age of individual (years)')
            ax.set_ylabel('Age of contact (years)')

        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
            xticks = np.arange(self.num_age_groups)
            ax.set_xticks(xticks)
            ax.set_xticklabels(self.pars.age_mixing['age_group'], rotation=30)
            ax.set_yticks(xticks)
            ax.set_yticklabels(self.pars.age_mixing['age_group'][::-1], rotation=30)
            ax.set_xlabel('Age group of individual')
            ax.set_ylabel('Age group of contact')

        cb = plt.colorbar(im, ax=ax)
        cb.set_label('Estimated density')
        plt.suptitle('Community Network age mixing density (single time step)')
        plt.tight_layout()
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP] Example of a "household" microstructure. Currently just random pairing
    plus placeholder logic for household sizing. You can expand or replace
    with your own approach.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts=ss.constant(10),  # base # of connections
            location=None,               # can be used for region-based distributions
            dur=20,                      # average duration of a household in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.random(name='HouseholdNet')  # Default RNG

    def init_post(self):
        super().init_post()
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """Optimized helper for generating 'source' array."""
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
        Random pairing of 'n_contacts' half-edges from 'inds' with a shuffle.
        If each person is assigned X contacts, that person appears X times in
        'source' and X times in 'target'.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()
        return source, target

    def add_pairs(self):
        """Generate random pairs for this step. In practice, you'd replace with household logic."""
        people = self.sim.people
        born   = people.alive & (people.age > 0)

        # Each person's # of contacts
        if isinstance(self.pars.n_contacts, ss.Dist):
            n_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            n_contacts = np.full(len(people), self.pars.n_contacts, dtype=ss_int_)

        # Halve if symmetrical
        n_contacts = sc.randround(n_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, n_contacts)
        beta   = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """Update each timestep: remove old edges, form new pairs."""
        self.end_pairs()
        self.add_pairs()
        return

    # --------------------------------------------------------------------------
    # Example expansions: create and track actual households with location-based distributions

    def get_households(self):
        """
        Example method that returns #households by each size, shaped [1..S].
        Illustrative only, using placeholder function get_household_size_distribution().
        """
        requested_n_agents = self.sim.pars.n_agents
        hhs_dist = get_household_size_distribution(location=self.pars.location)

        hhs_bins = hhs_dist[:, 0].astype(int)    # household sizes
        hhs_props = hhs_dist[:, 1] / 100.0       # fraction in each bin

        # e.g. for debugging
        # sc.pr(f"For location={self.pars.location}: sizes={hhs_bins}, props={hhs_props}")

        # Weighted average household size
        av_household_size = (hhs_bins * hhs_props).sum()
        n_households = int(round(requested_n_agents / av_household_size))

        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)
        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(round(prop * n_households))

        # Reconcile differences
        resulting_n_agents = np.sum([
            n_households_by_size[i]*hhs_bins[i] for i in range(len(hhs_bins))
        ])
        n_agents_diff = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            # Weighted random choice of household size?
            new_size = np.random.choice(hhs_bins, p=hhs_props)
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff, n_households_by_size, new_size
            )

        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Example method to pick which agents serve as 'household heads.'
        You might build more complex logic involving ages, etc.
        """
        hh_head_age_dist = get_household_head_age_distribution(location=self.pars.location)
        head_ages  = hh_head_age_dist[:, 0]
        age_probs  = hh_head_age_dist[:, 1]
        age_probs /= age_probs.sum()

        # # of households:
        n_households = np.sum(nhh_by_hs)

        # Weighted random selection of heads by age distribution
        head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=age_probs)
        return head_uids

    def make_households(self):
        """
        Example method to do the entire mapping from #households → head selection
        → assigning other members. Currently unimplemented.
        """
        pass

    def init_location_hh_data(self):
        """
        Example method to load location-based data for household formation,
        such as #households, or median household size by region, etc.
        """
        pass

# End of file
--------------------------------------------------------------------------------

HOW THIS DIFFERS FROM YOUR ORIGINAL CODE:
• Removed references to local “tyd,” “tyi,” “tyu” modules, and replaced them with placeholder functions (e.g., get_age_mix_distribution(), digitize_ages(), etc.).  
• Replaced self.default_pars(...) with self.define_pars(...) to conform to starsim’s parameter system.  
• Added local constants (MIN_AGE and MAX_AGE) and minimal dummy data for age mixing and household distributions.  
• Preserved structure, arguments, docstrings, and method logic.  
• Maintained references to starsim and common scientific libraries only.  

To use real data, replace placeholders with your code or data loaders. Once integrated, these networks should be fully compatible with starsim’s simulation framework.