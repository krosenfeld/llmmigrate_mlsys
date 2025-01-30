# community_networks.py
"""
Define custom network classes for starsim, e.g., an age-assortative "CommunityNet" and a
"HouseholdNet" example. Placeholders for missing references (e.g., age mixing matrix) are
included and should be replaced with real data or logic in your own code.
"""

import numpy as np
import numba as nb
import scipy.stats as spst
import sciris as sc
import starsim as ss

# For convenience, keep local references to these data types:
ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet", "adjust_households", "generate_household_head_by_size_distribution"]


##############################################################################
# Placeholders for user-supplied data or logic
##############################################################################

MIN_AGE = 0   # Example "minimum" age
MAX_AGE = 100 # Example "maximum" age

def get_age_mix_distribution(location: str):
    """
    Placeholder function returning a sample dictionary structure for age mixing
    distributions. Replace with your real data, e.g. from a file or an ingestion function.
    """
    # For instance, suppose there are 5 age bins
    # matrix: a 5x5 contact matrix
    # age_lb: lower bound for each of the 5 bins
    # age_ub: upper bound for each of the 5 bins
    # age_group: label for each bin
    return {
        'matrix': np.array([
            [2, 1, 0, 0, 0],
            [1, 3, 1, 0, 0],
            [0, 1, 3, 1, 0],
            [0, 0, 1, 3, 1],
            [0, 0, 0, 1, 2],
        ], dtype=float),
        'age_lb': np.array([0, 15, 30, 50, 65]),
        'age_ub': np.array([15, 30, 50, 65, 99]),
        'age_group': ['[0,15)', '[15,30)', '[30,50)', '[50,65)', '[65,∞)'],
    }

def get_household_size_distribution(location: str):
    """
    Placeholder for a function returning household size data, e.g. a two-column array with
    [ [size1, proportion1], [size2, proportion2], ... ] or similar.
    """
    # Example: 1- to 5-person households
    # Return array in the shape (n,2) with sizes and percentages
    return np.array([
        [1, 25],
        [2, 25],
        [3, 20],
        [4, 20],
        [5, 10],
    ], dtype=float)

def get_household_head_age_distribution(location: str):
    """
    Placeholder function returning distribution over household head ages.
    """
    # Example with all ages from 0..99 uniform; a real version would have real data
    ages = np.arange(MIN_AGE, MAX_AGE+1)
    probs = np.ones(ages.size)/ages.size
    dist = np.column_stack([ages, probs])
    return dist

def digitize_ages(ages: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """
    Wrapper around np.digitize to assign each age into an index of "bins".
    Example:
        bins = [0, 15, 30, 50, 65, 99]
        out = digitize_ages(people.age, bins)
    """
    return np.digitize(ages, bins, right=False) - 1  # -1 => 0-based indices

##############################################################################
# Utility functions
##############################################################################

def adjust_households(delta_agents, nhh_by_size, delta_hh_size):
    """
    Adjust household size distribution to accommodate a delta in population.

    Args:
        delta_agents (int): if negative, people must be added; if positive, removed
        nhh_by_size (np.array): number of households of a given size
        delta_hh_size (int): the household size added or removed

    Returns:
       (delta_agents, nhh_by_size).
    """
    sign = -np.sign(delta_agents)
    delta_agents = delta_agents + sign*delta_hh_size
    nhh_by_size[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_size


def generate_household_head_by_size_distribution(nhh_by_size, hh_head_age_dist):
    """
    Example function that could combine household size data with the distribution of
    household head ages, returning some structured result. A placeholder only.
    """
    import pandas as pd
    n_households = np.sum(nhh_by_size)
    hh_size_probs = nhh_by_size / n_households

    # Suppose "hh_head_age_dist" has shape (N,2), with columns age and probability
    # We'll do a naive outer product between household-size probabilities and
    # household-head age probabilities, then rescale:
    ages    = hh_head_age_dist[:, 0]
    ageprob = hh_head_age_dist[:, 1]
    df = pd.DataFrame(
        np.outer(hh_size_probs, ageprob) * n_households,
        columns=ages,
        index=np.arange(1, len(hh_size_probs)+1)
    )

    return df


##############################################################################
# Networks
##############################################################################

class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    The "age_mixing" parameter should be a dictionary containing:
    - "matrix": (n_agebins x n_agebins) daily contact matrix
    - "age_lb": array of lower bounds
    - "age_ub": array of upper bounds
    - "age_group": labels or similar

    Example usage:
        net = CommunityNet(pars={
            'location': 'Chile',
            'dur': 0,
            'age_mixing': get_age_mix_distribution('Chile'),
        })
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0 # Duration=0 => new random edges formed each step
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Build local references
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define states
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        self.age_group_size = None  # Fraction of population in each age group

    def get_contact_rates(self):
        """
        Return (contact_rate_num, contact_rate_probs):
        - contact_rate_num: integer daily contact rate per age group (shape: n_age_groups)
        - contact_rate_probs: contact rates by group normalized to a probability (n_age_groups x n_age_groups)
        """
        matrix = self.pars.age_mixing['matrix']  # daily contact matrix
        total_rate = matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = matrix / total_rate.reshape(-1, 1)

        # Summation across each row => total contact rate (float), then round
        contact_rate_num = sc.randround(matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """ Called before the simulation and people object are fully initialized. """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """ Called after the people are fully initialized, typically at sim init. """
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each person an index (0..num_age_groups-1) based on their age, and
        compute the fraction of people who are in each group.
        """
        self.age_group[:] = digitize_ages(
            self.sim.people.age[:],
            np.concatenate([
                self.pars.age_mixing['age_lb'],
                self.pars.age_mixing['age_ub'][-1:]
            ])
        )
        # Evaluate fraction of entire population
        people = self.sim.people
        born = people.alive & (people.age > 0)
        # Weighted fraction: group[i] = # in group i / total
        self.age_group_size = np.bincount(
            self.age_group[born.uids],
            weights=np.ones(len(born.uids))*1./len(born.uids)
        )
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate edges based on precomputed age-group mixing probabilities. This
        example uses a full pairwise approach, i.e. check each pair (i,j) to see if
        they become connected, weighted by the matrix.
        """
        available_uids = born.uids
        # Indices for upper triangle
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)
        # Weighted matrix: age_mix_matrix_probs * fraction of members in each group
        # => age-specific adjacency probabilities
        # For demonstration, we reweight the row's probabilities by group size.
        # Here, a simpler approach is used:
        prob_mat = self.age_mix_matrix_probs * self.age_group_size.reshape(-1,1)

        edge_probs = prob_mat[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]]
        ]
        connected = np.random.rand(len(edge_probs)) <= edge_probs
        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """ Actually add the edges to the network data structure. """
        people = self.sim.people
        born   = people.alive & (people.age > 0)

        # Map "born" uids to each person's age group, then each group uses contact_rate_num
        born_age_group = self.age_group[born.uids]
        n_contacts_by_grp = sc.randround(self.contact_rate_num_by_ag_gr) # e.g. [2,3,3,2,1,...]
        n_contacts = n_contacts_by_grp[born_age_group]  # per-person daily contacts

        p1, p2 = self.get_contacts(born, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """ If you want new random edges each step, remove old edges and make new ones. """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Example: perform a 2D KDE for the (p1, p2) distribution, based on ages or age groups.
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

        positions = np.vstack([X.ravel(), Y.ravel()])
        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde = np.reshape(kernel(positions).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the 2D density (age or age group) for the (p1,p2) edges. Demo only.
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
        fig, ax = plt.subplots(figsize=(8, 6))
        # Basic range, etc.:
        vmin, vmax = 0.0, 0.5
        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', alpha=0.1, color='dodgerblue', markersize=1)
            x_min, x_max = p1a.min(), p1a.max()
            y_min, y_max = p2a.min(), p2a.max()
            im = ax.imshow(
                np.rot90(kde),
                cmap=plt.cm.Blues,
                extent=[x_min, x_max, y_min, y_max],
                vmin=vmin, vmax=vmax
            )
        else:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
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
        plt.colorbar(im, ax=ax)
        ax.set_title('CommunityNet age mixing density (demo)')
        ax.set_xlabel('Person 1 age bin')
        ax.set_ylabel('Person 2 age bin')
        fig.tight_layout()
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    Example of a microstructured connectivity between agents, e.g. by forming
    households. Very incomplete placeholder.  
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20,  # average household 'duration' in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')  # Basic distribution
        return

    def init_post(self):
        """ Called after the People object is created; create initial pairs. """
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """ Helper function to replicate each person's ID 'n_contact' times. """
        total_number_of_half_edges = np.sum(n_contacts)
        count = 0
        src = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        for i, pid in enumerate(inds):
            n = n_contacts[i]
            src[count : count + n] = pid
            count += n
        return src

    def get_contacts(self, inds, n_contacts):
        """
        For demonstration: each person i has 'n_contacts[i]' half-edges. 
        Shuffle and pair them up.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        self.dist.jump()  # Advance the RNG to avoid reuse
        return source, target

    def update(self):
        """ Example for how to re-form households at each step. """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """ Actually form the edges. """
        ppl = self.sim.people
        alive = ppl.alive & (ppl.age > 0)
        if isinstance(self.pars.n_contacts, ss.Dist):
            n_contacts = self.pars.n_contacts.rvs(alive.uids)
        else:
            n_contacts = np.full(len(alive.uids), self.pars.n_contacts)

        # Convert to half-edges
        half_edges = sc.randround(n_contacts / 2).astype(ss_int_)
        p1, p2 = self.get_contacts(alive.uids, half_edges)
        beta = np.ones(len(p1), dtype=ss_float_)
        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    # Example stubs for household logic
    def make_households(self):
        pass

    def init_location_hh_data(self):
        pass

    def get_households(self):
        """
        Example function to build or assign households from a size distribution.
        """
        requested_n_agents = self.sim.pars.n_agents
        # fetch distribution
        data = get_household_size_distribution(self.pars.location)

        # Suppose data is shape Nx2: [ [size1, percent1], [size2, percent2], ...]
        sizes = data[:, 0].astype(int)
        props = data[:, 1]/100.0
        # Weighted average household size
        weighted_size = np.sum(sizes * props)
        n_households = int(round(requested_n_agents / weighted_size))

        # For demonstration, build integer distribution
        n_households_by_size = np.zeros(len(sizes), dtype=ss_int_)
        for i, pval in enumerate(props):
            n_households_by_size[i] = int(round(n_households * pval))

        # Check if it matches the requested population
        resulting_n_agents = int(np.sum(n_households_by_size * sizes))
        diff = resulting_n_agents - requested_n_agents

        # Adjust as needed
        while diff != 0:
            # sample a new household size as needed
            next_size = sc.choice(sizes)
            diff, n_households_by_size = adjust_households(diff, n_households_by_size, next_size)

        return n_households_by_size

    def select_household_heads(self, hh_by_size):
        """
        E.g., pick certain people to be "household heads" from the population
        using an age-based approach. This function is purely demonstrational.
        """
        if self.pars.location is not None:
            hh_head_age_dist = get_household_head_age_distribution(self.pars.location)
        else:
            hh_head_age_dist = get_household_head_age_distribution("Nowhere")

        # Suppose total households is the sum
        n_households = np.sum(hh_by_size)
        # Probability of each individual's age => pick N many
        ppl = self.sim.people
        ages = ppl.age
        # This is simplistic
        probs = np.ones(len(ages), dtype=float)/float(len(ages))
        head_uids = np.random.choice(ppl.uids.to_numpy(), size=n_households, replace=False, p=probs)
        return head_uids