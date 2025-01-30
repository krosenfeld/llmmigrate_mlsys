# community.py

import numpy as np
import numba as nb
import scipy.stats as spst
import sciris as sc
import starsim as ss

ss_float_ = ss.dtypes.float
ss_int_   = ss.dtypes.int

__all__ = ["CommunityNet", "HouseholdNet", "adjust_households", "generate_household_head_by_size_distribution"]

# ---------------------------------------------------------------------------
# Placeholder constants & functions
# ---------------------------------------------------------------------------

MIN_AGE = 0
MAX_AGE = 100

def get_age_mix_distribution(location):
    """
    Placeholder function to represent fetching an age-mixing distribution 
    by location. Must return a dictionary with keys:
       'age_lb', 'age_ub', 'age_group', 'matrix'.
    
    Example:
        return {
            'age_lb': np.array([0, 5, 15, 30, 50]),
            'age_ub': np.array([5, 15, 30, 50, 120]),
            'age_group': np.array(['0-4','5-14','15-29','30-49','50+']),
            'matrix': np.array([
                [3.0, 1.0, 0.5,  0.2, 0.1],
                [1.0, 2.5, 0.75, 0.3, 0.2],
                [0.5, 0.75, 1.5, 0.8, 0.3],
                [0.2, 0.3,  0.8,  2.5, 0.9],
                [0.1, 0.2,  0.3,  0.9, 1.7],
            ]),
        }
    """
    # For a real implementation, replace this placeholder with actual data ingestion.
    # This is a simple fallback example for demonstration.
    return {
        'age_lb': np.array([0, 5, 15, 30, 50]),
        'age_ub': np.array([5, 15, 30, 50, 120]),
        'age_group': np.array(['0-4','5-14','15-29','30-49','50+']),
        'matrix': np.array([
            [3.0, 1.0, 0.5,  0.2, 0.1],
            [1.0, 2.5, 0.75, 0.3, 0.2],
            [0.5, 0.75, 1.5, 0.8, 0.3],
            [0.2, 0.3,  0.8,  2.5, 0.9],
            [0.1, 0.2,  0.3,  0.9, 1.7],
        ]),
    }


def digitize_ages(ages, bins):
    """
    Replace external 'digitize_ages' with standard np.digitize usage.
    
    Using right=False means bin edges define intervals [bins[i-1], bins[i]).
    """
    # np.digitize returns indices in [1..len(bins)], so subtract 1 to start from 0
    return np.digitize(ages, bins, right=False) - 1


def get_household_size_distribution(location):
    """
    Placeholder function to return a typical household size distribution.
    The real version would be data-specific for each location.
    Must return an array shaped (N, 2): [household_size, percentage].
    """
    # Example dummy data for demonstration
    hhs_sizes   = np.array([1, 2, 3, 4, 5])
    hhs_percent = np.array([25, 30, 20, 15, 10], dtype=np.float64)  # sums to 100
    return np.column_stack((hhs_sizes, hhs_percent))


def get_household_head_age_distribution(location):
    """
    Placeholder function for distributing household-head ages by location.
    Must return an array shaped (N, 2): [age, pdf_value].
    """
    # Example: uniform distribution from 20..60
    ages = np.arange(20, 61)
    pdf  = np.full_like(ages, 1.0 / len(ages), dtype=np.float64)
    return np.column_stack((ages, pdf))


# ---------------------------------------------------------------------------
# Main Classes
# ---------------------------------------------------------------------------

class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing = None,
            location   = 'Chile',
            dur        = 0  # Duration=0 => new random edges are formed each timestep
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            # Use placeholder function
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Build contact rates from the age-mixing data
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define an integer state for storing each agent's age group
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group')
        )
        # Store the fraction of each age group among active/ born agents
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Return:
            - A 1D array: average number of daily contacts for each age group
            - A 2D array: the probability each age group has contact with another
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # daily contact rates
        # Convert daily contact counts to row-wise proportions
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Round to integer daily contact totals
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """ Called before the sim, e.g., store references or do data validation """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """ Called after sim initialization, e.g., set states or create initial edges """
        super().init_post()
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Assign each person an age group, store fraction of each group among 
        all active people.
        """
        self.age_group[:] = digitize_ages(
            self.sim.people.age[:] ,
            np.concatenate(
                [self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]]
            )
        )
        # Calculate proportion by age group among living, non-zero-aged agents
        ppl   = self.sim.people
        born  = ppl.alive & (ppl.age > 0)
        total = len(born.uids)
        if total>0:
            self.age_group_size = np.bincount(
                self.age_group[born.uids],
                weights=np.ones(total)/float(total)
            )
        else:
            # If no one meets the criterion, just store zeros
            self.age_group_size = np.zeros(self.num_age_groups, dtype=ss_float_)
        return

    def get_contacts(self, born, n_contacts):
        """
        Generate contact edges based on the age mixing matrix.
        Returns: (source, target) arrays.
        """
        # For convenience, define local references
        available_uids = born.uids
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted age-group probabilities by local population structure
        # i.e. if there's an underrepresented group, scale it.
        # This is approximate, demonstrates how you could combine usage.
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        # Probability of pair (idx1[i], idx2[i]) connecting
        edge_probs = probs[
            self.age_group[available_uids[idx1]],
            self.age_group[available_uids[idx2]]
        ]
        connected = np.random.random(len(edge_probs)) <= edge_probs

        # Return the final connected pairs
        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Generate contacts for each active agent, using the age-based contact distribution.
        """
        ppl  = self.sim.people
        born = ppl.alive & (ppl.age > 0)

        # For each age group, how many total daily contacts are typical?
        # Then, for each agent in that group, assign that # of contacts
        born_age_group = self.age_group[born.uids]
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr)
        n_contacts = n_contacts_by_age_grp[born_age_group]

        p1, p2 = self.get_contacts(born, n_contacts)

        beta = np.ones(len(p1), dtype=ss_float_)
        dur  = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        """
        Called each simulation step to remove old edges and create new ones.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE on either 'age' or 'age_group' for p1 and p2
        """
        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
            # Tools to define the grid on [MIN_AGE..MAX_AGE]
            X, Y = np.mgrid[MIN_AGE:MAX_AGE, MIN_AGE:MAX_AGE]

        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        ages   = np.vstack([X.ravel(), Y.ravel()])
        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde    = np.reshape(kernel(ages).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot the 2D age/ age-group connection density for the 
        current adjacency in self.edges.
        """
        import matplotlib.pyplot as plt

        if to_plot is None:
            to_plot = 'age_group'

        if to_plot in ['age','ages']:
            p1a = self.sim.people.age[self.edges.p1]
            p2a = self.sim.people.age[self.edges.p2]
        elif to_plot in ['age_group','age_groups','age_bins']:
            p1a = self.age_group[self.edges.p1]
            p2a = self.age_group[self.edges.p2]
        else:
            raise ValueError(f"Unknown option to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot)

        fig, ax = plt.subplots(figsize=(10,6))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age','ages']:
            ax.plot(p1a, p2a, '.', 
                    markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            # Convert K to an image:
            im = ax.imshow(np.rot90(kde), cmap='Blues', 
                           extent=[xmin, xmax, ymin, ymax], 
                           vmin=vmin, vmax=vmax)

        else:
            # age_group or bins
            im = ax.imshow(np.rot90(kde), cmap='Blues', vmin=vmin, vmax=vmax)
            plt.xticks(np.arange(self.num_age_groups), 
                       self.pars.age_mixing['age_group'], rotation=30)
            plt.yticks(np.arange(self.num_age_groups), 
                       self.pars.age_mixing['age_group'][::-1], rotation=30)

        cb = fig.colorbar(im, ax=ax)
        cb.set_label('Density')
        ax.set_title('Community Network age-mixing density')
        ax.set_xlabel('Age/ age-group of source')
        ax.set_ylabel('Age/ age-group of contact')
        plt.tight_layout()
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    Microstructured connectivity between agents. 
    Households can evolve or merge if a member dies (WIP).
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict)
        # Default parameters
        self.define_pars(
            n_contacts = ss.constant(10),
            location   = None,
            dur        = 20  # e.g. average household duration in years
        )
        self.update_pars(pars, **kwargs)
        self.dist = ss.Dist(distname='HouseholdNet')  # Default RNG
        return

    def init_post(self):
        """ Add pairs once People are initialized """
        super().init_post()
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """ 
        Low-level helper function for generating half-edges. 
        """
        total_number_of_half_edges = np.sum(n_contacts)
        count   = 0
        source  = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        for i, person_id in enumerate(inds):
            n = n_contacts[i]
            source[count: count + n] = person_id
            count += n
        return source

    def get_contacts(self, inds, n_contacts):
        """
        Generate random contacts among agents.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        # Manually jump the RNG state to ensure no overlap with other calls
        self.dist.jump()
        return source, target

    def step(self):
        """ 
        Called each simulation step: remove old edges, add new ones. 
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """ 
        Generate new random contacts to represent micro-level household connections. 
        """
        ppl  = self.sim.people
        born = ppl.alive & (ppl.age > 0)

        if isinstance(self.pars.n_contacts, ss.Dist):
            number_of_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            number_of_contacts = np.full(len(born.uids), self.pars.n_contacts)

        # Convert to half-edges 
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
        """
        [WIP] Outline for "formal" household creation logic. 
        For future expansions to the HouseholdNet logic.
        """
        pass

    def init_location_hh_data(self):
        """
        (Placeholder) Could store or set up data for the selected location's
        household structure, if needed.
        """
        pass

    def get_households(self):
        """
        Given a population size n_agents, use a household size distribution to 
        partition the population into households of various sizes. 
        """
        requested_n_agents   = self.sim.pars.n_agents
        if self.pars.location is not None:
            hhs_dist = get_household_size_distribution(self.pars.location)
        else:
            hhs_dist = get_household_size_distribution('default')

        hhs_bins    = hhs_dist[:, 0]  # e.g. [1,2,3,4,5] as possible sizes
        hhs_props   = hhs_dist[:, 1] / 100.0
        # Weighted choice
        # For demonstration, we'll just do a basic approach
        av_household_size = np.sum(hhs_bins * hhs_bins)
        n_households      = np.round(requested_n_agents / float(av_household_size))
        n_households      = max(n_households, 1)  # Avoid zero
        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)

        # Approximate each bin
        for idx, prop in enumerate(hhs_props):
            n_households_by_size[idx] = int(prop * n_households)

        # Compute how many agents that implies
        resulting_n_agents = np.sum([n_households_by_size[s - 1] * s for s in hhs_bins], dtype=int)
        n_agents_diff      = resulting_n_agents - requested_n_agents

        while n_agents_diff != 0:
            new_household_size = ss.choice(a=hhs_bins, p=hhs_props)(1)
            # Adjust distribution to fix the difference
            n_agents_diff, n_households_by_size = adjust_households(
                n_agents_diff, n_households_by_size, new_household_size
            )
        return n_households_by_size

    def select_household_heads(self, nhh_by_hs):
        """
        Choose which agents are household heads among the population, 
        matching the distribution by age if available.
        """
        if self.pars.location is not None:
            hh_head_age_dist = get_household_head_age_distribution(self.pars.location)
        else:
            hh_head_age_dist = get_household_head_age_distribution('default')

        # Probability of each age being the head
        head_age_probs = hh_head_age_dist[:, 1]
        head_age_probs /= head_age_probs.sum()
        n_households   = np.sum(nhh_by_hs)

        # Weighted random sample
        # Basic approach: pick from living population
        all_uids = self.sim.people.uids
        # Rough approach => match the distribution with a random weighting:
        # In a real approach, you might define a custom Dist object for this logic
        p_ages = sc.objdict()
        for uid in all_uids:
            age = int(self.sim.people.age[uid])
            # clamp
            if age < hh_head_age_dist[0,0]:
                age = hh_head_age_dist[0,0]
            if age > hh_head_age_dist[-1,0]:
                age = hh_head_age_dist[-1,0]
            # store
            p_ages[uid] = head_age_probs[age - hh_head_age_dist[0,0]] 

        # normalize
        total = sum(p_ages.values())
        for uid in all_uids:
            p_ages[uid] /= total

        # Weighted sample
        chosen = np.random.choice(
            all_uids, size=int(n_households), replace=False,
            p=list(p_ages.values())
        )
        return chosen


# ---------------------------------------------------------------------------
# Additional Helper Functions
# ---------------------------------------------------------------------------

def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjust the distribution of household sizes by adding or removing a household 
    of size `delta_hh_size` to correspond to a net difference of `delta_agents`.
    
    Args:
        delta_agents (int)  : Number of agents to be added (neg) or removed (pos).
        nhh_by_hs (array)   : Current distribution (# of households) by household size.
        delta_hh_size (int) : The household size to add or remove.

    Returns:
       delta_agents (int)    : updated
       nhh_by_hs (np.array)  : updated distribution of households
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size

    # Index is 'delta_hh_size-1' if sizes are [1,2,3,4,5,...]
    idx = delta_hh_size - 1
    nhh_by_hs[idx] = nhh_by_hs[idx] + sign

    return delta_agents, nhh_by_hs


def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example function for combining a distribution over household sizes 
    with a distribution over househead ages.

    Args:
        nhh_by_hs (array): number of households by size
        hh_head_age_dist (array): distribution over ages for heads

    Returns:
        df: (pandas.DataFrame) with the outer product scaled by the total # of households.
    """
    import pandas as pd

    n_households = np.sum(nhh_by_hs)
    # Convert to probabilities
    hh_size_dist = nhh_by_hs / float(n_households)

    # We assume hh_head_age_dist is shape (N,2): [age, pdf_of_head]
    # We do an outer product to get the combination across sizes & ages
    df = pd.DataFrame(
        np.outer(hh_size_dist, hh_head_age_dist[:,1]) * n_households,
        index=hh_size_dist.index if hasattr(hh_size_dist,'index') else range(len(hh_size_dist)),
        columns=hh_head_age_dist[:,0]
    )
    return df