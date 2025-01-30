import numpy as np
import numba as nb
import scipy.stats as spst
import sciris as sc
import starsim as ss

# --------------------------------------------------------------------
# BEGIN PLACEHOLDER CONTENT
# If you have separate modules providing data or additional utilities (e.g., get_age_mix_distribution),
# replace or remove these placeholders below to reflect your actual logic.

MIN_AGE = 0
MAX_AGE = 100

def get_age_mix_distribution(location):
    """
    Placeholder function for loading or computing age-mixing data.
    Must return a dictionary, for example:
        {
          'age_lb': np.array([...]),
          'age_ub': np.array([...]),
          'age_group': np.array([...]),
          'matrix': np.array([...]),  # The contact matrix
        }
    """
    print(f"Using placeholder get_age_mix_distribution() for location='{location}'")
    # Example placeholder
    return {
        'age_lb': np.array([0, 20, 40, 60]),
        'age_ub': np.array([20, 40, 60, 80]),
        'age_group': np.array(['0-20', '20-40', '40-60', '60+']),
        'matrix': np.array([
            [5, 2, 1, 0],
            [2, 5, 2, 1],
            [1, 2, 4, 2],
            [0, 1, 2, 3],
        ])
    }

def get_household_size_distribution(location):
    """
    Placeholder for returning typical household size distributions for the given location.
    Must return, for example, an Nx2 array: [ [1, 30], [2, 25], [3, 25], [4, 10], [5,10] ] etc.
    The second column might represent percentages or probabilities.
    """
    print(f"Using placeholder get_household_size_distribution() for location='{location}'")
    # Example placeholder
    return np.array([
        [1, 20],
        [2, 30],
        [3, 30],
        [4, 15],
        [5, 5]
    ], dtype=float)

def get_household_head_age_distribution(location):
    """
    Placeholder for returning distributions for the age of household heads.
    Must return, for example, an Nx2 array: [ [0, 0.01], [1,0.02], ..., [100,0.0] ], etc.
    """
    print(f"Using placeholder get_household_head_age_distribution() for location='{location}'")
    # Example placeholder
    ages = np.arange(0, 101)
    probs = np.ones_like(ages, dtype=float)
    probs = probs / probs.sum()  # uniform distribution
    return np.column_stack([ages, probs])

def digitize_ages(arr, bins):
    """
    Placeholder example of an "age digitizing" function.
    Returns the bin index for each element in arr (i.e. which age-group that person belongs to).
    E.g., if bins=[0,20,40,60,80], an age of 35 returns index 1, an age of 75 returns index 3, etc.
    """
    return np.searchsorted(bins, arr, side='right') - 1

# --------------------------------------------------------------------
# END PLACEHOLDER CONTENT


__all__ = ["CommunityNet", "HouseholdNet"]


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        """
        Args:
            pars (dict): user-provided parameter dictionary
            key_dict (dict): optional dictionary specifying custom keys/dtypes
            **kwargs: additional args passed to "update_pars"
        """
        # Chain to parent
        super().__init__(key_dict=key_dict, **kwargs)

        # Define default parameters
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0  # Duration=0 => new random edges are formed each timestep
        )
        # Update based on user-provided arguments
        self.update_pars(pars, **kwargs)

        # If no user-provided age mixing, fetch from placeholder
        if self.pars.age_mixing is None:
            self.pars.age_mixing = get_age_mix_distribution(self.pars.location)

        # Process or store the contact rates
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()

        # Number of age groups
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        # Define states used by the network
        self.define_states(
            ss.Arr('age_group', default=0, dtype=ss_int_, label='Age group'),
        )
        self.age_group_size = None  # store size of each age group (fraction of the born population)

        return

    def get_contact_rates(self):
        """
        Get:
            1) the average total number of contacts per day for each age group,
            2) a matrix of the *proportional breakdown* of who each group connects with.
        """
        contact_rate_matrix = self.pars.age_mixing['matrix']  # daily average contacts
        # Convert row sums -> proportion of contacts within each row
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # integer (rounded) number of average daily total contacts per group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_pre(self, sim):
        """
        Called before stepping to link modules to sim. Chain to the parent.
        """
        super().init_pre(sim)
        return

    def init_post(self, add_pairs=True):
        """
        Called after the people are created. Optionally, form the initial pairs.
        """
        super().init_post(add_pairs=False)  # chain to super (which calls add_pairs itself if requested)
        self.get_age_groups()
        if add_pairs:
            self.add_pairs()
        return

    def get_age_groups(self):
        """
        Find the age group for each living agent and store it in "age_group".
        Also compute the fraction of the population in each age group.
        """
        people = self.sim.people
        # assign each person to an age group
        self.age_group[:] = digitize_ages(people.age[:],
                                          np.concatenate([
                                              self.pars.age_mixing['age_lb'],
                                              self.pars.age_mixing['age_ub'][-1:]
                                          ]))

        # size in fraction of BORN population
        born = people.alive & (people.age > 0)
        self.age_group_size = np.bincount(self.age_group[born.uids],
                                          weights=np.ones(len(born.uids)) / len(born.uids))
        return

    def get_contacts(self, born, n_contacts):
        """
        Based on the age groups of each person, generate edges.
        This example treats the "proportion of contacts" as a probability.
        """
        available_uids = born.uids

        # All pairwise combos in the upper triangle
        idx1, idx2 = np.triu_indices(n=len(available_uids), k=1)

        # Weighted contact probability => each pair is formed with prob ~ matrix
        # But scale by the fraction that group occupies in the population
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)

        # For each pair, find the row from group(p1) -> group(p2)
        row = self.age_group[available_uids[idx1]]
        col = self.age_group[available_uids[idx2]]
        edge_probs = probs[row, col]

        connected = np.random.rand(len(edge_probs)) <= edge_probs
        source = idx1[connected]
        target = idx2[connected]
        return source, target

    def add_pairs(self):
        """
        Actually build the edges for the network.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # For each age group, how many contacts per day are they assigned?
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
        Called each timestep. By default, the starsim DynamicNetwork calls:
          end_pairs() -> add_pairs()
        But we also want to recalc age groups each step.
        """
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """
        Perform a 2D KDE over either real ages or age groups for p1/p2 edges.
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

        # Perform the KDE
        xy_mesh = np.vstack([X.ravel(), Y.ravel()])
        pvals = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(pvals)
        kdevals = kernel(xy_mesh).reshape(X.shape)
        return kdevals

    def plot_age_mixing_density(self, to_plot=None):
        """
        Plot a heatmap for the 2D distribution of p1/p2 ages or age groups.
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
        # This is an arbitrary color scale
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', color='dodgerblue', alpha=0.05, markersize=1)
            extent = [p1a.min(), p1a.max(), p2a.min(), p2a.max()]
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues,
                           extent=extent, vmin=vmin, vmax=vmax)
            ax.set_xlabel('Age of individual (years)')
            ax.set_ylabel('Age of contact (years)')

        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            im = ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
            # Example ticks based on age_mixing properties
            ticks = np.arange(self.num_age_groups)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            # The [::-1] is because of rotating in the image
            labels = self.pars.age_mixing.get('age_group', [str(i) for i in ticks])
            ax.set_xticklabels(labels, rotation=30)
            ax.set_yticklabels(labels[::-1], rotation=30)
            ax.set_xlabel('Age group of individual')
            ax.set_ylabel('Age group of contact')

        plt.colorbar(im, ax=ax)
        plt.title('Community Network age mixing density')
        return fig


class HouseholdNet(ss.DynamicNetwork):
    """
    [WIP] Example: a microstructured approach that organizes agents into 'households'.
    This is largely illustrative; the logic for forming or dissolving households
    can be expanded as needed.
    """

    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            n_contacts=ss.constant(10),
            location=None,
            dur=20,  # e.g., average duration in years for these edges
        )
        self.update_pars(pars, **kwargs)
        # Create a Dist for randomization
        self.dist = ss.Dist(distname='HouseholdNet')
        return

    def init_post(self):
        super().init_post(add_pairs=False)
        self.add_pairs()
        return

    @staticmethod
    @nb.njit(cache=True)
    def get_source(inds, n_contacts):
        """
        Generate an array of repeated indices for each number in n_contacts.
        E.g. if inds=[10,11,12] and n_contacts=[3,2,4], the result is
        [10,10,10,11,11,12,12,12,12].
        """
        total_number_of_half_edges = np.sum(n_contacts)
        out = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
        count = 0
        for i, pid in enumerate(inds):
            n = n_contacts[i]
            out[count: count + n] = pid
            count += n
        return out

    def get_contacts(self, inds, n_contacts):
        """
        Shuffle a "source" array with itself to form pairs. By default, each
        node's half-edges are matched with random half-edges from other nodes.
        """
        source = self.get_source(inds, n_contacts)
        target = self.dist.rng.permutation(source)
        # Manually jump to avoid reusing the same random state
        self.dist.jump()
        return source, target

    def update(self):
        """
        Called each timestep: end old pairs, form new pairs, etc.
        """
        self.end_pairs()
        self.add_pairs()
        return

    def add_pairs(self):
        """
        Actually build household edges. This is only a minimal example.
        Note that it simply replicates 'RandomNet' logic for demonstration.
        """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Number of contacts is half the total, since each contact is double-counted
        if isinstance(self.pars.n_contacts, ss.Dist):
            n_contacts = self.pars.n_contacts.rvs(born.uids)
        else:
            n_contacts = np.full(len(people), self.pars.n_contacts, dtype=ss_int_)

        n_contacts = sc.randround(n_contacts / 2).astype(ss_int_)

        p1, p2 = self.get_contacts(born.uids, n_contacts)
        beta = np.ones(len(p1), dtype=ss_float_)

        if isinstance(self.pars.dur, ss.Dist):
            dur = self.pars.dur.rvs(p1)
        else:
            dur = np.full(len(p1), self.pars.dur, dtype=ss_float_)

        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def make_households(self, *args, **kwargs):
        """
        Example placeholder for logic to build or reshape distinct microstructures.
        Implement with your own logic as appropriate.
        """
        pass

    def get_households(self):
        """
        Example placeholder for logic that organizes the population's living members
        into household structures, e.g., matching a known distribution of household sizes.
        """
        pass

# Additional helper function for household logic
def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
    """
    Adjusts distribution of household sizes based on # of agents to add or remove.

    Args:
        delta_agents (int): how many agents to add (>0) or remove (<0)
        nhh_by_hs (np.array): # of households by size
        delta_hh_size (int): size of the household to add or remove

    Returns:
        (new_delta_agents, updated_nhh_by_hs)
    """
    sign = -np.sign(delta_agents)
    delta_agents += sign * delta_hh_size
    nhh_by_hs[delta_hh_size - 1] += sign
    return delta_agents, nhh_by_hs

def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
    """
    Example placeholder. Suppose 'nhh_by_hs' is an array that says how many households
    exist of each size, and 'hh_head_age_dist' is an Nx2 array giving distribution of ages
    for heads. You can combine them in a matrix. Replace with your logic.
    """
    import pandas as pd
    # total #households
    n_households = np.sum(nhh_by_hs)
    # convert to fraction
    hh_size_frac = nhh_by_hs / n_households

    # e.g. outer product
    df = pd.DataFrame(
        np.outer(hh_size_frac, hh_head_age_dist[:, 1]) * n_households,
        columns=hh_head_age_dist[:, 0])
    return df