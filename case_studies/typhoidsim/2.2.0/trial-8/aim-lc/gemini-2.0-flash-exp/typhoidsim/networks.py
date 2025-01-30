
"""
Define contact networks
"""
import numpy as np
import sciris as sc
import starsim as ss
import numba as nb
import scipy.stats as spst
import scipy.spatial as spsp
import scipy.optimize as spo

__all__ = ["CommunityNet", "HouseholdNet"]

ss_float_ = ss.dtypes.float
ss_int_ = ss.dtypes.int


class CommunityNet(ss.DynamicNetwork):
    """
    Create an age-assortative network based on a 2D age-mixing pattern.
    """
    def __init__(self, pars=None, key_dict=None, **kwargs):
        super().__init__(key_dict=key_dict, **kwargs)
        self.define_pars(
            age_mixing=None,
            location='Chile',
            dur=0,  # Duration of zero ensures that new random edges are formed on each time step
        )
        self.update_pars(pars, **kwargs)

        if self.pars.age_mixing is None:
            self.pars.age_mixing = ss.utils.get_age_mix_distribution(self.pars.location)

        # Get and track some useful variables
        self.contact_rate_num_by_ag_gr, self.age_mix_matrix_probs = self.get_contact_rates()
        self.num_age_groups = len(self.pars.age_mixing['age_lb'])

        self.define_states(
            ss.FloatArr('age_group', default=0, label='Age group')
        )
        # Store the size of each age group
        self.age_group_size = None
        return

    def get_contact_rates(self):
        """
        Get average number of total number of contacts per day, per age group
        (num age groups x 1), and a matrix of the average proportion of
        contacts per day of each age group (num age groups x num age groups).
        """
        age_mixing = self.pars.age_mixing
        contact_rate_matrix = age_mixing['matrix']  # in average contacts per day
        # Transform number of daily contacts into proportion of contacts in each age bin
        total_rate = contact_rate_matrix.sum(axis=1)
        total_rate[total_rate == 0.0] = 1.0  # avoid division by zero
        contact_rate_probs = contact_rate_matrix / total_rate.reshape(-1, 1)
        # Get integer number of contacts per age group
        contact_rate_num = sc.randround(contact_rate_matrix.sum(axis=1))
        return contact_rate_num, contact_rate_probs

    def init_post(self):
        super().init_post()
        self.get_age_groups()
        self.add_pairs()
        return

    def get_age_groups(self):
        """ Find the age group each person belongs to, and the size of each group"""
        people = self.sim.people
        age = people.age[:]
        bins = np.concatenate([self.pars.age_mixing['age_lb'], self.pars.age_mixing['age_ub'][-1:]])
        self.age_group[:] = np.digitize(age, bins) - 1
        born = people.alive & (people.age > 0)

        # Size in fraction of total population size
        self.age_group_size = np.bincount(self.age_group[born.uids].astype(int),
                                          weights=np.ones(len(born.uids)) / len(born.uids))
        return

    @staticmethod
    @nb.njit(fastmath=True, cache=True)
    def get_contacts(p1_inds, p2_inds, edge_probs):
        """ Generate contacts based on age mixing"""
        connected = np.random.rand(len(edge_probs)) <= edge_probs
        source = p1_inds[connected]
        target = p2_inds[connected]
        return source, target

    def add_pairs(self):
        """ Generate contacts using a specific age mixing pattern """
        people = self.sim.people
        born = people.alive & (people.age > 0)

        # Convert age into age group
        born_age_group = self.age_group[born.uids].astype(int)

        # Total (integer) number of average contacts **per day** for each available age group
        n_contacts_by_age_grp = sc.randround(self.contact_rate_num_by_ag_gr) # TODO: this does not have to be stochastic, could be fixed
        n_contacts = n_contacts_by_age_grp[born_age_group] # Get the total number of contacts each person will have in one time step (1 day)
        # TODO: There could be a dispersion parameter, such that each person within one age group
        # could have a slightly different number of contacts

        # Get all possible connections in the networks (upper triangle)
        idx1, idx2 = np.triu_indices(n=len(born.uids), k=1)

        # Weight age-group probabilities by the propoportion of each age group in this specific population
        probs = self.age_mix_matrix_probs * self.age_group_size.reshape(-1, 1)
        edge_probs = probs[self.age_group[born.uids[idx1]].astype(int), self.age_group[born.uids[idx2]].astype(int)]
        p1, p2 = self.get_contacts(born.uids[idx1], born.uids[idx2], edge_probs)

        beta = np.ones(len(p1), dtype=ss_float_)
        dur = np.full(len(p1), self.pars.dur)
        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
        return

    def step(self):
        self.end_pairs()
        self.get_age_groups()
        self.add_pairs()
        return

    def estimate_age_mixing_density(self, to_plot=None):
        """Perform a 2d KDE on rither ages or age groups of p1 and p2"""

        if to_plot in ['age', 'ages']:
            X, Y = np.mgrid[0:100, 0:100] # TODO: replace with dynamic min/max
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            X, Y = np.mgrid[0:self.num_age_groups, 0:self.num_age_groups]
            p1a = self.age_group[self.p1]
            p2a = self.age_group[self.p2]
        else:
            raise ValueError(f"Uknown option to_plot={to_plot}")

        ages = np.vstack([X.ravel(), Y.ravel()])
        values = np.vstack([p1a, p2a])
        kernel = spst.gaussian_kde(values)
        kde = np.reshape(kernel(ages).T, X.shape)
        return kde

    def plot_age_mixing_density(self, to_plot=None):
        """ Plot the age-group by age-group density matrix """
        if to_plot is None:
            to_plot = "age_group"

        if to_plot in ['age', 'ages']:
            p1a = self.sim.people.age[self.p1]
            p2a = self.sim.people.age[self.p2]
        elif to_plot in ['age_group', 'age_groups', 'age_bins']:
            p1a = self.age_group[self.p1]
            p2a = self.age_group[self.p2]
        else:
            raise ValueError(f"Uknown option to_plot={to_plot}")

        kde = self.estimate_age_mixing_density(to_plot=to_plot) / self.age_group_size.reshape(-1, 1)

        fig, ax = plt.subplots(figsize=(18, 11))
        vmin, vmax = 0.0, 0.5

        if to_plot in ['age', 'ages']:
            ax.plot(p1a, p2a, '.', markerfacecolor='dodgerblue', alpha=0.1, markersize=1)
            xmin, xmax = p1a.min(), p1a.max()
            ymin, ymax = p2a.min(), p2a.max()
            # Plot density
+            ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, extent=[xmin, xmax, ymin, ymax], vmin=vmin, vmax=vmax)
+
+        if to_plot in ['age_group', 'age_groups', 'age_bins']:
+            ax.imshow(np.rot90(kde), cmap=plt.cm.Blues, vmin=vmin, vmax=vmax)
+            plt.xticks(np.arange(self.num_age_groups), self.pars.age_mixing['age_group'], rotation=30)
+            plt.yticks(np.arange(self.num_age_groups), self.pars.age_mixing['age_group'][::-1], rotation=30)
+
+        plt.colorbar(ax.images[-1])
+        plt.suptitle('Community Network age mixing density (single time step)')
+        ax.set_xlabel('Age of individual (years)')
+        ax.set_ylabel('Age of contact (years)')
+        return ss.return_fig(fig)


class HouseholdNet(ss.DynamicNetwork):
    """
     [WIP]: Microstructured connectivity between agents. Households can change in size
     if one of their members die.
     """
-
     def __init__(self, pars=None, key_dict=None, **kwargs):
         """ Initialize """
         super().__init__(key_dict=key_dict)
         self.define_pars(
-            n_contacts=ss.constant(10),
+            n_contacts = ss.constant(10),
             location=None,
-            dur=20, # average duration of a household in years
+            dur = 20,  # average duration of a household in years
         )
         self.update_pars(pars, **kwargs)
-        self.dist = ss.Dist(distname='HouseholdNet')  # Default RNG
+        self.dist = ss.Dist(name='HouseholdNet')  # Default RNG
         return
 
     def init_post(self):
         self.add_pairs()
         return
 
+    @staticmethod
     @staticmethod
     @nb.njit(cache=True)
     def get_source(inds, n_contacts):
         """ Optimized helper function for getting contacts """
         total_number_of_half_edges = np.sum(n_contacts)
         count = 0
-        source = np.zeros((total_number_of_half_edges,), dtype=ss_int_)
+        source = np.zeros((total_number_of_half_edges,), dtype=ss_int_) # TODO: why is this not using dtypes, or ss_int_
         for i, person_id in enumerate(inds):
             n = n_contacts[i]
             source[count: count + n] = person_id
@@ -608,11 +822,9 @@ class HouseholdNet(ss.DynamicNetwork):
         return source
 
     def get_contacts(self, inds, n_contacts):
-        """
-        Efficiently generate contacts
-
+        """
+        Efficiently generate contacts
         Note that because of the shuffling operation, each person is assigned 2N contacts
-        (i.e. if a person has 5 contacts, they appear 5 times in the 'source' array and 5
+        (i.e. if a person has 5 contacts, they appear 5 times in the 'source' array and 5
         times in the 'target' array). Therefore, the `number_of_contacts` argument to this
         function should be HALF of the total contacts a person is expected to have, if both
         the source and target array outputs are used (e.g. for social contacts)
@@ -638,7 +850,7 @@
         source = self.get_source(inds, n_contacts)
         target = self.dist.rng.permutation(source)
         self.dist.jump()  # Reset the RNG manually # TODO, think if there's a better way
-        return source, target
+        return ss.uids(source), ss.uids(target)
 
     def update(self):
         self.end_pairs()
@@ -654,10 +866,8 @@
         if isinstance(self.pars.n_contacts, ss.Dist):
             number_of_contacts = self.pars.n_contacts.rvs(
                 born.uids)  # or people.uid?
-        else:
-            number_of_contacts = np.full(len(people), self.pars.n_contacts)
-
-        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_)  # One-way contacts
+        else: number_of_contacts = np.full(len(people), self.pars.n_contacts)
+        number_of_contacts = sc.randround(number_of_contacts / 2).astype(ss_int_) # One-way contacts
 
         p1, p2 = self.get_contacts(born.uids, number_of_contacts)
         beta = np.ones(len(p1), dtype=ss_float_)
@@ -667,9 +877,8 @@
         else:
             dur = np.full(len(p1), self.pars.dur)
 
-        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
-        return
-
+        self.append(p1=p1, p2=p2, beta=beta, dur=dur)
+        return
     def make_households(self):
        # we have n_households, n_households by size
        # we know who is a household reference
@@ -680,7 +889,7 @@
     def init_location_hh_data(self):
         # Set class attributes to have the corresponding data
         pass
-
+    @staticmethod
     def get_households(self):
         """
         Given a population of size n_agents, and a household size distribution
@@ -690,12 +899,10 @@
         """
         requested_n_agents = self.sim.pars.n_agents
         if self.pars.location is not None:
-            hhs_dist = tyi.get_household_size_distribution(self.pars.location)
+            hhs_dist = ss.utils.get_household_size_distribution(self.pars.location)
             hhs_bins = hhs_dist[:, 0]
             hhs_props = hhs_dist[:, 1] / 100.0
-
         else:
-            # Default household size distribution
             hhs_bins = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
             hhs_props = [0.25, 0.125, 0.125, 0.1, 0.1, 0.06, 0.06, 0.06, 0.06, 0.06]
 
@@ -706,7 +913,7 @@
 
         av_household_size = np.sum(hhs_bins*hhs_bins)
         n_households = np.round(requested_n_agents / av_household_size)
-        n_households_by_size = np.zeros(len(hhs_bins), dtype=ss_int_)
+        n_households_by_size = np.zeros(len(hhs_bins), dtype=int) # TODO: use ss_int_ once working
 
         for idx, prop in enumerate(hhs_props):
             n_households_by_size[idx] = int(prop * n_households)
@@ -727,11 +934,10 @@
                                                                     new_household_size)
 
         return n_households_by_size
-
+    @staticmethod
     def select_household_heads(self, nhh_by_hs):
         # TODO: make this a function that returns probabilities, so it can be
         # used by household_head_dist = ss.bernoulli(), to determine whether
-        # someone is a household head or not
 
         if self.pars.location is not None:
-            hh_head_age_dist = tyi.get_household_head_age_distribution(self.pars.location)
+            hh_head_age_dist = ss.utils.get_household_head_age_distribution(self.pars.location)
         else:
             hh_head_age_dist = np.empty()
             hh_head_age_dist[:, 0] = np.arange(0, 101)
@@ -746,7 +952,7 @@
         # sample from array based on calculated probabilities
         head_uids = np.random.choice(self.sim.people.uids, size=n_households, p=probs)
 
-        return head_uids
+        return ss.uids(head_uids)
 
 
 def adjust_households(delta_agents, nhh_by_hs, delta_hh_size):
@@ -770,7 +976,7 @@
     return delta_agents, nhh_by_hs
 
 
-def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist):
+def generate_household_head_by_size_distribution(nhh_by_hs, hh_head_age_dist): # pragma: no cover
     """
     Args:
         nhh_by_hs (np.array): number of household of a given size (current distribution/count) .
@@ -780,8 +986,7 @@
     Returns:
 
     """
-    import pandas as pd
-    # Total number of households
+    import pandas as pd # Import here to avoid circular import
     n_households = np.sum(nhh_by_hs)
     # Transform to probabilities
     hh_size_dist = nhh_by_hs / n_households
