
"""
Typhoid model.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

ss_int_ = ss.dtypes.int

# The disease module
__all__ = ["Typhoid"]
# Context-specific functions that can be used as parameters of the Typhoid module
__all__ += ["unexp2sus_childhood_prob_function_gauld2018",]


class Typhoid(ss.Infection):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__(*args, **kwargs)
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion of never exposed/completely immune population at 6 months that moves to susceptible state
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion of never exposed/completely immune population at 3 years that moves to susceptible state
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion of never exposed/completely immune population at 6 years that moves to susceptible state

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% of people are susceptible to exposure
            unexp2sus_slope=1.0,              # Slope of the sigmoid function (slope > -0.5), determines the proportion of people aged X who will be in the susceptible state

            # Prepatent stage, the parameters of the distribution of durations is CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters, in days. Stratified in 3 levels (low, medium and high)
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as s continous function
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        std=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' (for cfu_dose <= cfu_lo_me) or 'medium dose'  (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether  to use the 'medium dose' (for cfu_dose <= cfu_me_hi) or 'high dose' (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.

            # NOTE: still undecided whether these pars should be here, or as part of interventions/vaccination_with_waning
            immunity_age_bins = [0.75, 2.0, 5.0, 15.0, 125.0],                # Age at vaccination bins
            immunity_fixed_dur= [940.4, 240.9, 0.0, 0.0],           # Duration of fixed immunity in days, one value per age bin of interest
            immunity_decay    = [505.27, 505.27, 505.27, 505.27],   # Decay time constant, in days, one value per age bin of interest
            immunity_max_acq_response = [1.0, 1.0, 1.0, 1.0],       # Maximum protection at t=0 of receiving a vaccine

            # Infected/Diseased stage, (acute and sublinical)
            p_acute=ss.bernoulli(p=0.16),  # Prob of becoming acute
            # Age-dependent acute and subclincial duration distribution parameters
            inf_dur_th_age=30.0,     # Duration of clinically diagnosable cases (acute/subclinical) age threshold.
            # For people aged less than threshold
            inf_dur_mean_le=1.172,   # Acute/subclinical duration mean if age < age_threshold, in weeks.
            inf_dur_std_le=0.483,    # Acute/subclinical duration std  if age < age_threshold, in weeks.
            # For people aged threshold value and over
            inf_dur_mean_geq=1.172,  # Acute/subclinical duration mean if age >= age_threshold, in weeks.
            inf_dur_std_geq=0.788,   # Acute/subclinical duration std if age  >= age_threshold, in weeks.
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       std=self.inf_dur_std),     #  acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base prob of becoming chronic after subclinical or acute given gallstones. Same for female and male, but does not have to be.
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Prob of becoming chronic carrier from acute or clinical infection modulated by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            # gall_prev=tyu.load_dataset("gallstone_prev"),  # Biological sex gallstone prevalence (expressed in fraction of the population, value between 0 and 1)
            p_rec=ss.bernoulli(p=0.0),           # Prob of recovering from chronic state. Default 0 means everyone becomes a chronic carrier (duration of chronic state is inifinite)
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks. 102 weeks is slightly over 2 years. In a sim shorter than this duration, it behaves as if chronic carriers never recover,

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.
            # TODO: do we need a parameter that embodies the probability of clinical immunity after acute infection?

            # Death
+            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute, context dependent, and by default set to something zero or something very small

-            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute, context dependent, and by default set to something zero or something very small
-
             # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
             # Infectiousness parameters
             tai=40_000.0,  # Typhoid acute infectiousness, represents number of colony-forming units of S. typhi, for an average human that has 3500 mL of blood, this is about 11 CFU/mL
@@ -55,7 +55,7 @@
             tppi=0.98,     # Decrease in susceptibility per infection (exponential decrease)
             drc_alpha=0.175,  # parameter in the Dose Response Curve to environmental exposure
             drc_n50=1.11e6,   # parameter in the Dose Response Curve to environmental exposure
-
+            
             # ENVIRONMENT PARAMETERS
             has_environment=None,
             # Tranmission parameters
@@ -68,10 +68,9 @@
                 p_route=ss.uniform()  # NOTE: currently unused, but stub for transmission route selection. See: https://github.com/starsimhub/typhoidsim/issues/102
             ),
 
-             beta=None, # NOTE: Typhoid does not have/ does not use beta, but starsim's networks expect this parameter to exist.
-                   # Its value will be updated to be dt during validation, so the net effect is a beta=1 per time step.
+             beta=None, # NOTE: Typhoid does not have/ does not use beta, but starsim's networks expect this parameter to exist. Its value will be updated to be dt during validation, so the net effect is a beta=1 per time step.
         )
-        self.update_pars(pars, **kwargs)
+        self.update_pars(pars)
 
         # Parametrisation of prepatent duration distribution parameters (ie, mean and std are functions of CFU dose)
         self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()
@@ -133,11 +132,8 @@
         self.rng_target = ss.rand_raw(name='target')
         self.rng_source = ss.rand_raw(name='source')
 
-        self.n_initial_cases = None
-
         return
-
-    def init_pre(self, sim):
+    def init_pre(self, sim): # Inherited from ss.Disease
         """ Initialise objects and valid before simulation run"""
         super().init_pre(sim)
         self.validate_beta()
@@ -145,7 +141,7 @@
         return
 
     def validate_beta(self):
-        """
+        """ Inherited from ss.Infection
         Perform any parameter validation
         """
         networks = self.sim.networks
@@ -171,7 +167,7 @@
         return
 
     def init_post(self):
-        """
+        """ Inherited from ss.Infection
         Set initial values for all agent states, and seed new cases if initial
         prevalence is provided.
 
@@ -188,13 +184,10 @@
         self.make_susceptible()
 
         if self.pars.init_prev is None:
-            self.n_initial_cases = 0.0
             return
 
         if self.pars.init_prev is not None:
             initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
-            self.set_prognoses(initial_cases)
-            self.progress_to_prepatent(self.sim.ti)  # Incubation period
-            self.n_initial_cases = len(initial_cases)
+            self.set_prognoses(initial_cases)  # This method also sets the initial infections as prepatent
         return
 
     def prepare_partial_prep_funs(self):
@@ -231,7 +224,7 @@
     def asymptomatic(self):
         return self.prepatent | self.subclinical | self.chronic
 
-    @property
+    @property # TODO: this could be a state
     def symptomatic(self):
         return self.acute
 
@@ -241,21 +234,21 @@
         """
         super().init_results()
         npts = self.sim.npts
-        self.results += [
-            ss.Result(self.name, "prevalence", npts, dtype=float, scale=False, label="Prevalence"),
-            ss.Result(self.name, "new_infections", npts, dtype=int, scale=True, label="New Infections"),
-            ss.Result(self.name, "cum_infections", npts, dtype=int, scale=True, label="Cumulative Infections"),
-            ss.Result(self.name, "new_susceptible", npts, dtype=int, scale=True, label="New Susceptible"),
-            ss.Result(self.name, "new_prepatent", npts, dtype=int, scale=True, label="New Prepatent"),
-            ss.Result(self.name, "new_acute", npts, dtype=int, scale=True, label="New Acute"),
-            ss.Result(self.name, "cum_acute", npts, dtype=int, scale=True, label="Cumulative Acute"),
-            ss.Result(self.name, "new_subclinical", npts, dtype=int, scale=True, label="New Subclinical"),
-            ss.Result(self.name, "new_chronic", npts, dtype=int, scale=True, label="New Chronic"),
-            ss.Result(self.name, "new_recovered", npts, dtype=int, scale=True, label="New Recovered"),
-            ss.Result(self.name, "new_deaths", npts, dtype=int, scale=True, label="New Dead"),
-            ss.Result(self.name, "cum_deaths", npts, dtype=int, scale=True, label="Cumulative Dead"),
+        self.define_results(
+            ss.Result( "prevalence", dtype=float, scale=False, label="Prevalence"),
+            ss.Result( "new_infections", dtype=int, scale=True, label="New Infections"),
+            ss.Result( "cum_infections", dtype=int, scale=True, label="Cumulative Infections"),
+            ss.Result( "new_susceptible", dtype=int, scale=True, label="New Susceptible"),
+            ss.Result( "new_prepatent", dtype=int, scale=True, label="New Prepatent"),
+            ss.Result( "new_acute", dtype=int, scale=True, label="New Acute"),
+            ss.Result( "cum_acute", dtype=int, scale=True, label="Cumulative Acute"),
+            ss.Result( "new_subclinical", dtype=int, scale=True, label="New Subclinical"),
+            ss.Result( "new_chronic", dtype=int, scale=True, label="New Chronic"),
+            ss.Result( "new_recovered", dtype=int, scale=True, label="New Recovered"),
+            ss.Result( "new_deaths", dtype=int, scale=True, label="New Dead"),
+            ss.Result( "cum_deaths", dtype=int, scale=True, label="Cumulative Dead"),
         ]
         return
-
     def _check_betas(self):
         """ Check that there's a network for each beta key """
         # Ensure keys are lowercase
@@ -304,7 +297,7 @@
         return
 
     def validate_environment(self):
-        """
+        """ Inherited from ss.Disease
         Validate environment
         """
         demographic_modules = self.sim.demographics
@@ -319,7 +312,7 @@
         return
 
     # Methods that are specific to a single stage of infection
-    def make_susceptible(self):
+    def make_susceptible(self): # TODO: refactor this into a more general state change
         """
         Our model assumes all individuals are born into an unexposed, completely
         immune state and move to the susceptible class based on some probability.
@@ -358,7 +351,7 @@
         return
 
     def update_death(self, uids):
-        """Reset states for dead agents"""
+        """ Inherited from ss.Disease: Reset states for dead agents """
         for state in [
             "susceptible",
             "infected",
@@ -375,7 +368,7 @@
 
     # Update progression of disease, handle transitions
     def update_pre(self):
-        """
+        """ Inherited from ss.Disease
         Update the progression of the disease -- handles disease state transitions.
         In a typical simulation flow this method is called before propagating
         the infection/disease is propagated via make_new_cases()
@@ -512,11 +505,11 @@
         return sc.randround(dur_chro / dt)        # duration in integer number of timesteps
 
     @staticmethod
-    def prepatent_mean_dur_function(module, sim, uids):
+    def prepatent_mean_dur_function(module, sim, uids): # TODO: remove sim argument
         """
         Returns a mean duration parameter for every agent based on the cfu_dose,
         they have been exposed to. Assumes the parameter will be used by a
-        lognormal_ex distribution.
+        lognorm_ex distribution.
         """
         # NOTE: this check is necesary other wise lognorm_ex fails at initialisation
         # when the module has not been initialised and uids are None
@@ -527,7 +520,7 @@
         return np.array(mu)
 
     @staticmethod
-    def prepatent_std_dur_function(module, sim, uids):
+    def prepatent_std_dur_function(module, sim, uids): # TODO: remove sim argument
         """
         Returns a stdev duration parameter for every agent based on the cfu_dose,
         they have been exposed to. Assumes the parameter will be used by a
@@ -540,7 +533,7 @@
         return np.array(std)
 
     @staticmethod
-    def unexp2susc_prob_function(module, sim, uids):
+    def unexp2susc_prob_function(module, sim, uids): # TODO: remove sim argument
         """
         Simple (default) mechanism that defines the probability of
         moving from the unexposed stat to the susceptible state.
@@ -551,7 +544,7 @@
         return p_sus
 
     @staticmethod
-    def unexp2sus_prob_gauld2018(module, sim, uids):
+    def unexp2sus_prob_gauld2018(module, sim, uids): # TODO: remove sim argument
         """
         Estimate the age-dependent probability of transistioning from
         unexposed to susceptible. From Gauld et al 2018, Fig. 2B.
@@ -592,7 +585,7 @@
         return np.array(p_sus)
 
     @staticmethod
-    def chronic_gall_prob_function(module, sim, uids):
+    def chronic_gall_prob_function(module, sim, uids): # TODO: remove sim argument
         """
         Assumes gallstone probabilities and prevalence are defined.
         This scales p_cpg using prob of having gallstones and gallstone prevalence.
@@ -605,7 +598,7 @@
         return np.array(p_chro)
 
     @staticmethod
-    def chronic_prob_function(module, sim, uids):
+    def chronic_prob_function(module, sim, uids): # TODO: remove sim argument
         """
         Does not use gallstone probabilities and prevalence.
         Uses directly p_cpg as p_chro.
@@ -630,7 +623,7 @@
         to the next. This function also uses the probability distributions passes
         as parameters of the model to determine whol will become acute/sublinical/chronic, etc.
 
-        The progression of this natural history can be altered by the environment,
+        The progression of this natural history can be altered by the environment, 
         interventions, or other diseases.
         """
         p = self.pars
@@ -640,8 +633,7 @@
         # Set value of states associated to being infected, and record events
         self.ti_prepatent[uids] = ti
         self.ti_infected[uids] = ti
-        self.prepatent[uids] = True
-
+        self.prepatent[uids] = True # Set the prepatent state and the time of infection, also includes newly seeded cases at ti=0
         # Durations returned by functions are in units of "number of timesteps"
         # Set duration of prepatent state, by defining when they will
         # progress to the next state (either acute or sublinical)
@@ -692,7 +684,7 @@
 
     #  Transmission-realated methods - interaction between agents and "else" (other agents)
     #  or the environment
-    def make_new_cases(self):
+    def step(self):
         """
         Handle transmission of pathogens and who becomes infected,
         includes all transmission routes. This method is called by the Sim object.
@@ -719,9 +711,9 @@
         Implicitly, at each time step, the number of "exposures" for a src-trg
         pair is equal to 1.
 
-        In starsim we use beta_per_dt, the per time step probability that a
-        contact between two susceptible people results in transmission.
-
+        In starsim we use beta_per_dt, the per time step probability that a 
+        contact between two susceptible people results in transmission. 
+
         However, historically in EMOD-world this per-time-step probability
         is called exposure2contact_rate. For time being, and to faciliate mapping
         between past EMOD-based simulations, and starsim-based sims, we enforce
@@ -751,7 +743,7 @@
                     continue
 
                 # In typhoid source->target 'physical contact' is guaranteed,
-                # but transmission of pathogens and probability of infection are not.
+                # but transmission of pathogens and probability of infection are not. 
                 #beta_per_dt = net.beta_per_dt(disease_beta=beta, dt=self.sim.dt)  # This is equal to 1, but needs to be here for starsim networks
 
                 # EXPOSURE/TRANSMISSION/INFECTION PROB Exposure encompasses exposure frequency per unit of time
@@ -784,7 +776,7 @@
             # From EMOD: Currently, all infections from the Contact route are assumed to be a
             # high dose prepatent duration, meaning that the characteristic dose a
             # target agent receives has to be set to be a value larger than self.pars.cfu_me_hi
-            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
+            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi # TODO: add a parameter for this
             self.set_prognoses(new_cases, source_uids=None)
             self.progress_to_prepatent(self.sim.ti)  # Incubation period
             self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
@@ -858,7 +850,7 @@
         return new_cases
 
     @staticmethod
-    def infection_prob_function_env(module, sim, uids):
+    def infection_prob_function_env(module, sim, uids): # TODO: remove sim argument
         """
         Calculate the probability of infection for environmental route
         In EMOD (https://github.com/jgauld/DtkTrunk/blob/Typhoid-Ongoing/Eradication/IndividualTyphoid.cpp):
@@ -872,7 +864,7 @@
         return np.array(p_infc)
 
     @staticmethod
-    def infection_prob_function_contact(module, sim, uids):
+    def infection_prob_function_contact(module, sim, uids): # TODO: remove sim argument
         p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
         return np.array(p_infc)
 
@@ -918,7 +910,7 @@
         """
         super().update_results()
         res = self.results
-        ti = self.sim.ti
+        ti = self.ti
         n = np.count_nonzero(self.sim.people.alive)
         res.prevalence[ti] = res.n_infected[ti] / n
         res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (np.array(self.n_initial_cases) if ti == 0 else np.array([0.0])) # Count initial cases that occur at ti=0 too
@@ -932,7 +924,7 @@
         return
 
 
-def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
+def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids): # TODO: remove sim argument
     """
     Estimate the age-dependent probability of transistioning from
     unexposed to susceptible. From Gauld et al 2018, Fig. 2B.
@@ -1012,7 +1004,7 @@
     return had_bday
 
 
-def stratify_parameter_by_age(age_bin_edges, par_bin_values):
+def stratify_parameter_by_age(age_bin_edges, par_bin_values): # TODO: remove sim argument
     """
     Returns a callable that, given an age, returns the value of a parameter
     assigned to the age bin the given age falls into.
