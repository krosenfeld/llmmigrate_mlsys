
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


class Typhoid(ss.Disease):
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
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute, context dependent, and by default set to something zero or something very small

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Typhoid acute infectiousness, represents number of colony-forming units of S. typhi, for an average human that has 3500 mL of blood, this is about 11 CFU/mL
            tpri=0.5,      # Typhoid relative (to acute) prepatent infectiousness
            tsri=1.0,      # Typhoid relative (to acute) subclinic infectiousness
            tcri=0.241,    # Typhoid relative (to acute) chronic infectiousness
            tppi=0.98,     # Decrease in susceptibility per infection (exponential decrease)
            drc_alpha=0.175,  # parameter in the Dose Response Curve to environmental exposure
            drc_n50=1.11e6,   # parameter in the Dose Response Curve to environmental exposure

            # ENVIRONMENT PARAMETERS
            has_environment=None,
            # Tranmission parameters
+           transmission = ss.Pars(
+                # Behavioural interaction parameters between people and environment
+                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
+                # Behavioural interaction parameters between people and other people in their contact networks
+                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
+                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # The probabilities will be updated for each agent based on the interaction with their contacts
+                # Multiroute transmission
+                p_route=ss.uniform()  # NOTE: currently unused, but stub for transmission route selection. See: https://github.com/starsimhub/typhoidsim/issues/102
+           ),

             beta=None, # NOTE: Typhoid does not have/ does not use beta, but starsim's networks expect this parameter to exist.
                    # Its value will be updated to be dt during validation, so the net effect is a beta=1 per time step.
         )
         self.update_pars(pars, **kwargs)

         # Parametrisation of prepatent duration distribution parameters (ie, mean and std are functions of CFU dose)
         self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

         # Parameterisation of immunity waning parameters with respect to age
-        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
-        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
-        self.pars.immunity_decay = sc.promotetoarray( self.pars.immunity_decay)
-        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)
-
-        self.imm_fixed_dur   =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
-        self.imm_waning_time =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
-        self.imm_peak        =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)
-
-
-        # Boolean states
-        self.add_states(
+        self.define_states(
             # Infection life cycle states
-            ss.BoolArr("susceptible", default=False, label="Susceptible"),
-            ss.BoolArr("infected", default=False, label="Infectious"),
-            ss.BoolArr("unexposed", default=True, label="Unexposed"),  # People are born into this state, naive and never exposed
-            ss.BoolArr("prepatent", default=False, label="Prepatent"),  # Also known as exposed state (incubation stage)
-            ss.BoolArr("acute", default=False, label="Acute"),
-            ss.BoolArr("subclinical", default=False, label="Subclinical"),
-            ss.BoolArr("chronic", default=False, label="Chronic"),
-            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
-            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),
+            ss.State("susceptible", default=False, label="Susceptible"),
+            ss.State("infected", default=False, label="Infectious"),
+            ss.State("unexposed", default=True, label="Unexposed"),  # People are born into this state, naive and never exposed
+            ss.State("prepatent", default=False, label="Prepatent"),  # Also known as exposed state (incubation stage)
+            ss.State("acute", default=False, label="Acute"),
+            ss.State("subclinical", default=False, label="Subclinical"),
+            ss.State("chronic", default=False, label="Chronic"),
+            ss.State("recovered", default=False, label="Recovered/Been Infected"),
+            ss.State("infected_ever", default=False, label="Ever Infected"),
 
             # States that track immunity-related quantities or variables
             # and depend on infection states
-            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),      # average number of exposures from a given source/route over the interval of one timestep (usually 1 day)
-            ss.FloatArr("exposure_amount", default=0.0, label="Number of Exposures"),  # average (number of exposures * volume) from a given source/route over the interval of one timestep (usually 1 day)
+            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),      # average number of exposures from a given source/route over the interval of one timestep
+            ss.FloatArr("exposure_amount", default=0.0, label="Number of Exposures"),  # average (number of exposures * volume) from a given source/route over the interval of one timestep
             ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single environmental exposure amount (CFUs)"),
             ss.FloatArr("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),      # contagion amount in number of CFUs (acquisition phase, "doses" of bacteria that the target host takes as input from sources of contagion)
             ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),            # average number of CFUs during different stages of the disease (infected phase, within host).
@@ -661,10 +622,11 @@
             ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),       # Probability to determine which route will be the route if infection
             ss.FloatArr("infc_origin", label="Origin of infection"),                   # Track origin of infection
 
+
             ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
             ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),
 
-            # States that track timing of events
+             # States that track timing of events
             ss.FloatArr("ti_infected", label="Time of infection"),
             ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
             ss.FloatArr("ti_prepatent", label="Start of prepatent stage"),
@@ -675,10 +637,12 @@
             ss.FloatArr("ti_recovered", label="Time of recovery"),
             ss.FloatArr("ti_dead", label="Time of death"),
 
+
         )
 
         # Define random number generators for make_new_cases
         self.rng_target = ss.rand_raw(name='target')
+        self.trans_rng = ss.multi_random('source', 'target') # TODO: make this CRN-safe
         self.rng_source = ss.rand_raw(name='source')
 
         self.n_initial_cases = None
@@ -687,6 +651,15 @@
     def init_pre(self, sim):
         """ Initialise objects and valid before simulation run"""
         super().init_pre(sim)
+
+        # Parameterisation of immunity waning parameters with respect to age
+        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
+        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
+        self.pars.immunity_decay = sc.promotetoarray( self.pars.immunity_decay)
+        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)
+
+        self.imm_fixed_dur   =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
+        self.imm_waning_time =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
+        self.imm_peak        =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)
         self.validate_beta()
         self.validate_environment()
         return
@@ -722,7 +695,7 @@
         if networks is not None and len(networks) > 0:
 
             if 'beta' not in self.pars:
-                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
+                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}' # TODO: remove?
                 raise sc.KeyNotFoundError(errormsg)
 
             if self.pars.beta is None:
@@ -730,7 +703,7 @@
                 # expect this parameter to exist. To cancel out the effect we set
                 # beta to be the time step, such that when beta_per_dt is calculated
                 # the effective value is 1.0
-                self.pars.beta = 1./self.sim.dt
+                self.pars.beta = 1.0
 
             # If beta is a scalar, apply this bi-directionally to all networks
             if sc.isnumber(self.pars.beta):
@@ -770,7 +743,7 @@
         self.make_susceptible()
 
         if self.pars.init_prev is None:
-            self.n_initial_cases = 0.0
+            self.n_initial_cases = 0
             return
 
         if self.pars.init_prev is not None:
@@ -842,7 +815,7 @@
         """
         super().init_results()
         npts = self.sim.npts
-        self.results += [
+        self.define_results(
             ss.Result(self.name, "prevalence", npts, dtype=float, scale=False, label="Prevalence"),
             ss.Result(self.name, "new_infections", npts, dtype=int, scale=True, label="New Infections"),
             ss.Result(self.name, "cum_infections", npts, dtype=int, scale=True, label="Cumulative Infections"),
@@ -855,7 +828,7 @@
             ss.Result(self.name, "new_deaths", npts, dtype=int, scale=True, label="New Dead"),
             ss.Result(self.name, "cum_deaths", npts, dtype=int, scale=True, label="Cumulative Dead"),
         ]
-        return
+        return
 
     def _check_betas(self):
         """ Check that there's a network for each beta key """
@@ -918,7 +891,7 @@
         The mechanism that moves individuals from one state to the other,
         can depend on age and/or other factors.
 
-        By default, we do not assume any age-specific structure. Thus, agents are
+        By default, we do not assume any age-specific structure. Thus, agents are
         born into the unexposed state and are moved immediately to the susceptible
         state.
 
@@ -934,7 +907,7 @@
         """
         never_exposed = (self.unexposed).uids
         self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
-        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
+        self.unexposed[never_exposed] = False
         self.ti_susceptible[never_exposed] = self.sim.ti  # Save the timing people became susceptible
         return
 
@@ -952,7 +925,7 @@
         return
 
     # Update progression of disease, handle transitions
-    def update_pre(self):
+    def step_state(self):
         """
         Update the progression of the disease -- handles disease state transitions.
         In a typical simulation flow this method is called before propagating
@@ -1000,7 +973,7 @@
         self.n_infections[susc2prep] = self.n_infections[susc2prep] + 1.0
         self.infectiousness[susc2prep] = self.pars.tai * self.pars.tpri
 
-    def progress_to_diseased(self, ti):
+    def progress_to_diseased(self, ti): # TODO: remove this and split into two methods?
         # Progress prepatent -> acute
         prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
         self.acute[prep2acute] = True
@@ -1012,7 +985,7 @@
         self.prepatent[prep2subcl] = False
         self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri
 
-    def progress_to_chronic(self, ti):
+    def progress_to_chronic(self, ti): # TODO: remove this and split into two methods?
         # Progress acute -> chronic
         acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
         self.chronic[acu2chro] = True
@@ -1024,7 +997,7 @@
         self.subclinical[sub2chro] = False
         self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri
 
-    def progress_to_dead(self, ti):
+    def progress_to_dead(self, ti): # TODO: remove this and put into people.step_die()?
         # Trigger deaths
         deaths = (self.ti_dead <= ti).uids
         if len(deaths):
@@ -1072,7 +1045,7 @@
         return sc.randround(dur_wait / dt)
 
     def get_recovered_duration(self, uids):
-        p = self.pars
+        p = self.pars # Shorten
         dt = self.sim.dt
         dur_rec = p.dur_rec_dist.rvs(uids)  # duration in days
         dur_rec = dur_rec * tyd.day2year                  # duration in years
@@ -1161,7 +1134,7 @@
         return self.pars.d_chro.filter(uids)
 
     def set_prognoses(self, uids, source_uids=None):
-        """
+        """
         Here we define the whole natural history for every agent that has been infected.
         Specifically, we define *how long* each agent will stay in each stage
         of the disease, thus define *when* agents transition from one stage (state)
@@ -1224,7 +1197,7 @@
 
         # Death:        # From the acutes who do not become carriers, determine who recovers and who dies
         can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
-        will_die = p.p_death.rvs(can_die_uids)
+        will_die = p.p_death.rvs(can_die_uids) # TODO: what about deaths that happen after treatment?
         acu2rec_uids = can_die_uids[~will_die]
 
         # Recovery: Get sublinical cases that recover because they won't become carriers
@@ -1247,7 +1220,7 @@
     #  or the environment
     def make_new_cases(self):
         """
-        Handle transmission of pathogens and who becomes infected,
+        Handle transmission of pathogens and who becomes infected.
         includes all transmission routes. This method is called by the Sim object.
         """
         self.make_new_cases_sequential()
@@ -1275,7 +1248,7 @@
         but transmission of pathogens and probability of infection are not.
         #beta_per_dt = net.beta_per_dt(disease_beta=beta, dt=self.sim.dt)  # This is equal to 1, but needs to be here for starsim networks
 
-                # EXPOSURE/TRANSMISSION/INFECTION PROB Exposure encompasses exposure frequency per unit of time
+                # EXPOSURE/TRANSMISSION/INFECTION PROB, Exposure encompasses exposure frequency per unit of time
                 self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
 
                 # INFECTION OUTCOME: Decide who gets infected/
@@ -1389,7 +1362,7 @@
         return np.array(p_infc)
 
     @staticmethod
-    def inf_dur_mean(module, sim, uids):
+    def inf_dur_mean(module, sim, uids): # TODO: simplify this
         """_
         Age-dependent mean of the distribution of durations of the
         acute or subclinical stage. Assumes a lognormal_ex distribution.
@@ -1405,7 +1378,7 @@
         return mean_arr
 
     @staticmethod
-    def inf_dur_std(module, sim, uids):
+    def inf_dur_std(module, sim, uids): # TODO: simplify this
         """
         Age-dependent standard deviation of the distribution of durations of the
         acute or subclinical stage. Assumes a lognormal_ex distribution.
@@ -1443,7 +1416,7 @@
         res = self.results
         ti = self.sim.ti
         n = np.count_nonzero(self.sim.people.alive)
-        res.prevalence[ti] = res.n_infected[ti] / n
+        res.prevalence[ti] = np.sum(self.infected[self.sim.people.alive]) / n
         res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (np.array(self.n_initial_cases) if ti == 0 else np.array([0.0])) # Count initial cases that occur at ti=0 too
         res.cum_infections[ti] = np.sum(res['new_infections'][:ti+1] ) #
         res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
@@ -1516,7 +1489,7 @@
     return reached_anniv
 
 
-def _detect_birthday(sim):
+def _detect_birthday(sim): # TODO: remove
 
     """
     Detect who had their birthdays. Assumes the time step dt is less than
