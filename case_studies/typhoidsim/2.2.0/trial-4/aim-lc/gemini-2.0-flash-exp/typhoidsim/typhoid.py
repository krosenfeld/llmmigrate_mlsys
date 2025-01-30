```python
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
+            transmission=ss.Pars(
+                # Behavioural interaction parameters between people and environment
+                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
+                # Behavioural interaction parameters between people and other people in their contact networks
+                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
+                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # The probabilities will be updated for each agent based on the interaction with their contacts
+                # Multiroute transmission
+                p_route=ss.uniform()  # NOTE: currently unused, but stub for transmission route selection. See: https://github.com/starsimhub/typhoidsim/issues/102
+            ),

             beta=None, # NOTE: Typhoid does not have/ does not use beta, but starsim's networks expect this parameter to exist.
                    # Its value will be updated to be dt during validation, so the net effect is a beta=1 per time step.
         )
         self.update_pars(pars, **kwargs)

         # Parametrisation of prepatent duration distribution parameters (ie, mean and std are functions of CFU dose)
         self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

         # Parameterisation of immunity waning parameters with respect to age
         self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
         self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
         self.pars.immunity_decay = sc.promotetoarray( self.pars.immunity_decay)
         self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

         self.imm_fixed_dur   =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
         self.imm_waning_time =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
         self.imm_peak        =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)


        # Boolean states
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
+            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),      # average number of exposures from a given source/route over the interval of one timestep (usually 1 day)
+            ss.FloatArr("exposure_amount", default=0.0, label="Number of Exposures"),  # average (number of exposures * volume) from a given source/route over the interval of one timestep (usually 1 day)
             ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single environmental exposure amount (CFUs)"),
             ss.FloatArr("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),      # contagion amount in number of CFUs (acquisition phase, "doses" of bacteria that the target host takes as input from sources of contagion)
             ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),            # average number of CFUs during different stages of the disease (infected phase, within host).
             ss.FloatArr("n_infections", 0.0, label="Number of Infections"),        # number of infections over the lifespan of this agent
             ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),  # blocking effect factor due to immunity to typhoid, value between 0 (blocking new infections) and 1 (completely vulnerable). Maybe we need a more descriptive name.
             ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),  # Acquired/evoked immune protection against infection due to vaccinations, a value between 0 and 1

             # Track some probabilities; some are not  used now but will become important in multi-route transmission
-            ss.FloatArr("p_resp", default=0.0, label="Probability of responset to infection"),  # The prbability of having a response to pathogens, usually a term involved in determining p_infc
+            ss.FloatArr("p_resp", default=0.0, label="Probability of response to infection"),  # The prbability of having a response to pathogens, usually a term involved in determining p_infc
             ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),      # Track probability of infection
             ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),       # Probability to determine which route will be the route if infection
             ss.FloatArr("infc_origin", label="Origin of infection"),                   # Track origin of infection

             ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
             ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

             # States that track timing of events
-            ss.FloatArr("ti_infected", label="Time of infection"),
-            ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
-            ss.FloatArr("ti_prepatent", label="Start of prepatent stage"),
-            ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
-            ss.FloatArr("ti_acute", label="Start of acute stage"),
-            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
-            ss.FloatArr("ti_chronic", label="Start of chronic stage"),
-            ss.FloatArr("ti_recovered", label="Time of recovery"),
-            ss.FloatArr("ti_dead", label="Time of death"),
+            ss.FloatArr("ti_infected",    label="Time of infection"),
+            ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
+            ss.FloatArr("ti_prepatent",   label="Start of prepatent stage"),
+            ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
+            ss.FloatArr("ti_acute",       label="Start of acute stage"),
+            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
+            ss.FloatArr("ti_chronic",     label="Start of chronic stage"),
+            ss.FloatArr("ti_recovered",   label="Time of recovery"),
+            ss.FloatArr("ti_dead",        label="Time of death"),
 
         )

@@ -756,7 +780,7 @@ class Typhoid(ss.Disease):
         self.rng_target = ss.rand_raw(name='target')
         self.rng_source = ss.rand_raw(name='source')

         self.n_initial_cases = None
-
+        
         return

     def init_pre(self, sim):
@@ -807,19 +831,19 @@
         self.make_susceptible()
 
         if self.pars.init_prev is None:
-            self.n_initial_cases = 0.0
+            self.n_initial_cases = 0
             return
 
         if self.pars.init_prev is not None:
             initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
             self.set_prognoses(initial_cases)
-            self.progress_to_prepatent(self.sim.ti)  # Incubation period
+            self.progress_to_prepatent(self.t.ti)  # Incubation period
             self.n_initial_cases = len(initial_cases)
         return

     def prepare_partial_prep_funs(self):
         """
-        Partially evaluate functions that return parameters (mean and std) of
+        Partially evaluate functions that return parameters (mean and std) of
         the distribution of prepatatent durations.
         """
         from functools import partial
@@ -858,21 +882,21 @@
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
+            ss.Result("prevalence",     dtype=float, scale=False, label="Prevalence"),
+            ss.Result("new_infections", dtype=int,   scale=True,  label="New Infections"),
+            ss.Result("cum_infections", dtype=int,   scale=True,  label="Cumulative Infections"),
+            ss.Result("new_susceptible", dtype=int,   scale=True,  label="New Susceptible"),
+            ss.Result("new_prepatent",   dtype=int,   scale=True,  label="New Prepatent"),
+            ss.Result("new_acute",       dtype=int,   scale=True,  label="New Acute"),
+            ss.Result("cum_acute",       dtype=int,   scale=True,  label="Cumulative Acute"),
+            ss.Result("new_subclinical", dtype=int,   scale=True,  label="New Subclinical"),
+            ss.Result("new_chronic",     dtype=int,   scale=True,  label="New Chronic"),
+            ss.Result("new_recovered",   dtype=int,   scale=True,  label="New Recovered"),
+            ss.Result("new_deaths",      dtype=int,   scale=True,  label="New Dead"),
+            ss.Result("cum_deaths",      dtype=int,   scale=True,  label="Cumulative Dead"),
         ]
         return

     def _check_betas(self):
         """ Check that there's a network for each beta key """
@@ -931,7 +955,7 @@ class Typhoid(ss.Disease):
             # a class where they cannot get infected (called unexposed here) and then
             # move to the susceptible class based on some probability.
 
-        # The mechanism that moves individuals from one state to the other,
+        # The mechanism that moves individuals from one state to the other,
         # can depend on age and/or other factors.
 
         # By default, we do not assume any age-specific structure. Thus, agents are
@@ -951,7 +975,7 @@
         never_exposed = (self.unexposed).uids
         self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
         self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
-        self.ti_susceptible[never_exposed] = self.sim.ti  # Save the timing people became susceptible
+        self.ti_susceptible[never_exposed] = self.t.ti  # Save the timing people became susceptible
         return
 
     def update_death(self, uids):
@@ -973,7 +997,7 @@
         """
         Update the progression of the disease -- handles disease state transitions.
         In a typical simulation flow this method is called before propagating
-        the infection/disease is propagated via make_new_cases()
+        the infection/disease via make_new_cases()
         """
 
         ti = self.sim.ti  # current timestep
@@ -1011,7 +1035,7 @@
         self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri
 
     def progress_to_chronic(self, ti):
-        # Progress acute -> chronic
+        # Progress acute -> chronic - see https://github.com/starsimhub/typhoidsim/issues/89
         acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
         self.chronic[acu2chro] = True
         self.acute[acu2chro] = False
@@ -1046,7 +1070,7 @@
         # Make agents susceptible again
         rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
         self.susceptible[rec2suc] = True
-        self.recovered[rec2suc] = False
+        self.recovered[rec2suc]   = False
         self.update_immunity(rec2suc)
 
     # Methods that handle durations/duration pars that are dependent on other variables/states
@@ -1165,7 +1189,7 @@
         """
         if uids is None:
             mean_arr = np.array([])
-        else:
+        elif len(uids):
             th_age = module.pars.inf_dur_th_age
             mean_arr = np.ones(1 if isinstance(uids, int) else uids.size)
             mean_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_mean_le
@@ -1179,7 +1203,7 @@
         """
         if uids is None:
             std_arr = np.array([])
-        else:
+        elif len(uids):
             th_age = module.pars.inf_dur_th_age
             std_arr = np.zeros(1 if isinstance(uids, int) else uids.size)
             std_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_std_le
@@ -1217,7 +1241,7 @@
         """
         p_resp = module.drc(module.cfu_dose_per_exposure[uids])
         p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]  # total number of n_exposures per unit of time
-        return np.array(p_infc)
+        return p_infc
 
     @staticmethod
     def infection_prob_function_contact(module, sim, uids):
@@ -1232,7 +1256,7 @@
         """
         if uids is None:
             mean_arr = np.array([])
-        else:
+        elif len(uids):
             th_age = module.pars.inf_dur_th_age
             mean_arr = np.ones(1 if isinstance(uids, int) else uids.size)
             mean_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_mean_le
@@ -1247,7 +1271,7 @@
         """
         if uids is None:
             std_arr = np.array([])
-        else:
+        elif len(uids):
             th_age = module.pars.inf_dur_th_age
             std_arr = np.zeros(1 if isinstance(uids, int) else uids.size)
             std_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_std_le
@@ -1280,7 +1304,7 @@
         self.ti_prepatent[uids] = ti
         self.ti_infected[uids] = ti
         self.prepatent[uids] = True
-
+
         # Durations returned by functions are in units of "number of timesteps"
         # Set duration of prepatent state, by defining when they will
         # progress to the next state (either acute or sublinical)
@@ -1344,7 +1368,7 @@
         """
         self.make_new_cases_sequential()
         return
-
+
     def make_new_cases_sequential(self):
         """
         This function exists to allow for testing different mechanisms
@@ -1404,7 +1428,7 @@
                 # In typhoid source->target 'physical contact' is guaranteed,
                 # but transmission of pathogens and probability of infection are not.
                 #beta_per_dt = net.beta_per_dt(disease_beta=beta, dt=self.sim.dt)  # This is equal to 1, but needs to be here for starsim networks
-
+                
                 # EXPOSURE/TRANSMISSION/INFECTION PROB Exposure encompasses exposure frequency per unit of time
                 self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
 
@@ -1429,7 +1453,7 @@
             sources = ss.uids.cat(sources)[inds]
             networks = np.concatenate(networks)[inds]
         else:
-            new_cases = np.empty(0, dtype=int)
+            new_cases = ss.uids()
             sources = np.empty(0, dtype=int)
             networks = np.empty(0, dtype=int)
 
@@ -1452,7 +1476,7 @@
         """
         if not self.pars.has_environment:
             return []
-        ti = self.sim.ti
+        ti = self.t.ti
         dt = self.sim.dt
         n_agents = np.count_nonzero(self.sim.people.alive) # current N, number of agents currently alive
         exposure_volume = 1.0 / n_agents  # CFUs in the environment need to be proportionally distributed among agents, so we don't have the case where number of CFUs received by agents > CFU's available in the environment
@@ -1477,7 +1501,7 @@
         if len(new_cases):
             # Set the level of cfu_dose, as this is used to determine the parameters of the distribution that sets prepatent duration of new cases
             self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
-            self.set_prognoses(new_cases, source_uids=None)
+            self.set_prognoses(new_cases)
             self.progress_to_prepatent(self.sim.ti)  # Incubation period
             self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value
 
@@ -1485,13 +1509,14 @@
         # SHEDDING: Transmission people->environment:
         #     Infectious individuals shed contagion into the contagion pool.
         #     Reduction in shedding can happen due to per-agent interventions (reduces individual level of infectiousness),
-        #     or due to sanitation interventions ().
+        #     or due to sanitation interventions (TODO).
         # TODO: shedding would be interpreted as shedding per unit volume
         effective_shedding = ((environment.pars.transmission.shedding_rate / tyd.day2year) * dt)   # transform to yearly rate, then multiply by dt to get the effective shedding on the time interval dt in change/volume
         shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()   # number of CFUs
         current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
 
         # CFU level increases due to people shedding into the environment
+
         environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
         environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
         return new_cases
@@ -1577,16 +1602,16 @@
         super().update_results()
         res = self.results
         ti = self.sim.ti
-        n = np.count_nonzero(self.sim.people.alive)
+        n = self.sim.people.alive.sum()
         res.prevalence[ti] = res.n_infected[ti] / n
         res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (np.array(self.n_initial_cases) if ti == 0 else np.array([0.0])) # Count initial cases that occur at ti=0 too
         res.cum_infections[ti] = np.sum(res['new_infections'][:ti+1] ) #
-        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
-        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
-        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
+        res.new_susceptible[ti] = (self.ti_susceptible == ti).sum()
+        res.new_prepatent[ti]   = (self.ti_prepatent == ti).sum()
+        res.new_acute[ti]       = (self.ti_acute == ti).sum()
         res.cum_acute[ti] = np.sum(res['new_acute'][:ti+1])
-        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
-        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
-        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
-        res.new_deaths[ti] = np.count_nonzero(self.