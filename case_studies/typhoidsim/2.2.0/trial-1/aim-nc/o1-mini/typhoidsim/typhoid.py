
"""
Typhoid model compatible with StarSim v2.2.0.
"""

import numpy as np

import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# Update dtype reference for StarSim v2.2.0
ss_int_ = ss.dtypes.IntType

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
        super().__init__()
        self.default_pars(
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
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as a continuous function
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' or 'medium dose' mean & std duration parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether to use the 'medium dose' or 'high dose' mean & std duration parameters for prepatent duration distribution.

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],                # Age at vaccination bins
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],                     # Duration of fixed immunity in days, one value per age bin of interest
            immunity_decay=[505.27, 505.27, 505.27, 505.27],                # Decay time constant, in days, one value per age bin of interest
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],                # Maximum protection at t=0 of receiving a vaccine

            # Infected/Diseased stage, (acute and subclinical)
            p_acute=ss.bernoulli(p=0.16),  # Prob of becoming acute
            # Age-dependent acute and subclinical duration distribution parameters
            inf_dur_th_age=30.0,     # Duration of clinically diagnosable cases (acute/subclinical) age threshold.
            # For people aged less than threshold
            inf_dur_mean_le=1.172,   # Acute/subclinical duration mean if age < age_threshold, in weeks.
            inf_dur_std_le=0.483,    # Acute/subclinical duration std  if age < age_threshold, in weeks.
            # For people aged threshold value and over
            inf_dur_mean_geq=1.172,  # Acute/subclinical duration mean if age >= age_threshold, in weeks.
            inf_dur_std_geq=0.788,   # Acute/subclinical duration std if age  >= age_threshold, in weeks.
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),     #  acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base prob of becoming chronic after subclinical or acute given gallstones.
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Prob of becoming chronic carrier from acute or clinical infection modulated by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Prob of recovering from chronic state. Default 0 means everyone becomes a chronic carrier (duration of chronic state is infinite)
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks. 102 weeks is slightly over 2 years.

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.

            # Death
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute, context dependent, and by default set to something very small

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Typhoid acute infectiousness
            tpri=0.5,      # Typhoid relative (to acute) prepatent infectiousness
            tsri=1.0,      # Typhoid relative (to acute) subclinical infectiousness
            tcri=0.241,    # Typhoid relative (to acute) chronic infectiousness
            tppi=0.98,     # Decrease in susceptibility per infection (exponential decrease)
            drc_alpha=0.175,  # Parameter in the Dose Response Curve to environmental exposure
            drc_n50=1.11e6,   # Parameter in the Dose Response Curve to environmental exposure

            # ENVIRONMENT PARAMETERS
            has_environment=None,
            # Transmission parameters
            transmission=ss.Pars(
                # Behavioral interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                # Behavioral interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # Probability of infection from contact route
                # Multi-route transmission
                p_route=ss.uniform(),  # Stub for transmission route selection
            ),

            beta=None,  # Placeholder for beta as required by StarSim's networks
        )
        self.update_pars(pars, **kwargs)

        # Parameterization of prepatent duration distribution parameters (mean and std as functions of CFU dose)
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / tyd.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay / tyd.days_per_year)
        self.imm_peak = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
            # Infection life cycle states
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infectious"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),  # People are born into this state, naive and never exposed
            ss.BoolArr("prepatent", default=False, label="Prepatent"),  # Also known as exposed state (incubation stage)
            ss.BoolArr("acute", default=False, label="Acute"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # States that track immunity-related quantities or variables
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single Environmental Exposure Amount (CFUs)"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Track some probabilities
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),

            ss.FloatArr("rel_sus", default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative Transmissibility"),

            # States that track timing of events
            ss.FloatArr("ti_infected", label="Time of Infection"),
            ss.FloatArr("ti_susceptible", label="Start of Susceptible State"),
            ss.FloatArr("ti_prepatent", label="Start of Prepatent Stage"),
            ss.FloatArr("ti_subclinical", label="Start of Subclinical Stage"),
            ss.FloatArr("ti_acute", label="Start of Acute Stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.FloatArr("ti_chronic", label="Start of Chronic Stage"),
            ss.FloatArr("ti_recovered", label="Time of Recovery"),
            ss.FloatArr("ti_dead", label="Time of Death"),
        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

    def init_pre(self, sim):
        """Initialize objects and validate parameters before simulation run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation related to beta.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:

            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Typhoid does not use beta, but StarSim's networks expect it.
                # Set beta to 1.0 per time step to neutralize its effect.
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this bi-directionally to all networks
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict(
                    {k: [β, β] for k in networks.keys()}
                )

            # If beta is a dict, ensure all entries are bi-directional
            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]
        return

    def init_post(self):
        """
        Set initial values for all agent states and seed new cases if initial
        prevalence is provided.
        """
        # Move individuals from unexposed to susceptible based on probability
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std) of
        the distribution of prepatent durations.
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        return (
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["mean_dur"]["lo"],
                l2=pdpars["mean_dur"]["me"],
                l3=pdpars["mean_dur"]["hi"],
                x_12=th1,
                x_23=th2,
            ),
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1,
                x_23=th2,
            ),
        )

    @property
    def infectious(self):
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    def init_results(self):
        """
        Initialize Result objects.
        """
        super().init_results()
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, "prevalence", npts, dtype=float, scale=False, label="Prevalence"),
            ss.Result(self.name, "new_infections", npts, dtype=int, scale=True, label="New Infections"),
            ss.Result(self.name, "cum_infections", npts, dtype=int, scale=True, label="Cumulative Infections"),
            ss.Result(self.name, "new_susceptible", npts, dtype=int, scale=True, label="New Susceptible"),
            ss.Result(self.name, "new_prepatent", npts, dtype=int, scale=True, label="New Prepatent"),
            ss.Result(self.name, "new_acute", npts, dtype=int, scale=True, label="New Acute"),
            ss.Result(self.name, "cum_acute", npts, dtype=int, scale=True, label="Cumulative Acute"),
            ss.Result(self.name, "new_subclinical", npts, dtype=int, scale=True, label="New Subclinical"),
            ss.Result(self.name, "new_chronic", npts, dtype=int, scale=True, label="New Chronic"),
            ss.Result(self.name, "new_recovered", npts, dtype=int, scale=True, label="New Recovered"),
            ss.Result(self.name, "new_deaths", npts, dtype=int, scale=True, label="New Dead"),
            ss.Result(self.name, "cum_deaths", npts, dtype=int, scale=True, label="Cumulative Dead"),
        ]
        return

    def _check_betas(self):
        """Check that there's a network for each beta key."""
        # Ensure keys are lowercase
        if isinstance(self.pars.beta, dict):
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}

        # Create a mapping between beta and networks, and populate it
        betapars = self.pars.beta
        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:  # Skip if no networks
            for bkey in betapars.keys():
                orig_bkey = bkey[:]
                if bkey in netkeys:
                    betamap[bkey] = betapars[orig_bkey]
                else:
                    if 'net' not in bkey:
                        bkey += 'net'  # Add 'net' suffix if not already there
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = (
                            f'No network for beta parameter "{bkey}"; '
                            f'your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        )
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
        """
        Validate the presence and configuration of the environment module.
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            if environmental_key in demographic_modules.keys():
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
                msg = (
                    f"{environmental_key} module not found. "
                    "Will run simulation without environmental transmission."
                )
                ss.warn(msg)
        else:
            self.pars.has_environment = False
            ss.warn("No demographic modules found. Running without environmental transmission.")
        return

    # Methods that are specific to a single stage of infection
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on defined probabilities.
        """
        never_exposed = self.unexposed.uids
        sus_probs = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = sus_probs
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti  # Record the time individuals became susceptible
        return

    def update_death(self, uids):
        """Reset states for dead agents."""
        states_to_reset = [
            "susceptible",
            "infected",
            "prepatent",
            "acute",
            "subclinical",
            "chronic",
            "recovered",
        ]
        for state in states_to_reset:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    # Update progression of disease, handle transitions
    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        This method is called before propagating the infection/disease via make_new_cases().
        """
        ti = self.sim.ti  # Current timestep

        # Move individuals from unexposed to susceptible based on age and probability
        self.make_susceptible()

        # Infection life cycle or natural history flow
        self.progress_to_diseased(ti)    # Handles both acute and subclinical transitions
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    # Methods that handle transitions between states
    def progress_to_prepatent(self, ti):
        """
        Transition individuals to the prepatent (exposed) state.
        """
        susc2prep = self.prepatent & (self.ti_prepatent == ti)
        prep_uids = susc2prep.uids
        self.prepatent[prep_uids] = True
        self.susceptible[prep_uids] = False
        self.unexposed[prep_uids] = False
        self.infected[prep_uids] = True
        self.infected_ever[prep_uids] = True

        # Increment the number of infections
        self.n_infections[prep_uids] += 1.0
        self.infectiousness[prep_uids] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        """
        Progress individuals from prepatent to acute or subclinical states.
        """
        # Progress prepatent → acute
        prep2acute = self.prepatent & (self.ti_acute <= ti)
        acute_uids = prep2acute.uids
        self.acute[acute_uids] = True
        self.prepatent[acute_uids] = False
        self.infectiousness[acute_uids] = self.pars.tai

        # Progress prepatent → subclinical
        prep2subcl = self.prepatent & (self.ti_subclinical <= ti)
        subcl_uids = prep2subcl.uids
        self.subclinical[subcl_uids] = True
        self.prepatent[subcl_uids] = False
        self.infectiousness[subcl_uids] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        """
        Progress individuals from acute or subclinical states to chronic carrier state.
        """
        # Progress acute → chronic
        acu2chro = self.acute & (self.ti_chronic <= ti)
        chro_from_acute = acu2chro.uids
        self.chronic[chro_from_acute] = True
        self.acute[chro_from_acute] = False
        self.infectiousness[chro_from_acute] = self.pars.tai * self.pars.tcri

        # Progress subclinical → chronic
        sub2chro = self.subclinical & (self.ti_chronic <= ti)
        chro_from_subcl = sub2chro.uids
        self.chronic[chro_from_subcl] = True
        self.subclinical[chro_from_subcl] = False
        self.infectiousness[chro_from_subcl] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        """
        Handle deaths for individuals who are scheduled to die at the current timestep.
        """
        deaths = self.ti_dead <= ti
        dead_uids = deaths.uids
        if len(dead_uids):
            self.sim.people.request_death(dead_uids)
            self.update_death(dead_uids)
        return

    def progress_to_recovered(self, ti):
        """
        Handle recovery transitions from acute and subclinical states.
        """
        # Handle acute pathway
        acu2rec = self.acute & (self.ti_recovered <= ti)
        rec_from_acute = acu2rec.uids
        self.recovered[rec_from_acute] = True
        self.acute[rec_from_acute] = False
        self.infected[rec_from_acute] = False
        self.infectiousness[rec_from_acute] = 0.0

        # Handle subclinical pathway
        sub2rec = self.subclinical & (self.ti_recovered <= ti)
        rec_from_subcl = sub2rec.uids
        self.recovered[rec_from_subcl] = True
        self.subclinical[rec_from_subcl] = False
        self.infected[rec_from_subcl] = False
        self.infectiousness[rec_from_subcl] = 0.0

    def progress_to_susceptible(self, ti):
        """
        Transition recovered individuals back to susceptible state.
        """
        rec2suc = self.recovered & (self.ti_susceptible <= ti)
        suc_uids = rec2suc.uids
        self.susceptible[suc_uids] = True
        self.recovered[suc_uids] = False
        self.update_immunity(suc_uids)
        return

    # Methods that handle durations/duration parameters that are dependent on other variables/states
    def get_prepatent_duration_by_exposure(self, uids):
        """Get durations in number of timesteps based on CFU dose."""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep * tyd.day2year  # in years
        return sc.randround(dur_prep / dt).astype(int)  # in number of timesteps

    def get_acute_duration_by_age(self, uids):
        """
        Duration of the acute stage based on age.
        """
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu = dur_acu * tyd.day2year  # in years
        return sc.randround(dur_acu / dt).astype(int)  # in number of timesteps

    def get_subclinical_duration_by_age(self, uids):
        """
        Determine duration of the subclinical stage based on age.
        """
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl = dur_scl * tyd.day2year  # in years
        return sc.randround(dur_scl / dt).astype(int)  # in number of timesteps

    def get_wait_duration(self, uids):
        """
        Determine how many days a person in the acute stage would wait before
        seeking treatment.
        """
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / dt).astype(int)  # in number of timesteps

    def get_recovered_duration(self, uids):
        """
        Determine duration of the recovered state.
        """
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)  # duration in days
        dur_rec = dur_rec * tyd.day2year  # duration in years
        return sc.randround(dur_rec / dt).astype(int)  # in timesteps

    def get_chronic_duration(self, uids):
        """
        Determine duration of the chronic stage.
        """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week  # duration in days
        dur_chro = dur_chro * tyd.day2year  # duration in years
        return sc.randround(dur_chro / dt).astype(int)  # in timesteps

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns a mean duration parameter for every agent based on the cfu_dose they have been exposed to.
        """
        if uids is None:
            return np.array([])
        else:
            mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
            return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returns a std duration parameter for every agent based on the cfu_dose they have been exposed to.
        """
        if uids is None:
            return np.array([])
        else:
            std = module.partial_prep_dur_std(module.cfu_dose[uids])
            return np.array(std)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Simple mechanism that defines the probability of moving from the unexposed state to the susceptible state.
        By default, moves everyone to the susceptible state.
        """
        p_sus = np.ones(len(uids))
        return p_sus

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Estimate the age-dependent probability of transitioning from
        unexposed to susceptible. From Gauld et al 2018, Fig. 2B.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        
        # Calculate sigmoid probabilities
        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Scale p_cpg using the probability of having gallstones based on age and sex.
        """
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        sex_ints = sim.people.female[uids].astype(int)
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sex_ints]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Use directly p_cpg as p_chro without considering gallstones.
        """
        mpars = module.pars
        p_chro = np.full(len(uids), mpars.p_cpg)
        return p_chro

    def will_become_chronic_carrier(self, uids):
        """Determine who will become a chronic carrier."""
        return self.pars.d_chro.rvs(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the natural history for every agent that has been infected.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set timing and state for prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Set duration of prepatent state
        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        self.ti_prepatent[uids] += dur_pre

        # Determine who becomes acute or subclinical
        acu_scl = p.p_acute.rvs(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Set timing for acute and subclinical stages
        self.ti_acute[acute_uids] = ti + dur_pre[acute_uids]
        self.ti_subclinical[subcl_uids] = ti + dur_pre[subcl_uids]

        # Set timing for seeking treatment
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Determine chronic carriers from acute and subclinical
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        # Set timing for chronic state
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acute_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[subcl_uids] + dur_scl

        # Determine who recovers from chronic state
        chro2rec_uids = np.concatenate([
            acu2chro_uids[p.p_rec.rvs(acu2chro_uids)],
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        ])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Determine deaths from acute cases not becoming chronic carriers
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        dead_uids = can_die_uids[will_die]
        if len(dead_uids):
            dur_death = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_death

        # Determine recovery for non-carriers
        acu2rec_uids = can_die_uids[~will_die]
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = np.concatenate([acu2rec_uids, scl2rec_uids, chro2rec_uids])

        # Set timing for recovery
        dur_acu_rec = self.get_acute_duration_by_age(acu2rec_uids)
        dur_scl_rec = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu_rec
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl_rec

        # Set timing for susceptibility
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    # Transmission-related methods - interaction between agents and "others" or the environment
    def make_new_cases(self):
        """
        Handle transmission of pathogens and who becomes infected.
        Includes all transmission routes.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Handle multi-route transmission by sequentially processing each route.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle new cases through contact transmission.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap.get(nkey, [0, 0])
            edges = net.edges

            # Relative Transmissibility: Relevant for sources
            rel_trans = self.rel_trans * self.infectious

            for src, trg, beta in zip(edges.p1, edges.p2, nbetas):
                # Transmission of infection
                if beta == 0:
                    continue

                # Calculate response probability
                self.p_resp[trg] = (
                    (self.infectiousness[src] / self.pars.tai) *
                    rel_trans[src] *
                    ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
                )

                # Infection outcome
                p_infc = self.rel_sus[trg] * self.susceptibility[trg] * self.p_resp[trg]
                new_infections = self.pars.transmission.ppl2ppl_p_inf.rvs(trg, p=p_infc)

                # Append new cases
                infected_trg = trg[new_infections]
                new_cases.append(infected_trg)
                sources.append(src[new_infections])
                networks.append(np.full(len(infected_trg), i, dtype=ss_int_))

        # Consolidate new cases
        if new_cases:
            new_cases = np.concatenate(new_cases)
            sources = np.concatenate(sources)
            networks = np.concatenate(networks)
            # Ensure uniqueness to avoid multiple infections in the same timestep
            unique_new_cases, indices = np.unique(new_cases, return_index=True)
            unique_sources = sources[indices]
            unique_networks = networks[indices]
        else:
            unique_new_cases = np.array([], dtype=int)
            unique_sources = np.array([], dtype=int)
            unique_networks = np.array([], dtype=int)

        if len(unique_new_cases):
            # Assign a high CFU dose for contact-transmitted infections
            self.cfu_dose[unique_new_cases] = self.pars.cfu_me_hi * 1.1
            self.set_prognoses(unique_new_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[unique_new_cases] = tyd.TransmissionRoute.CONTACT.value

        return unique_new_cases, unique_sources, unique_networks

    def make_new_cases_environmental(self):
        """
        Handle new cases through environmental transmission.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        if n_agents == 0:
            return []

        exposure_volume = 1.0 / n_agents  # Distribute CFUs proportionally
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Identify susceptible individuals adjusted by relative susceptibility
        susc = self.susceptible * self.rel_sus
        susc_uids = susc.uids

        if len(susc_uids) == 0:
            return []

        # Exposure: Calculate exposure amounts
        self.exposure_amount[susc_uids] = (
            (env_trans_pars.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate CFU dose per exposure
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Infection: Determine who gets infected based on dose-response
        got_infected = trans_pars.env2ppl_p_inf.rvs(susc_uids, p=self.infection_prob_function_env(self, self.sim, susc_uids))
        new_cases = susc_uids[got_infected]

        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Update environmental CFU concentration
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        effective_shedding = (
            (env_trans_pars.shedding_rate / tyd.day2year) * dt
        )
        current_level = (environment.sv.cfu_conc[ti] * environment.pars.volume) + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Calculate the probability of infection for the environmental route.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - np.power(
            1.0 - (module.rel_sus[uids] * module.susceptibility[uids] * p_resp),
            module.n_exposures[uids]
        )
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Calculate the probability of infection for the contact route.
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return p_infc

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-dependent mean of the distribution of durations of the
        acute or subclinical stage. Assumes a lognormal_ex distribution.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        ages = sim.people.age[uids]
        mean_arr = np.where(ages < th_age, module.pars.inf_dur_mean_le, module.pars.inf_dur_mean_geq)
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent standard deviation of the distribution of durations of the
        acute or subclinical stage. Assumes a lognormal_ex distribution.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        ages = sim.people.age[uids]
        std_arr = np.where(ages < th_age, module.pars.inf_dur_std_le, module.pars.inf_dur_std_geq)
        return std_arr

    def update_immunity(self, uids):
        """
        Update susceptibility due to acquired immunity following infection.
        """
        # TPPI: Typhoid Protection Per Infection
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        # Potential place to add immunity waning mechanisms
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve to calculate the probability of infection based on CFU dose.
        """
        p_response = 1.0 - np.power(
            1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50),
            -self.pars.drc_alpha
        )
        return p_response

    def update_results(self):
        """
        Update simulation results at the current timestep.
        """
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)
        if n_alive == 0:
            prevalence = 0.0
        else:
            prevalence = self.infected.sum() / n_alive
        res.prevalence[ti] = prevalence

        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (self.n_initial_cases if ti == 0 else 0)
        res.cum_infections[ti] = res.new_infections[:ti+1].sum()

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = res.new_acute[:ti+1].sum()
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = res.new_deaths[:ti+1].sum()
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.

    Implements specific age milestones where proportions of the population move
    from unexposed to susceptible.

    Args:
        module: a StarSim (disease) Module
        sim: the StarSim Sim object (fully initialized)
        uids: the uids of the eligible people

    Returns:
        p_sus (array): array of probabilities for every agent in uids.
    """

    p_sus = np.zeros(len(uids))

    # Age milestones in years
    age_milestones = {
        0.5: module.pars.p_unexp2sus_6m,  # 6 months
        3.0: module.pars.p_unexp2sus_3y,  # 3 years
        6.0: module.pars.p_unexp2sus_6y,  # 6 years
    }

    for age_anniv, p_transition in age_milestones.items():
        became_anniv = _detect_age_anniversary(sim, age_anniv)
        anniv_uids = uids[became_anniv]
        p_sus[became_anniv] = p_transition.rvs(anniv_uids).astype(float)

    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect individuals who have crossed a specific age anniversary.

    Args:
        sim: the StarSim Sim object
        age_anniversary (float): The age milestone to detect (in years)

    Returns:
        reached_anniv (bool): Boolean array indicating who reached the anniversary.
    """
    reached_anniv = ((sim.people.age - sim.dt) < age_anniversary) & (sim.people.age >= age_anniversary)
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect individuals who had their birthdays in the current timestep.
    Assumes the timestep dt is ≤ 1 year.

    Args:
        sim: the StarSim Sim object

    Returns:
        had_bday (bool): Boolean array indicating who had a birthday.
    """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = (current_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Args:
        age_bin_edges (np.ndarray): The edges of the age bins. Should be in ascending order.
        par_bin_values (np.ndarray): The parameter values assigned to each age bin.
                                      Length should be len(age_bin_edges) - 1.

    Returns:
        age_bin_function (callable): A function that takes an age array
                                     and returns the parameter values for the corresponding bins.
    """
    def age_stratified_parameter(age):
        bin_indices = np.digitize(age, age_bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_indices]

    return age_stratified_parameter
