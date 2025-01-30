
"""
Typhoid model for starsim v2.2.0.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# Update dtype reference
ss_int_ = np.int32  # Assuming int32 is appropriate; adjust if starsim v2.2.0 uses a different int type

# The disease module
__all__ = ["Typhoid"]
# Context-specific functions that can be used as parameters of the Typhoid module
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]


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

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' or 'medium dose' parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether to use the 'medium dose' or 'high dose' parameters for prepatent duration distribution.

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],                # Age at vaccination bins
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],                     # Duration of fixed immunity in days, one value per age bin
            immunity_decay=[505.27, 505.27, 505.27, 505.27],                 # Decay time constant, in days, one value per age bin
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],                 # Maximum protection at t=0 of receiving a vaccine

            # Infected/Diseased stage, (acute and subclinical)
            p_acute=ss.bernoulli(p=0.16),  # Probability of becoming acute
            # Age-dependent acute and subclinical duration distribution parameters
            inf_dur_th_age=30.0,     # Duration of clinically diagnosable cases (acute/subclinical) age threshold.
            # For people aged less than threshold
            inf_dur_mean_le=1.172,   # Acute/subclinical duration mean if age < age_threshold, in weeks.
            inf_dur_std_le=0.483,    # Acute/subclinical duration std if age < age_threshold, in weeks.
            # For people aged threshold value and over
            inf_dur_mean_geq=1.172,  # Acute/subclinical duration mean if age >= age_threshold, in weeks.
            inf_dur_std_geq=0.788,   # Acute/subclinical duration std if age >= age_threshold, in weeks.
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),     # Acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base probability of becoming chronic after subclinical or acute given gallstones.
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Probability of becoming chronic carrier modulated by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),               # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Probability of recovering from chronic state. Default 0 means everyone becomes a chronic carrier
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks. 102 weeks is slightly over 2 years.

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.

            # Death
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute, context dependent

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
                # Behavioural interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                # Behavioural interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # Probability of infection via contact
                # Multiroute transmission
                p_route=ss.uniform()  # Placeholder for transmission route selection
            ),

            beta=None,  # Placeholder for starsim's beta parameter
        )
        self.update_pars(pars, **kwargs)

        # Parameterization of prepatent duration distribution parameters based on CFU dose
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / typhoidsim.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_decay / typhoidsim.days_per_year
        )
        self.imm_peak = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_max_acq_response
        )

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
            # and depend on infection states
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single Environmental Exposure Amount (CFUs)"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Track some probabilities; some are not used now but will become important in multi-route transmission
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
        self.rng_target = np.random.default_rng()  # Update RNG initialization if starsim v2.2.0 has specific RNG handling
        self.rng_source = np.random.default_rng()

        self.n_initial_cases = None

    def init_pre(self, sim):
        """Initialise objects and validate parameters before simulation run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:

            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(list(self.pars.keys()))}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Typhoid does not use beta, but starsim's networks expect this parameter to exist.
                # Set beta to be 1.0 per time step.
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this bi-directionally to all networks
            if isinstance(self.pars.beta, (int, float)):
                β = self.pars.beta
                self.pars.beta = {k: [β, β] for k in networks.keys()}

            # If beta is a dict, ensure all entries are bi-directional
            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if isinstance(β, (int, float)):
                        self.pars.beta[k] = [β, β]
        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if initial
        prevalence is provided.
        """
        # Move unexposed individuals to susceptible based on probability
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0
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
        Initialise Result objects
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
        """Check that there's a network for each beta key"""
        # Ensure keys are lowercase
        if isinstance(self.pars.beta, dict):
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}

        # Create a mapping between beta and networks, and populate it
        betapars = self.pars.beta
        betamap = sc.ObjDict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:  # Skip if no networks
            for bkey in betapars.keys():
                orig_bkey = bkey
                if bkey in netkeys:
                    betamap[bkey] = betapars[orig_bkey]
                else:
                    if not bkey.endswith('net'):
                        bkey += 'net'  # Add 'net' suffix if not already there
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = f'No network for beta parameter "{bkey}"; your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
        """
        Validate environment
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            if environmental_key in demographic_modules:
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
                msg = f"{environmental_key} module not found. Will run simulation without environmental transmission."
                ss.warn(msg)
        else:
            self.pars.has_environment = False
            msg = f"{environmental_key} module not found. Will run simulation without environmental transmission."
            ss.warn(msg)
        return

    # Methods specific to a single stage of infection
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on probability.
        """
        never_exposed = self.unexposed.uids
        susceptible_flags = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = susceptible_flags
        self.unexposed[never_exposed] = ~susceptible_flags
        self.ti_susceptible[never_exposed] = self.sim.ti  # Save the timing people became susceptible
        return

    def update_death(self, uids):
        """Reset states for dead agents"""
        for state in [
            "susceptible",
            "infected",
            "prepatent",
            "acute",
            "subclinical",
            "chronic",
            "recovered",
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    # Update progression of disease, handle transitions
    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        This method is called before propagating the infection/disease via make_new_cases()
        """
        ti = self.sim.ti  # Current timestep

        # Move unexposed individuals to susceptible based on probability
        self.make_susceptible()

        # Age-based susceptibility in children <= 6 years old
        # Uncomment and implement if needed
        # self.increase_childhood_susceptibility()

        # Handle transitions between disease states
        self.progress_to_diseased(ti)   # Both acute and subclinical
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    # Methods that handle transitions between states
    def progress_to_prepatent(self, ti):
        susceptible_to_prep = self.prepatent & (self.ti_prepatent == ti)
        uids = susceptible_to_prep.uids
        if uids.size > 0:
            self.prepatent[uids] = True
            self.susceptible[uids] = False
            self.unexposed[uids] = False
            self.infected[uids] = True
            self.infected_ever[uids] = True
            self.n_infections[uids] += 1.0
            self.infectiousness[uids] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        # Progress prepatent -> acute
        prep_to_acute = self.prepatent & (self.ti_acute <= ti)
        acute_uids = prep_to_acute.uids
        if acute_uids.size > 0:
            self.acute[acute_uids] = True
            self.prepatent[acute_uids] = False
            self.infectiousness[acute_uids] = self.pars.tai

        # Progress prepatent -> subclinical
        prep_to_subcl = self.prepatent & (self.ti_subclinical <= ti)
        subcl_uids = prep_to_subcl.uids
        if subcl_uids.size > 0:
            self.subclinical[subcl_uids] = True
            self.prepatent[subcl_uids] = False
            self.infectiousness[subcl_uids] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        # Progress acute -> chronic
        acute_to_chro = self.acute & (self.ti_chronic <= ti)
        chro_from_acute = acute_to_chro.uids
        if chro_from_acute.size > 0:
            self.chronic[chro_from_acute] = True
            self.acute[chro_from_acute] = False
            self.infectiousness[chro_from_acute] = self.pars.tai * self.pars.tcri

        # Progress subclinical -> chronic
        subcl_to_chro = self.subclinical & (self.ti_chronic <= ti)
        chro_from_subcl = subcl_to_chro.uids
        if chro_from_subcl.size > 0:
            self.chronic[chro_from_subcl] = True
            self.subclinical[chro_from_subcl] = False
            self.infectiousness[chro_from_subcl] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        # Trigger deaths
        deaths = self.ti_dead <= ti
        dead_uids = deaths.uids
        if dead_uids.size > 0:
            self.update_death(dead_uids)
            self.sim.people.request_death(dead_uids)
        return

    def progress_to_recovered(self, ti):
        # Handle acute pathway recovery
        acute_to_rec = self.acute & (self.ti_recovered <= ti)
        rec_from_acute = acute_to_rec.uids
        if rec_from_acute.size > 0:
            self.recovered[rec_from_acute] = True
            self.acute[rec_from_acute] = False
            self.infected[rec_from_acute] = False
            self.infectiousness[rec_from_acute] = 0.0

        # Handle subclinical pathway recovery
        subcl_to_rec = self.subclinical & (self.ti_recovered <= ti)
        rec_from_subcl = subcl_to_rec.uids
        if rec_from_subcl.size > 0:
            self.recovered[rec_from_subcl] = True
            self.subclinical[rec_from_subcl] = False
            self.infected[rec_from_subcl] = False
            self.infectiousness[rec_from_subcl] = 0.0
        return

    def progress_to_susceptible(self, ti):
        # Make agents susceptible again
        rec_to_suc = self.recovered & (self.ti_susceptible <= ti)
        suc_uids = rec_to_suc.uids
        if suc_uids.size > 0:
            self.susceptible[suc_uids] = True
            self.recovered[suc_uids] = False
            self.update_immunity(suc_uids)
        return

    # Methods that handle durations/duration parameters that are dependent on other variables/states
    def get_prepatent_duration_by_exposure(self, uids):
        """Get durations in number of timesteps"""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep_years = dur_prep / tyd.days_per_year  # in years
        return sc.randround(dur_prep_years / dt).astype(int)  # in number of timesteps

    def get_acute_duration_by_age(self, uids):
        """
        Duration of the acute stage
        """
        dur_acu = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu_years = dur_acu / tyd.days_per_year  # in years
        return sc.randround(dur_acu_years / self.sim.dt).astype(int)  # in number of timesteps

    def get_subclinical_duration_by_age(self, uids):
        """
        Determine duration of the subclinical stage
        """
        dur_scl = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl_years = dur_scl / tyd.days_per_year
        return sc.randround(dur_scl_years / self.sim.dt).astype(int)

    def get_wait_duration(self, uids):
        """
        Determine how many days a person in the acute stage would wait before
        seeking treatment
        """
        dur_wait = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait_years = dur_wait / tyd.days_per_year
        return sc.randround(dur_wait_years / self.sim.dt).astype(int)

    def get_recovered_duration(self, uids):
        dur_rec = self.pars.dur_rec_dist.rvs(uids)  # duration in days
        dur_rec_years = dur_rec / tyd.days_per_year                  # duration in years
        return sc.randround(dur_rec_years / self.sim.dt).astype(int)  # duration in timesteps

    def get_chronic_duration(self, uids):
        """
        Determine duration of chronic stage
        """
        dur_chro = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week  # duration in days
        dur_chro_years = dur_chro / tyd.days_per_year        # duration in years
        return sc.randround(dur_chro_years / self.sim.dt).astype(int)  # duration in timesteps

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns a mean duration parameter for every agent based on the cfu_dose,
        they have been exposed to.
        """
        if uids is None or len(uids) == 0:
            return np.array([])
        else:
            return np.array([module.partial_prep_dur_mean(cfu) for cfu in module.cfu_dose[uids]])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returns a std duration parameter for every agent based on the cfu_dose,
        they have been exposed to.
        """
        if uids is None or len(uids) == 0:
            return np.array([])
        else:
            return np.array([module.partial_prep_dur_std(cfu) for cfu in module.cfu_dose[uids]])

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Simple (default) mechanism that defines the probability of
        moving from the unexposed state to the susceptible state.
        This mechanism moves everyone to the susceptible state.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Estimate the age-dependent probability of transitioning from
        unexposed to susceptible. From Gauld et al 2018, Fig. 2B.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        current_age = sim.people.age[uids]
        previous_age = current_age - sim.dt

        p2 = tyum.sigmoid(current_age, sat_age, slope)
        p1 = tyum.sigmoid(previous_age, sat_age, slope)

        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return p_sus

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Calculates the probability of becoming a chronic carrier based on gallstone prevalence.
        """
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        sex = sim.people.female[uids].astype(int)
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sex]
        return p_chro

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Calculates the probability of becoming a chronic carrier without considering gallstones.
        """
        mpars = module.pars
        p_chro = np.full(len(uids), mpars.p_cpg)
        return p_chro

    def will_become_chronic_carrier(self, uids):
        """Determine who will become a chronic carrier"""
        return self.pars.d_chro.rvs(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the natural history for every agent that has been infected.
        Specifically, define how long each agent will stay in each stage
        of the disease, thus define when agents transition from one stage
        to the next.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set value of states associated to being infected, and record events
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Durations returned by functions are in units of "number of timesteps"
        # Set duration of prepatent state, defining when they will progress to the next state
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Acute and Subclinical stages: Determine who will become acute and who will become subclinical
        acu_scl = p.p_acute.rvs(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Set prepatent duration of those who will become acute
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]

        # Set prepatent duration of those who will become subclinical
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # If treatment applied, set when acute cases would seek treatment
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Chronic/carrier stage: Determine who becomes a (chronic) carrier from acute and subclinical
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acute_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[subcl_uids] + dur_scl

        # Determine which carriers will recover and when
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)] | scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Death: From the acutes who do not become carriers, determine who recovers and who dies
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids, assume_unique=True)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Recovery: Get subclinical cases that recover because they won't become carriers
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids, assume_unique=True)
        will_recover_uids = np.concatenate([acu2rec_uids, scl2rec_uids, chro2rec_uids])

        # Determine when non-carriers who recover will become susceptible again
        dur_acu_rec = self.get_acute_duration_by_age(acu2rec_uids)
        dur_scl_rec = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu_rec
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl_rec

        # Handle deaths
        dead_uids = can_die_uids[will_die]
        if dead_uids.size > 0:
            dur_acu_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu_dead

        # Determine when recovered individuals become susceptible again
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec

        return

    # Transmission-related methods - interaction between agents and "else" (other agents) or the environment
    def make_new_cases(self):
        """
        Handle transmission of pathogens and determine who becomes infected,
        including all transmission routes. This method is called by the Sim object.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Allows for testing different mechanisms that handle multi-route transmission.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Add new cases through direct or contact transmission.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap.get(nkey, [0.0, 0.0])
            edges = net.edges

            # Relative Transmissibility: Relevant for sources
            rel_trans = self.rel_trans.copy()
            rel_trans &= self.infectious

            for edge in edges:
                src = edge.p1
                trg = edge.p2
                beta = nbetas[0]

                # Skip networks with no transmission
                if beta == 0:
                    continue

                # Calculate probability of response
                p_resp = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * (
                    (self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt
                )
                self.p_resp[trg] = p_resp

                # Calculate probability of infection
                p_infc = self.infection_prob_function_contact(self, self.sim, [trg])
                new_case_bool = p_infc > self.rng_target.random()

                if new_case_bool:
                    new_cases.append(trg)
                    sources.append(src)
                    networks.append(i)

        # Convert lists to arrays and ensure uniqueness
        if new_cases:
            new_cases = np.unique(np.array(new_cases))
            sources = np.array(sources)[: len(new_cases)]
            networks = np.array(networks)[: len(new_cases)]
        else:
            new_cases = np.array([], dtype=int)
            sources = np.array([], dtype=int)
            networks = np.array([], dtype=int)

        if new_cases.size > 0:
            # Set cfu_dose for new infections
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle environmental transmission:
        1. Individuals get exposed by the environment.
        2. New infections are determined based on the cfu dose received.
        3. Infectious individuals shed bacteria to the environment.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        if n_agents == 0:
            return []

        exposure_volume = 1.0 / n_agents  # Normalize exposure based on number of agents
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine susceptible individuals adjusted by relative susceptibility
        susc = self.susceptible.copy()
        susc *= self.rel_sus
        susc_uids = susc.uids

        if susc_uids.size == 0:
            return []

        # Exposure: Increase cfu doses in susceptible people by exposing them to the environment
        exposure_rate = env_trans_pars.env2ppl_exposure_rate.rvs(susc_uids.size)
        self.exposure_amount[susc_uids] = (exposure_rate / tyd.day2year) * dt  # Exposure amount
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate cfu dose per exposure
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Infection: Determine who gets infected based on dose-response
        got_infected = trans_pars.env2ppl_p_inf(self, self.sim, susc_uids)
        new_cases = susc_uids[got_infected]
        if new_cases.size > 0:
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Infectious individuals shed CFUs into the environment
        shedding_rate = env_trans_pars.shedding_rate / tyd.day2year * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * shedding_rate

        # Update environmental concentration
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Calculate the probability of infection for environmental route.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Calculate the probability of infection for contact route.
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return p_infc

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-dependent mean of the distribution of durations of the
        acute or subclinical stage. Assumes a lognormal_ex distribution.
        """
        if uids is None or len(uids) == 0:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        mean_arr = np.where(sim.people.age[uids] < th_age, module.pars.inf_dur_mean_le, module.pars.inf_dur_mean_geq)
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent standard deviation of the distribution of durations of the
        acute or subclinical stage. Assumes a lognormal_ex distribution.
        """
        if uids is None or len(uids) == 0:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        std_arr = np.where(sim.people.age[uids] < th_age, module.pars.inf_dur_std_le, module.pars.inf_dur_std_geq)
        return std_arr

    def update_immunity(self, uids):
        """
        Update susceptibility due to acquired immunity following infection.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        # Optionally, implement waning immunity here
        return

    def drc(self, cfu_dose):
        """
        Dose-response curve to environmental exposure.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)) ** (-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)
        if n_alive > 0:
            res.prevalence[ti] = np.count_nonzero(self.infected) / n_alive
        else:
            res.prevalence[ti] = 0.0

        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (self.n_initial_cases if ti == 0 else 0)
        res.cum_infections[ti] = res.new_infections[:ti + 1].sum()
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = res.new_acute[:ti + 1].sum()
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = res.new_deaths[:ti + 1].sum()
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.

    Args:
        module: a starsim (disease) Module
        sim: the starsim Sim object (fully initialized)
        uids: the uids of the eligible people

    Returns:
        p_sus (array): array of probabilities for every agent in uids.
    """

    p_sus = np.zeros(len(uids))

    # Santiago de Chile case
    _6m = 0.5  # age in years, assumes end of maternal antibodies at 6 months
    _3y = 3.0  # age in years
    _6y = 6.0  # age in years

    # Detect whether people have reached/crossed their 'age' anniversaries
    became_6m = _detect_age_anniversary(sim, uids, _6m)
    became_3y = _detect_age_anniversary(sim, uids, _3y)
    became_6y = _detect_age_anniversary(sim, uids, _6y)

    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(became_6m.sum()).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(became_3y.sum()).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(became_6y.sum()).astype(float)

    return p_sus


def _detect_age_anniversary(sim, uids, age_anniversary):
    """
    Detect people who crossed a specific age_anniversary.

    Args:
        sim: the starsim Sim object
        uids: array of user IDs
        age_anniversary: specific age to detect crossing

    Returns:
        reached_anniv (array of bool): Boolean array indicating who reached the anniversary
    """
    ages = sim.people.age[uids]
    prev_ages = ages - sim.dt
    reached_anniv = (prev_ages < age_anniversary) & (ages >= age_anniversary)
    return reached_anniv


def _detect_birthday(sim, uids):
    """
    Detect who had their birthdays. Assumes the time step dt is less than or equal to 1.

    Args:
        sim: the starsim Sim object
        uids: array of user IDs

    Returns:
        had_bday (array of bool): Boolean array indicating who had a birthday
    """
    ages = sim.people.age[uids]
    prev_ages = ages - sim.dt
    had_bday = ((ages.astype(int) - prev_ages.astype(int)) == 1)
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Args:
        age_bin_edges (list or np.ndarray): The edges of the age bins. Should be in ascending order.
        par_bin_values (list or np.ndarray): The parameter values assigned to each age bin.
            Should be of length len(age_bin_edges) - 1.

    Returns:
        age_bin_function (callable): A function that takes an age
            and returns the parameter value for the bin that the age falls into.
    """
    age_bin_edges = np.array(age_bin_edges)
    par_bin_values = np.array(par_bin_values)

    def age_stratified_parameter(age):
        bin_indices = np.digitize(age, age_bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_indices]

    return age_stratified_parameter
