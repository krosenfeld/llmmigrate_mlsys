
"""
Typhoid model updated for starsim version v2.2.0.
"""

import numpy as np

import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# Update dtype references for starsim v2.2.0
ss_int_ = ss.DType.INT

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
            init_prev=ss.Distribution.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.Distribution.bernoulli(p=0.14),  # Proportion of never exposed/completely immune population at 6 months that moves to susceptible state
            p_unexp2sus_3y=ss.Distribution.bernoulli(p=0.29),  # Proportion of never exposed/completely immune population at 3 years that moves to susceptible state
            p_unexp2sus_6y=ss.Distribution.bernoulli(p=0.61),  # Proportion of never exposed/completely immune population at 6 years that moves to susceptible state

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.Distribution.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% of people are susceptible to exposure
            unexp2sus_slope=1.0,              # Slope of the sigmoid function (slope > -0.5), determines the proportion of people aged X who will be in the susceptible state

            # Prepatent stage, the parameters of the distribution of durations is CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters, in days. Stratified in 3 levels (low, medium and high)
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as a continuous function
            dur_prep_dist=ss.Distribution.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                                    stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' or 'medium dose' parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether to use the 'medium dose' or 'high dose' parameters for prepatent duration distribution.

            # IMMUNITY PARAMETERS
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],                # Age at vaccination bins
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],                     # Duration of fixed immunity in days, one value per age bin
            immunity_decay=[505.27, 505.27, 505.27, 505.27],                 # Decay time constant, in days, one value per age bin
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],                 # Maximum protection at t=0 of receiving a vaccine

            # Infected/Diseased stage, (acute and subclinical)
            p_acute=ss.Distribution.bernoulli(p=0.16),  # Probability of becoming acute
            # Age-dependent acute and subclinical duration distribution parameters
            inf_dur_th_age=30.0,     # Duration of clinically diagnosable cases (acute/subclinical) age threshold.
            # For people aged less than threshold
            inf_dur_mean_le=1.172,   # Acute/subclinical duration mean if age < age_threshold, in weeks.
            inf_dur_std_le=0.483,    # Acute/subclinical duration std if age < age_threshold, in weeks.
            # For people aged threshold value and over
            inf_dur_mean_geq=1.172,  # Acute/subclinical duration mean if age >= age_threshold, in weeks.
            inf_dur_std_geq=0.788,   # Acute/subclinical duration std if age >= age_threshold, in weeks.
            dur_inf_dist=ss.Distribution.lognorm_ex(mean=self.inf_dur_mean,
                                                   stdev=self.inf_dur_std),     # Acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.Distribution.lognorm_ex(mean=2.33219066, stdev=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base probability of becoming chronic after subclinical or acute given gallstones.
            d_chro=ss.Distribution.bernoulli(p=self.chronic_gall_prob_function),    # Probability of becoming chronic carrier from acute or clinical infection modulated by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.Distribution.bernoulli(p=0.0),           # Probability of recovering from chronic state. Default 0 means everyone becomes a chronic carrier
            dur_chro_dist=ss.Distribution.constant(v=102.0),  # Duration of chronic state, in weeks.

            # Recovered
            dur_rec_dist=ss.Distribution.constant(v=1.0),  # Duration of recovered state, in days.

            # Death
            p_death=ss.Distribution.bernoulli(p=0.01),   # Probability of dying from acute, context dependent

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
                env2ppl_p_inf=ss.Distribution.bernoulli(p=self.infection_prob_function_env),
                # Behavioural interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.Distribution.bernoulli(p=self.infection_prob_function_contact),  # Probabilities updated per agent based on interactions
                # Multiroute transmission
                p_route=ss.Distribution.uniform()  # Stub for transmission route selection
            ),

             beta=None, # Placeholder for starsim's network beta parameter
        )
        self.update_pars(pars, **kwargs)

        # Parameterization of prepatent duration distribution parameters based on CFU dose
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay / typhoidsim.days_per_year)
        self.imm_peak = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Define states using the new starsim v2.2.0 state interface
        self.add_states(
            # Infection life cycle states
            ss.BoolState("susceptible", default=False, label="Susceptible"),
            ss.BoolState("infected", default=False, label="Infectious"),
            ss.BoolState("unexposed", default=True, label="Unexposed"),  # People are born into this state, naive and never exposed
            ss.BoolState("prepatent", default=False, label="Prepatent"),  # Also known as exposed state (incubation stage)
            ss.BoolState("acute", default=False, label="Acute"),
            ss.BoolState("subclinical", default=False, label="Subclinical"),
            ss.BoolState("chronic", default=False, label="Chronic"),
            ss.BoolState("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolState("infected_ever", default=False, label="Ever Infected"),

            # States that track immunity-related quantities or variables
            # and depend on infection states
            ss.FloatState("n_exposures", default=0.0, label="Number of Exposures"),      # average number of exposures from a given source/route over the interval of one timestep (usually 1 day)
            ss.FloatState("exposure_amount", default=0.0, label="Number of Exposures"),  # average (number of exposures * volume) from a given source/route over the interval of one timestep (usually 1 day)
            ss.FloatState("cfu_dose_per_exposure", default=0.0, label="Single environmental exposure amount (CFUs)"),
            ss.FloatState("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),      # contagion amount in number of CFUs (acquisition phase, "doses" of bacteria that the target host takes as input from sources of contagion)
            ss.FloatState("infectiousness", default=0.0, label="Infectiousness"),        # average number of CFUs during different stages of the disease (infected phase, within host).
            ss.FloatState("n_infections", default=0.0, label="Number of Infections"),    # number of infections over the lifespan of this agent
            ss.FloatState("susceptibility", default=1.0, label="Susceptibility Level"),  # blocking effect factor due to immunity to typhoid, value between 0 (blocking new infections) and 1 (completely vulnerable).
            ss.FloatState("immunity_acquired", default=0.0, label="Acquired Immunity Level"),  # Acquired/evoked immune protection against infection due to vaccinations, a value between 0 and 1

            # Track some probabilities; useful for multi-route transmission
            ss.FloatState("p_resp", default=0.0, label="Probability of response to infection"),  # Probability of having a response to pathogens
            ss.FloatState("p_infc", default=0.0, label="Probability of Infection"),          # Probability of infection
            ss.FloatState("p_route", default=0.0, label="Probability Route Draw"),           # Probability to determine which route will be the route if infection
            ss.FloatState("infc_origin", default=0.0, label="Origin of infection"),         # Origin of infection

            ss.FloatState("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatState("rel_trans", default=1.0, label="Relative transmissibility"),

            # States that track timing of events
            ss.FloatState("ti_infected", default=np.nan, label="Time of infection"),
            ss.FloatState("ti_susceptible", default=np.nan, label="Start of susceptible state"),
            ss.FloatState("ti_prepatent", default=np.nan, label="Start of prepatent stage"),
            ss.FloatState("ti_subclinical", default=np.nan, label="Start of subclinical stage"),
            ss.FloatState("ti_acute", default=np.nan, label="Start of acute stage"),
            ss.FloatState("ti_seek_trtmnt", default=np.nan, label="Time to seek treatment"),
            ss.FloatState("ti_chronic", default=np.nan, label="Start of chronic stage"),
            ss.FloatState("ti_recovered", default=np.nan, label="Time of recovery"),
            ss.FloatState("ti_dead", default=np.nan, label="Time of death"),
        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.RNG(raw_name='target')
        self.rng_source = ss.RNG(raw_name='source')

        self.n_initial_cases = None

        return

    def init_pre(self, sim):
        """ Initialise objects and validate before simulation run"""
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
                # To neutralize the effect, set beta to 1 per time step.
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
        # Move individuals from unexposed to susceptible based on probability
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
        the distribution of prepatatent durations.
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
                x_23=th2
            ),
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1,
                x_23=th2
            )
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
        """ Check that there's a network for each beta key """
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
                    if not bkey.endswith('net'):
                        bkey += 'net'  # Add 'net' suffix if not present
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
                ss.logger.warning(msg)
        else:
            self.pars.has_environment = False
            msg = f"{environmental_key} module not found. Will run simulation without environmental transmission."
            ss.logger.warning(msg)
        return

    # Methods specific to a single stage of infection
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on transition probabilities.
        """
        never_exposed = self.unexposed.uids
        susceptible_flags = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = susceptible_flags
        self.unexposed[never_exposed] = ~susceptible_flags
        self.ti_susceptible[never_exposed] = self.sim.ti  # Record the time they became susceptible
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
            self.states[state][uids] = False
            self.states[f"ti_{state}"][uids] = np.nan
        self.states["unexposed"][uids] = False
        return

    # Update progression of disease, handle transitions
    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        """
        ti = self.sim.ti  # current timestep

        # Move individuals from unexposed to susceptible based on age and probability
        self.make_susceptible()

        # Handle disease progression
        self.progress_to_diseased(ti)   # Progress from prepatent to acute/subclinical
        self.progress_to_chronic(ti)    # Progress to chronic if applicable
        self.progress_to_recovered(ti)  # Handle recovery from acute/subclinical
        self.progress_to_susceptible(ti)  # Transition recovered to susceptible
        self.progress_to_dead(ti)        # Handle deaths
        return

    # Methods that handle transitions between states
    def progress_to_prepatent(self, ti):
        susc2prep_uids = self.prepatent.uids & (self.ti_prepatent == ti)
        self.prepatent[susc2prep_uids] = True
        self.susceptible[susc2prep_uids] = False
        self.unexposed[susc2prep_uids] = False
        self.infected[susc2prep_uids] = True
        self.infected_ever[susc2prep_uids] = True
        self.n_infections[susc2prep_uids] += 1.0
        self.infectiousness[susc2prep_uids] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        # Progress prepatent -> acute
        prep2acute_uids = self.prepatent.uids & (self.ti_acute <= ti)
        self.acute[prep2acute_uids] = True
        self.prepatent[prep2acute_uids] = False
        self.infectiousness[prep2acute_uids] = self.pars.tai

        # Progress prepatent -> subclinical
        prep2subcl_uids = self.prepatent.uids & (self.ti_subclinical <= ti)
        self.subclinical[prep2subcl_uids] = True
        self.prepatent[prep2subcl_uids] = False
        self.infectiousness[prep2subcl_uids] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        # Progress acute -> chronic
        acu2chro_uids = self.acute.uids & (self.ti_chronic <= ti)
        self.chronic[acu2chro_uids] = True
        self.acute[acu2chro_uids] = False
        self.infectiousness[acu2chro_uids] = self.pars.tai * self.pars.tcri

        # Progress subclinical -> chronic
        sub2chro_uids = self.subclinical.uids & (self.ti_chronic <= ti)
        self.chronic[sub2chro_uids] = True
        self.subclinical[sub2chro_uids] = False
        self.infectiousness[sub2chro_uids] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        # Trigger deaths
        deaths_uids = self.ti_dead <= ti
        if np.any(deaths_uids):
            dead_agents = self.uids[deaths_uids]
            self.sim.people.request_death(dead_agents)
        return

    def progress_to_recovered(self, ti):
        # Handle acute pathway
        acu2rec_uids = self.acute.uids & (self.ti_recovered <= ti)
        self.recovered[acu2rec_uids] = True
        self.acute[acu2rec_uids] = False
        self.infected[acu2rec_uids] = False
        self.infectiousness[acu2rec_uids] = 0.0

        # Handle subclinical pathway
        sub2rec_uids = self.subclinical.uids & (self.ti_recovered <= ti)
        self.recovered[sub2rec_uids] = True
        self.subclinical[sub2rec_uids] = False
        self.infected[sub2rec_uids] = False
        self.infectiousness[sub2rec_uids] = 0.0

    def progress_to_susceptible(self, ti):
        # Make agents susceptible again
        rec2suc_uids = self.recovered.uids & (self.ti_susceptible <= ti)
        self.susceptible[rec2suc_uids] = True
        self.recovered[rec2suc_uids] = False
        self.update_immunity(rec2suc_uids)
        return

    # Methods that handle durations/duration pars that are dependent on other variables/states
    def get_prepatent_duration_by_exposure(self, uids):
        """ Get durations in number of timesteps"""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep * tyd.day2year  # in years
        return sc.randround(dur_prep / dt).astype(int)  # in number of timesteps

    def get_acute_duration_by_age(self, uids):
        """
        Duration of the acute stage
        """
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu = dur_acu * tyd.day2year  # in years
        return sc.randround(dur_acu / dt).astype(int)  # in number of timesteps

    def get_subclinical_duration_by_age(self, uids):
        """
        Determine duration of the subclinical stage
        """
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / dt).astype(int)

    def get_wait_duration(self, uids):
        """
        Determine how many days a person in the acute stage would wait before
        seeking treatment
        """
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / dt).astype(int)

    def get_recovered_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)  # duration in days
        dur_rec = dur_rec * tyd.day2year                  # duration in years
        return sc.randround(dur_rec / dt).astype(int)        # duration in timesteps

    def get_chronic_duration(self, uids):
        """
        Determine duration of chronic stage
        """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week  # duration in days
        dur_chro = dur_chro * tyd.day2year        # duration in years
        return sc.randround(dur_chro / dt).astype(int)        # duration in timesteps

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns a mean duration parameter for every agent based on the cfu_dose,
        they have been exposed to. Assumes the parameter will be used by a
        lognormal_ex distribution.
        """
        if uids is None or len(uids) == 0:
            return np.array([])
        mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
        return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returns a stdev duration parameter for every agent based on the cfu_dose,
        they have been exposed to. Assumes the parameter will be used by a
        lognormal_ex distribution.
        """
        if uids is None or len(uids) == 0:
            return np.array([])
        std = module.partial_prep_dur_std(module.cfu_dose[uids])
        return np.array(std)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Simple (default) mechanism that defines the probability of
        moving from the unexposed stat to the susceptible state.
        This mechanism moves everyone to the susceptible state.
        """
        p_sus = np.ones(len(uids))
        return p_sus

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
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
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        ages = sim.people.age[uids]
        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = ((p2 - p1) / (1.0 - p1))
        return p_sus

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Assumes gallstone probabilities and prevalence are defined.
        This scales p_cpg using prob of having gallstones and gallstone prevalence.
        """
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        sexes = sim.people.female[uids].astype(int)
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sexes]
        return p_chro

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Does not use gallstone probabilities and prevalence.
        Uses directly p_cpg as p_chro.

        Useful when gallstone distributions are unavailable or to simplify calibration.
        """
        mpars = module.pars
        p_chro = mpars.p_cpg
        return np.full(len(uids), p_chro)

    def will_become_chronic_carrier(self, uids):
        """Determine who will become a chronic carrier"""
        return self.pars.d_chro.rvs(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the natural history for every agent that has been infected.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set infection states and timestamps
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Set duration of prepatent state
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Determine who becomes acute or subclinical
        acu_scl = p.p_acute.rvs(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Set prepatent duration for acute
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]

        # Set prepatent duration for subclinical
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # Set time to seek treatment for acute cases
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Determine chronic carriers from acute and subclinical
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acute_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[subcl_uids] + dur_scl

        # Determine recovery from chronic carriers
        chro2rec_uids = np.concatenate([
            acu2chro_uids[p.p_rec.rvs(acu2chro_uids)],
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        ])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Handle deaths from acute cases that do not become chronic carriers
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Handle recovery from subclinical cases that do not become chronic carriers
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = np.concatenate([
            acu2rec_uids,
            scl2rec_uids,
            chro2rec_uids
        ])

        # Set recovery times
        dur_acu_rec = self.get_acute_duration_by_age(acu2rec_uids)
        dur_scl_rec = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu_rec
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl_rec

        # Handle deaths
        dead_uids = can_die_uids[will_die]
        if len(dead_uids) > 0:
            dur_acu_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu_dead

        # Set susceptibility times for recovered individuals
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    # Transmission-related methods - interaction between agents and "others" or the environment
    def make_new_cases(self):
        """
        Handle transmission of pathogens and who becomes infected,
        including all transmission routes.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Handle sequential transmission routes.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle new cases through contact transmission route.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap.get(nkey, [0.0, 0.0])  # Default to 0 if not found
            edges = net.edges

            # Relative Transmissibility: Relevant for sources
            rel_trans = self.rel_trans.rvs(self.infectious.uids)

            for src, trg, beta in zip(edges.p1, edges.p2, nbetas):
                # Skip networks with no transmission
                if beta == 0:
                    continue

                # Calculate response probability
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

                # Calculate infection probability
                self.p_infc[trg] = self.rel_sus.rvs(trg) * self.susceptibility.rvs(trg) * self.p_resp.rvs(trg)
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf.rvs(trg)

                # Append new cases
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.sum(new_cases_bool), dtype=ss_int_, fill_value=i))

        # Consolidate new cases
        if len(new_cases) > 0 and len(sources) > 0:
            new_cases = np.concatenate(new_cases)
            sources = np.concatenate(sources)
            networks = np.concatenate(networks)
            unique_cases, inds = np.unique(new_cases, return_index=True)
            sources = sources[inds]
            networks = networks[inds]
        else:
            unique_cases = np.array([], dtype=int)
            sources = np.array([], dtype=int)
            networks = np.array([], dtype=int)

        if len(unique_cases) > 0:
            # Set cfu_dose for new infections
            self.cfu_dose[unique_cases] = self.pars.cfu_me_hi * 1.1  # High dose
            self.set_prognoses(unique_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[unique_cases] = tyd.TransmissionRoute.CONTACT.value

        return unique_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle new cases through environmental transmission route.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)  # Current number of alive agents
        exposure_volume = 1.0 / n_agents if n_agents > 0 else 0  # Prevent division by zero
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine susceptible individuals adjusted by relative susceptibility
        susc = self.susceptible.rvs() * self.rel_sus.rvs()
        susc_uids = np.where(susc)[0]

        if len(susc_uids) == 0:
            return []

        # EXPOSURE: Increase cfu doses in susceptible people by exposing them to the environment
        self.exposure_amount[susc_uids] = ((env_trans_pars.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year) * dt)
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate CFU dose per exposure
        self.cfu_dose_per_exposure[susc_uids] = environment.state_values['cfu_conc'][ti - 1] * exposure_volume * env_trans_pars.rel_trans

        # INFECTION: Calculate probability of infection using dose-response curve
        self.p_resp[susc_uids] = self.drc(self.cfu_dose_per_exposure[susc_uids])
        self.p_infc[susc_uids] = 1.0 - (1.0 - self.rel_sus.rvs(susc_uids) * self.susceptibility.rvs(susc_uids) * self.p_resp[susc_uids]) ** self.n_exposures[susc_uids]
        got_infected = trans_pars.env2ppl_p_inf.rvs(susc_uids, self.p_infc[susc_uids])

        new_cases = susc_uids[got_infected]

        if len(new_cases) > 0:
            # Set cfu_dose based on exposure
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # SHEDDING: Transmission from people to environment
        effective_shedding = (env_trans_pars.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans.rvs(self.infected.uids) * self.infectiousness.rvs(self.infected.uids)).sum()
        current_level = environment.state_values['cfu_conc'][ti] * environment.pars.volume + shedded_cfu * effective_shedding

        # Update environmental CFU concentration
        environment.state_values['cfu_conc'][ti] = current_level / environment.pars.volume
        environment.state_values['cfu_conc_buffer'][(ti + 1) % environment.buffer_isteps] = environment.state_values['cfu_conc'][ti]
        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Calculate the probability of infection for the environmental route.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus.rvs(uids) * module.susceptibility.rvs(uids) * p_resp) ** module.n_exposures.rvs(uids)
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """Calculate the probability of infection for the contact route."""
        p_infc = module.rel_sus.rvs(uids) * module.susceptibility.rvs(uids) * module.p_resp.rvs(uids)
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
        ages = sim.people.age[uids]
        mean_arr = np.where(ages < th_age, module.pars.inf_dur_mean_le, module.pars.inf_dur_mean_geq)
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
        ages = sim.people.age[uids]
        std_arr = np.where(ages < th_age, module.pars.inf_dur_std_le, module.pars.inf_dur_std_geq)
        return std_arr

    def update_immunity(self, uids):
        """
        Update susceptibility due to acquired immunity following infection.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections.rvs(uids)
        # Optionally, add immunity waning mechanisms here
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve: Calculates the probability of infection based on CFU dose.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)) ** (-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        """Update all results at the current timestep."""
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res['n_infected'][ti] / n_alive if n_alive > 0 else 0
        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (self.n_initial_cases if ti == 0 else 0)
        res.cum_infections[ti] = np.sum(res['new_infections'][:ti + 1])
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = np.sum(res['new_acute'][:ti + 1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = np.sum(res['new_deaths'][:ti + 1])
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
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)
    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who crossed a specific age_anniversary, does not
    have to be birthday necessarily.

    Args:
        sim: the starsim Sim object
        age_anniversary (float): age in years to detect crossing

    Returns:
        reached_anniv (array of bool): Boolean array indicating who reached the anniversary
    """
    prev_age = sim.people.age - sim.dt
    current_age = sim.people.age
    reached_anniv = (prev_age < age_anniversary) & (current_age >= age_anniversary)
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect who had their birthdays. Assumes the time step dt is less than
    or equal to 1 year.

    Args:
        sim: the starsim Sim object

    Returns:
        had_bday (array of bool): Boolean array indicating who had a birthday
    """
    prev_int_age = np.floor(sim.people.age - sim.dt).astype(int)
    current_int_age = np.floor(sim.people.age).astype(int)
    had_bday = (current_int_age - prev_int_age) == 1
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

    Example:
        age_bin_edges = [0, 2, 5, 120]
        par_bin_values = [904.4, 240.9, 0.0]
        age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        age_stratified_parameter(25)  # returns 0.0
    """
    age_bin_edges = np.array(age_bin_edges)
    par_bin_values = np.array(par_bin_values)

    def age_stratified_parameter(ages):
        bin_indices = np.digitize(ages, age_bin_edges) - 1
        # Ensure bin_indices are within valid range
        bin_indices = np.clip(bin_indices, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_indices]

    return age_stratified_parameter
