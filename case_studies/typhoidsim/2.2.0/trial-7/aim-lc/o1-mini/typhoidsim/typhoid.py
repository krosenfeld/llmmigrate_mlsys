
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
        super().__init__()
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
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as s continuous function
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' (for cfu_dose <= cfu_lo_me) or 'medium dose'  (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether  to use the 'medium dose' (for cfu_dose <= cfu_me_hi) or 'high dose' (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.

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
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean_dur_function,
                                       stdev=self.inf_dur_std_dur_function),     #  acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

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
            transmission=ss.Pars(
                # Behavioural interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                # Behavioural interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # The probabilities will be updated for each agent based on the interaction with their contacts
                # Multiroute transmission
                p_route=ss.uniform()  # NOTE: currently unused, but stub for transmission route selection. See: https://github.com/starsimhub/typhoidsim/issues/102
            ),

            beta=None, # NOTE: Typhoid does not have/ does not use beta, but starsim's networks expect this parameter to exist.
                  # Its value will be updated to be dt during validation, so the net effect is a beta=1 per time step.
        )
        self.update_pars(pars, **kwargs)

        # Parametrisation of prepatant duration distribution parameters (ie, mean and std are functions of CFU dose)
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak        =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)


        # Boolean states
        self.define_states(
            # Infection life cycle states
            ss.State("susceptible", default=False, label="Susceptible"),
            ss.State("infected", default=False, label="Infectious"),
            ss.State("unexposed", default=True, label="Unexposed"),  # People are born into this state, naive and never exposed
            ss.State("prepatent", default=False, label="Prepatent"),  # Also known as exposed state (incubation stage)
            ss.State("acute", default=False, label="Acute"),
            ss.State("subclinical", default=False, label="Subclinical"),
            ss.State("chronic", default=False, label="Chronic"),
            ss.State("recovered", default=False, label="Recovered/Been Infected"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            # States that track immunity-related quantities or variables
            # and depend on infection states
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),      # average number of exposures from a given source/route over the interval of one timestep (usually 1 day)
            ss.FloatArr("exposure_amount", default=0.0, label="Exposures Amount"),  # average (number of exposures * volume) from a given source/route over the interval of one timestep (usually 1 day)
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single environmental exposure amount (CFUs)"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),      # contagion amount in number of CFUs (acquisition phase, "doses" of bacteria that the target host takes as input from sources of contagion)
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),            # average number of CFUs during different stages of the disease (infected phase, within host).
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),        # number of infections over the lifespan of this agent
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),  # blocking effect factor due to immunity to typhoid, value between 0 (blocking new infections) and 1 (completely vulnerable). Maybe we need a more descriptive name.
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),  # Acquired/evoked immune protection against infection due to vaccinations, a value between 0 and 1

            # Track some probabilities; some are not  used now but will become important in multi-route transmission
            ss.FloatArr("p_resp", default=0.0, label="Probability of response to infection"),  # The probability of having a response to pathogens, usually a term involved in determining p_infc
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),      # Track probability of infection
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),       # Probability to determine which route will be the route if infection
            ss.FloatArr("infc_origin", label="Origin of infection"),                   # Track origin of infection

            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # States that track timing of events
            ss.FloatArr("ti_infected", label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
            ss.FloatArr("ti_prepatent", label="Start of prepatent stage"),
            ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
            ss.FloatArr("ti_acute", label="Start of acute stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic", label="Start of chronic stage"),
            ss.FloatArr("ti_recovered", label="Time of recovery"),
            ss.FloatArr("ti_dead", label="Time of death"),
        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name="target")
        self.rng_source = ss.rand_raw(name="source")

        self.n_initial_cases = None

        return

    def init_pre(self, sim):
        """ Initialise objects and valid before simulation run"""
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

            if "beta" not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # NOTE: Typhoid does not have/ does not use beta, but starsim's networks
                # expect this parameter to exist. To cancel out the effect we set
                # beta to be the time step, such that when beta_per_dt is calculated
                # the effective value is 1.0
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this bi-directionally to all networks
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})

            # If beta is a dict, check all entries are bi-directional
            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]
        return

    def validate_environment(self):
        """
        Validate environment
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            try:
                if environmental_key in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{environmental_key} module not found. Will run simulation without environmental transmission."
                ss.warn(msg)
        return

    # Methods that are specific to a single stage of infection
    def make_susceptible(self):
        """
        Our model assumes all individuals are born into an unexposed, completely
        immune state and move to the susceptible class based on some probability.

        The mechanism that moves individuals from one state to the other,
        can depend on age and/or other factors.

        By default, we do not assume any age-specific structure. Thus, agents are
        born into the unexposed state and are moved immediately to the susceptible
        state.

        However, there are a couple of predefined age-specific susceptibility
        probability functions implemented:
         - unexp2sus_youth_prob_function_gauld2018()
         - unexp2sus_childhood_prob_function_gauld2018()

        These functions can be passed as arguments to the Typhoid parameter. For
        instance:

           >> p_unexp2sus=ss.bernoulli(p=unexp2sus_prob_gauld2018),
        or
           >> p_unexp2sus=ss.bernoulli(p=unexp2sus_childhood_prob_function_gauld2018),

        See Also:
        https://github.com/jgauld/DtkTrunk/blob/Typhoid-Ongoing/Eradication/SusceptibilityTyphoid.cpp
        """
        never_exposed = self.unexposed.uids
        self.susceptible.set(
            uids=never_exposed,
            new_vals=self.pars.p_unexp2sus.rvs(never_exposed)
        )
        self.unexposed.set(uids=never_exposed, new_vals=~self.susceptible[uids=never_exposed])
        self.ti_susceptible.set(uids=never_exposed, new_vals=self.sim.ti)  # Save the timing people became susceptible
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
            self.statesdict[state].set(uids=uids, new_vals=False)
            self.statesdict[f"ti_{state}"].set(uids=uids, new_vals=np.nan)
        self.statesdict["unexposed"].set(uids=uids, new_vals=False)
        return

    # Update progression of disease, handle transitions
    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        In a typical simulation flow this method is called before propagating
        the infection/disease is propagated via make_new_cases()
        """
        ti = self.sim.ti  # current timestep

        # If the population does not age, then over a long simulation, eventually all people aged 0-20 will transition to the susceptible state.
        self.make_susceptible()

        # Age-based susceptibility in children <= 6 years old
        # TODO: age-based susceptibility depends on the use-case
        # self.increase_childhood_susceptibility()

        # The infection life cycle or natural history flow
        # handles transitions between any two infection states or stages
        self.progress_to_diseased(ti)   # Both acute and subclinical
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    # Methods that handle transitions between states
    def progress_to_prepatent(self, ti):
        susc2prep = self.prepatent.filter(uids=self.ti_prepatent == ti)
        self.prepatent.set(uids=susc2prep, new_vals=True)
        self.susceptible.set(uids=susc2prep, new_vals=False)
        self.unexposed.set(uids=susc2prep, new_vals=False)
        self.infected.set(uids=susc2prep, new_vals=True)
        self.infected_ever.set(uids=susc2prep, new_vals=True)
        # N_i: number of prior infections,
        # used to determine the probability of becoming
        # infected upon exposure (1-P)**N_i,
        # that provides almost sterilising immunity
        # in hyper-endemic settings,
        # but we may want to incorporate a mechanism
        # to wane naturally acquired immunity.
        self.n_infections.set(uids=susc2prep, new_vals=self.n_infections[susc2prep] + 1.0)
        self.infectiousness.set(uids=susc2prep, new_vals=self.pars.tai * self.pars.tpri)
        return

    def progress_to_diseased(self, ti):
        # Progress prepatent -> acute
        prep2acute = self.prepatent.filter(uids=self.ti_acute <= ti)
        self.acute.set(uids=prep2acute, new_vals=True)
        self.prepatent.set(uids=prep2acute, new_vals=False)
        self.infectiousness.set(uids=prep2acute, new_vals=self.pars.tai)

        # Progress prepatent -> subclinical
        prep2subcl = self.prepatent.filter(uids=self.ti_subclinical <= ti)
        self.subclinical.set(uids=prep2subcl, new_vals=True)
        self.prepatent.set(uids=prep2subcl, new_vals=False)
        self.infectiousness.set(uids=prep2subcl, new_vals=self.pars.tai * self.pars.tsri)

    def progress_to_chronic(self, ti):
        # Progress acute -> chronic
        acu2chro = self.acute.filter(uids=self.ti_chronic <= ti)
        self.chronic.set(uids=acu2chro, new_vals=True)
        self.acute.set(uids=acu2chro, new_vals=False)
        self.infectiousness.set(uids=acu2chro, new_vals=self.pars.tai * self.pars.tcri)

        # Progress subclinical -> chronic
        scl2chro = self.subclinical.filter(uids=self.ti_chronic <= ti)
        self.chronic.set(uids=scl2chro, new_vals=True)
        self.subclinical.set(uids=scl2chro, new_vals=False)
        self.infectiousness.set(uids=scl2chro, new_vals=self.pars.tai * self.pars.tcri)
        return

    def progress_to_dead(self, ti):
        # Trigger deaths
        deaths = self.ti_dead <= ti
        dead_uids = self.infected.filter(uids=deaths)
        if len(dead_uids):
            self.sim.people.request_death(dead_uids)
        return

    def progress_to_recovered(self, ti):
        # handle acute pathway
        acu2rec = self.acute.filter(uids=self.ti_recovered <= ti)
        self.recovered.set(uids=acu2rec, new_vals=True)
        self.acute.set(uids=acu2rec, new_vals=False)
        self.infected.set(uids=acu2rec, new_vals=False)
        self.infectiousness.set(uids=acu2rec, new_vals=0.0)

        # handle subclinical pathway
        sub2rec = self.subclinical.filter(uids=self.ti_recovered <= ti)
        self.recovered.set(uids=sub2rec, new_vals=True)
        self.subclinical.set(uids=sub2rec, new_vals=False)
        self.infected.set(uids=sub2rec, new_vals=False)
        self.infectiousness.set(uids=sub2rec, new_vals=0.0)
        return

    # Methods that handle durations/duration pars that are dependent on other variables/states
    def get_prepatent_duration_by_exposure(self, uids):
        """ Get durations in number of timesteps"""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep * tyd.day2year  # in years
        return sc.randround(dur_prep / dt)  # in number of timesteps

    def get_acute_duration_by_age(self, uids):
        """
        Duration of the acute stage
        """
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu = dur_acu * tyd.day2year  # in years
        return sc.randround(dur_acu / dt)  # in number of timesteps

    def get_subclinical_duration_by_age(self, uids):
        """
        Determine duration of the sublinical stage
        """
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        """
        Determine how many days a person in the acute stage would wait before
        seeking treatment
        """
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)  # duration in days
        dur_rec = dur_rec * tyd.day2year                  # duration in years
        return sc.randround(dur_rec / dt)        # duration in integer number of timesteps

    def get_chronic_duration(self, uids):
        """
        Determine duration of chronic stage
        See: https://github.com/starsimhub/typhoidsim/issues/66
        """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week  # duration in in days
        dur_chro = dur_chro * tyd.day2year        # duration in years
        return sc.randround(dur_chro / dt)        # duration in integer number of timesteps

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
        """ Check that there's a network for each beta key """
        # Ensure keys are lowercase
        if isinstance(self.pars.beta, dict):  # TODO: check if needed
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}

        # Create a mapping between beta and networks, and populate it
        betapars = self.pars.beta
        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:  # Skip if no networks
            for bkey in betapars.keys():
                orig_bkey = bkey[:]
                if bkey in netkeys:  # TODO: CK: could tidy up logic
                    betamap[bkey] = betapars[orig_bkey]
                else:
                    if "net" not in bkey:
                        bkey += "net"  # Add 'net' suffix if not already there
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = f'No network for beta parameter "{bkey}"; your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    def consistency_checks(self):
        """ Test for consistency and any event overlaps, usually called in finalize() """
        # Implement consistency checks here if needed
        pass

    def finalize(self, verbose=False):
        """
        Check all the consistency and ensure super has already been run.
        """
        super().finalize(verbose=verbose)
        self.consistency_checks()
        return

    # External methods - basically multi-route methods that can replicate steps
    # from individual routes. Intended for easy implementation
    def make_new_cases_multiroute(self):
        """
        Handle transmission for multiple routes.
        """
        # Example implementation for multi-route transmission
        # This method can be overridden or extended based on specific multi-route logic
        pass

    def make_new_cases_single_route(self, route):
        """
        Handle transmission for a single displacement route
        """
        # Example implementation for single-route transmission
        # This method can be overridden or extended based on specific route logic
        pass

    # Calculate infection probability for different routes
    def infect_environment(self):
        """
        Transmission from environment to people
        """
        # Example implementation for environmental transmission
        new_cases = self.make_new_cases_environmental()
        return new_cases

    def infect_contact(self):
        """
        Transmission between people-to-people in direct contact
        """
        # Example implementation for contact transmission
        new_cases = self.make_new_cases_contact()
        return new_cases

    # Incorporating transmission by specific transmission sources
    def infect_route(self, route):
        """
        Transmission of a specific route of infection, allows for multiple routes of transmission
        """
        # Example implementation for specific route transmission
        new_cases = self.make_new_cases_single_route(route)
        return new_cases

    # We have hardwired to use contact first, and then environmentally
    # Handle multiple routes of transmission

    def infec_origin_histogram_stacked(self):
        """
        Plot a stacked histogram of transmission origins. See the origin of infection for each agent.
        """
        if not self.results_ready:
            msg = "Results are not ready yet, run the simulation first."
            ss.warn(msg)
            return
        # Collect all the infection origins
        origins = {}
        for route in tyd.TransmissionRoute:
            origins[route.value] = (self.infc_origin == route.value).sum()
        # Plot as a histogram
        labels, counts = zip(*origins.items())
        plt.bar(labels, counts)
        plt.xlabel("Origin of Infection")
        plt.ylabel("Number of Infections")
        plt.title("Origin of Infection Histogram")
        return

    # Integrating immunity waning
    def apply_immunity_decay(self):
        """
        Implement immunity loss over time
        """
        # Example implementation for immunity waning
        self.susceptibility *= np.exp(-self.pars.immunity_decay * self.sim.dt)
        return

    # Age-dependent behaviour
    def age_dependent_behavior(self):
        """
        Allow behaviors or interactions to be dependent on age or time.
        """
        # Implement age-dependent behavior here if needed
        pass

    # Timing adjustments for multi-route transmission
    def rescale_time_unit(self):
        """
        Rescale the time units if necessary for transmission functions.
        """
        # Implement time rescaling if necessary
        pass

    # Misc Methods
    def get_new_cases(self):
        """
        Return a list of new cases at current timestep
        """
        # Collect new cases from all routes
        new_cases = []
        for disease in self.diseases:
            new_cases += disease.make_new_cases()
        return new_cases

    def log_new_cases(self):
        """
        Log new cases as needed
        """
        # Implement logging of new cases here if needed
        pass

    # Other helper methods
    def get_duration_for_infection(self):
        """
        Get the durations of infection states based on the distribution
        """
        # Implement retrieval of infection durations based on distributions
        pass

    def get_realistic_cfu_dose(self):
        """
        Make cfu_dose_realistic depending on history (n_exposures, etc.)
        """
        # Implement realistic CFU dose calculations based on history
        pass

    def get_longterm_immunity(self):
        """
        Implement long-term immunity based on past history
        """
        # Implement long-term immunity mechanisms here if needed
        pass


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transistioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.

    Age-specific immunity. Individuals that are created through births in the model
    start out in a fully immune state. For the Santiago-site simulation,
    there are three ages that individuals can move from immune (unexposed)
    to susceptible:
     - 6 months (no children under 6 months of age can be infected).
         - Need to define the distribution parameter
             p_unexp2sus_6m=ss.bernoulli(p=0.14)
     - 3 years
         - Need to define the distribution parameter
             p_unexp2sus_3y=ss.bernoulli(p=0.29),
     - 6 years
         - Need to define the distribution parameter
            p_unexp2sus_6y=ss.bernoulli(p=0.61)

     At each of these ages, a proportion of the remaining unexposed
     population will be moved to the susceptible population determined
     by the calibrated values below

    EMOD:
    if( ( age < twenty_years_old_days ) && mod_acquire == 0 )
    {
                float lambda = IndividualHumanTyphoidConfig::typhoid_exposure_lambda;

                perc2 = 1.0f - ((twenty_years_old_days - age) / (age*lambda + twenty_years_old_days ));
                perc1 = 1.0f - ((twenty_years_old_days - (age-1)) / ((age-1)*lambda + twenty_years_old_days ));
                perc = (perc2 - perc1) / (1 - perc1); <--- probability
    }

    From Gauld 2018:
    Specifically, at each month of age a fitted curve determines the
    probability of an individual entering the susceptible class.

    But the EMOD code does not seem to assess at every month of age, rather
    at every time step of 1 day.
    """
    sat_age = module.pars.unexp2sus_saturation_age
    slope = module.pars.unexp2sus_slope
    p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
    p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
    if sim.ti == 0:
        p_sus = p2
    else:
        p_sus = ((p2 - p1) / (1.0 - p1))
    return np.array(p_sus)


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who crossed a specific age_anniversary, does not
    have to be birthday necessarily.

    Returns Boolean array
    """
    reached_anniv = (((sim.people.age - sim.dt) < age_anniversary) &
                     (sim.people.age >= age_anniversary))
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect who had their birthdays. Assumes the time step dt is less than
    or equal to 1.

    Returns Boolean array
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
        age_bin_edges (np.ndarray): The edges of the age bins. Should be in
            ascending order.
        par_bin_values (np.ndarray): The parameter values assigned to each age bin.
            Should be the of length age_bin_edges - 1.

    Returns:
        age_bin_function (callable): A function that takes an age
            and returns the parameter value for the bin that the age falls into.

    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        age_stratified_parameter(25)  # should return 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
