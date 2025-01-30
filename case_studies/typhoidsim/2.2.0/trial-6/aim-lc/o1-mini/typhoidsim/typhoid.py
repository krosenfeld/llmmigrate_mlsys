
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
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as a continuous function
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' (for cfu_dose <= cfu_lo_me) or 'medium dose'  (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether  to use the 'medium dose' (for cfu_dose <= cfu_me_hi) or 'high dose' (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatant duration distribution.

            # Infected/Diseased stage, (acute and subclinical)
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
            # Transmission parameters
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

        # Parametrisation of prepatatent duration distribution parameters (ie, mean and std are functions of CFU dose)
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak        =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)


        # Define states
        self.define_states(
            # Infection life cycle states
            susceptible=ss.BoolArr("susceptible", default=False, label="Susceptible"),
            infected=ss.BoolArr("infected", default=False, label="Infectious"),
            unexposed=ss.BoolArr("unexposed", default=True, label="Unexposed"),  # People are born into this state, naive and never exposed
            prepatent=ss.BoolArr("prepatent", default=False, label="Prepatent"),  # Also known as exposed state (incubation stage)
            acute=ss.BoolArr("acute", default=False, label="Acute"),
            subclinical=ss.BoolArr("subclinical", default=False, label="Subclinical"),
            chronic=ss.BoolArr("chronic", default=False, label="Chronic"),
            recovered=ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            infected_ever=ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # States that track immunity-related quantities or variables
            # and depend on infection states
            n_exposures=ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),      # average number of exposures from a given source/route over the interval of one timestep (usually 1 day)
            exposure_amount=ss.FloatArr("exposure_amount", default=0.0, label="Number of Exposures"),  # average (number of exposures * volume) from a given source/route over the interval of one timestep (usually 1 day)
            cfu_dose_per_exposure=ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single environmental exposure amount (CFUs)"),
            cfu_dose=ss.FloatArr("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),      # contagion amount in number of CFUs (acquisition phase, "doses" of bacteria that the target host takes as input from sources of contagion)
            infectiousness=ss.FloatArr("infectiousness", default=0.0, label="Infectiousness"),            # average number of CFUs during different stages of the disease (infected phase, within host).
            n_infections=ss.FloatArr("n_infections", default=0.0, label="Number of Infections"),        # number of infections over the lifespan of this agent
            susceptibility=ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),  # blocking effect factor due to immunity to typhoid, value between 0 (blocking new infections) and 1 (completely vulnerable). Maybe we need a more descriptive name.
            immunity_acquired=ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),  # Acquired/evoked immune protection against infection due to vaccinations, a value between 0 and 1

            # Track some probabilities; some are not  used now but will become important in multi-route transmission
            p_resp=ss.FloatArr("p_resp", default=0.0, label="Probability of response to infection"),  # The probability of having a response to pathogens, usually a term involved in determining p_infc
            p_infc=ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),      # Track probability of infection
            p_route=ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),       # Probability to determine which route will be the route if infection
            infc_origin=ss.FloatArr("infc_origin", label="Origin of infection"),                   # Track origin of infection

            rel_sus=ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            rel_trans=ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # States that track timing of events
            ti_infected=ss.FloatArr("ti_infected", label="Time of infection"),
            ti_susceptible=ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
            ti_prepatent=ss.FloatArr("ti_prepatent", label="Start of prepatent stage"),
            ti_subclinical=ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
            ti_acute=ss.FloatArr("ti_acute", label="Start of acute stage"),
            ti_seek_trtmnt=ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ti_chronic=ss.FloatArr("ti_chronic", label="Start of chronic stage"),
            ti_recovered=ss.FloatArr("ti_recovered", label="Time of recovery"),
            ti_dead=ss.FloatArr("ti_dead", label="Time of death"),

        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if initial
        prevalence is provided.

        This function could involve passing in a full set of initial conditions,
        or using init_prev (initial prevalence), or other.
        """
        # NOTE: Typhoid assumes that all individuals are born into an
        # a class where they cannot get infected (called unexposed here) and then
        # move to the susceptible class based on some probability.

        # Determines which individuals enter the susceptible class. The age-based
        # mechanism is specified in the typhoid module parameters as
        #     p_unexp2sus = ss.bernoulli(p=self.unexp2susc_prob_gauld2018)
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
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

        return (partial(self.pars.prep_dur_fun,
                        l1=pdpars["mean_dur"]["lo"],
                        l2=pdpars["mean_dur"]["me"],
                        l3=pdpars["mean_dur"]["hi"],
                        x_12=th1, x_23=th2),
                partial(self.pars.prep_dur_fun,
                        l1=pdpars["std_dur"]["lo"],
                        l2=pdpars["std_dur"]["me"],
                        l3=pdpars["std_dur"]["hi"],
                        x_12=th1, x_23=th2))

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
                    if 'net' not in bkey:
                        bkey += 'net'  # Add 'net' suffix if not already there
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = f'No network for beta parameter "{bkey}"; your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Calculate the probability of infection for environmental route
        In EMOD (https://github.com/jgauld/DtkTrunk/blob/Typhoid-Ongoing/Eradication/IndividualTyphoid.cpp):
        NonNegativeFloat infects = 1.0f-pow( 1.0f + exposure * ( pow( 2.0f, (1/alpha) ) -1.0f )/N50, -alpha ); // Dose-response for prob of infection
        prob = 1.0f - pow(1.0f - immunity * infects * ira, number_of_exposures);
        """
        # Evoke an immunity-like response
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]  # total number of n_exposures per unit of time
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.array(p_infc)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """_
        Age-dependent mean of the distribution of durations of the
        acute or subclinical stage. Assumes a lognormal_ex distribution.
        """
        if uids is None:
            mean_arr = np.array([])
        else:
            th_age = module.pars.inf_dur_th_age
            mean_arr = np.ones(1 if isinstance(uids, int) else uids.size)
            mean_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_mean_le
            mean_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent standard deviation of the distribution of durations of the
        acute or subclinical stage. Assumes a lognormal_ex distribution.
        """
        if uids is None:
            std_arr = np.array([])
        else:
            th_age = module.pars.inf_dur_th_age
            std_arr = np.zeros(1 if isinstance(uids, int) else uids.size)
            std_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_std_le
            std_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        """
        Susceptibility die to acquired immunity following infection.
        The more infections, the lower the number.
        """
        # TPPI: Typhoid Protection Per Infection
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        # NOTE: We could add a mechanisms for immunity waning here
        return

    def drc(self, cfu_dose):
        """
        The probability of infection due to environmental exposure is mediated by
        the dose-response curve (drc), taking in the contagion population as a
        value of colony-forming units (CFU)
        and returning a probability of infection.

        Here `cfu_dose` is the CFU dose received from the environment.

        The DRC is a beta-binomial curve fitted the historical challenge
        data by QMRA (Enger, 2013), where:

        P(response) = 1- [1 + cfu_dose * (2^(1/ α)- 1)/N50] ^(-alpha)
        and self.drc() could be a method to be defined by the user.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0**(1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)) ** (-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        """
        Update the results for the current timestep.
        """
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res.prevalence[ti] = np.count_nonzero(self.infected[uids]) / n
        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (np.array(self.n_initial_cases) if ti == 0 else np.array([0.0]))
        res.cum_infections[ti] = np.sum(res['new_infections'][:ti+1])
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = np.sum(res['new_acute'][:ti+1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = np.sum(res['new_deaths'][:ti+1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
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

    age_bin_edges = np.array([0, 2, 5, 120])
    par_bin_values = np.array([904.4, 240.9, 0.0])
    age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
    age_stratified_parameter(25)  # should return 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
