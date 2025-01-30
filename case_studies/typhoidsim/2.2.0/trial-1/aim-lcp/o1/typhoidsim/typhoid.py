"""
Typhoid model, refactored for updated Starsim compatibility. 
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

ss_int_ = ss.dtypes.int

__all__ = [
    "Typhoid",
    "unexp2sus_childhood_prob_function_gauld2018",
]


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who crossed a specific age_anniversary, does not
    have to be a birthday necessarily.

    Returns a boolean array.
    """
    prev_age = sim.people.age - sim.pars.dt
    curr_age = sim.people.age
    reached_anniv = ((prev_age < age_anniversary) & (curr_age >= age_anniversary))
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect who had their birthdays. Assumes the time step dt ≤ 1.

    Returns a boolean array.
    """
    prev_int_age = (sim.people.age - sim.pars.dt).astype(int)
    current_int_age = sim.people.age.astype(int)
    had_bday = (current_int_age - prev_int_age) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        age_strat_param = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        age_strat_param(25)  # returns 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning
    from unexposed to susceptible. From Gauld et al. 2018, Fig. 2B.

    In the Santiago context, individuals move from unexposed
    to susceptible at ages ~6 months, 3 years, and 6 years.
    """
    p_sus = np.zeros(len(uids))

    # Example child ages for transitions
    _6m = 0.5  # years
    _3y = 3.0
    _6y = 6.0

    # Detect who just reached these ages
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    # Assign transition probabilities
    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)
    return p_sus


class Typhoid(ss.Disease):
    """
    A Disease module modeling Typhoid fever, including a simple
    environmental route component.
    """

    #################################################################
    # Helper properties for the new Starsim structure
    #################################################################

    @property
    def ti(self):
        """Short-cut to the simulation's time index."""
        return self.sim.ti

    @property
    def dt(self):
        """Shortcut to the simulation's time step."""
        return self.sim.t.dt

    #################################################################
    # Initialization
    #################################################################

    def __init__(self, pars=None, *args, **kwargs):
        """
        Initialize Typhoid with default parameters and states.
        """
        super().__init__()
        # Set default parameters
        self.default_pars(
            # Initial prevalence
            init_prev=ss.bernoulli(p=0.005),

            # Probability of unexposed -> susceptible, by age or otherwise
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(
                mean=self.prepatent_mean_dur_function,
                stdev=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infectious/diseased stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean, stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Chronic
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),  # weeks

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # days

            # Death from acute
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,   # repeated infections => less susceptible
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),  # Not used yet
            ),
            beta=None,  # Overwritten for networks. Must exist for SS networks but not used by Typhoid.
        )
        self.update_pars(pars, **kwargs)

        # Precompute partial functions for prepatent params
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Immunity param stratification
        p = self.pars
        p.immunity_age_bins = np.array(p.immunity_age_bins, dtype=float)
        p.immunity_fixed_dur = np.array(p.immunity_fixed_dur, dtype=float)
        p.immunity_decay = np.array(p.immunity_decay, dtype=float)
        p.immunity_max_acq_response = np.array(p.immunity_max_acq_response, dtype=float)
        self.imm_fixed_dur = stratify_parameter_by_age(
            p.immunity_age_bins,
            p.immunity_fixed_dur / typhoidsim.days_per_year,
        )
        self.imm_waning_time = stratify_parameter_by_age(
            p.immunity_age_bins,
            p.immunity_decay / typhoidsim.days_per_year,
        )
        self.imm_peak = stratify_parameter_by_age(
            p.immunity_age_bins,
            p.immunity_max_acq_response,
        )

        # Define states
        self.add_states(
            # Stages
            ss.State("susceptible", default=False, label="Susceptible"),
            ss.State("infected", default=False, label="Infectious"),
            ss.State("unexposed", default=True, label="Unexposed"),
            ss.State("prepatent", default=False, label="Prepatent"),
            ss.State("acute", default=False, label="Acute"),
            ss.State("subclinical", default=False, label="Subclinical"),
            ss.State("chronic", default=False, label="Chronic"),
            ss.State("recovered", default=False, label="Recovered"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            # Immunity states
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Dose per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="CFU Dose"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Immunity Acquired"),
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Infection Origin"),

            # Required by starsim for InfectiousDisease
            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # Timers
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

        # For CRN safety in adjacency-based transmissions
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')
        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """
        Called once, after the sim is created and before the run starts.
        Good place to validate parameters or rename them.
        """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def init_post(self):
        """
        Called after sim initialization is complete and People are created.
        Set initial states, e.g. unexposed vs. susceptible.
        Then seed initial infections.
        """
        super().init_post()

        # Make individuals susceptible if needed
        self.make_susceptible()

        # Seed initial infection
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
        else:
            # Only those who are susceptible can become infected initially
            sus_uids = self.susceptible.uids
            initial_cases = self.pars.init_prev.filter(sus_uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent()
            self.n_initial_cases = len(initial_cases)
        return

    #################################################################
    # Step methods: run each step of the simulation
    # step_state() => handle transitions
    # step()       => handle new transmissions
    # step_die()   => handle final changes for any agents that die
    #################################################################

    def step_state(self):
        """
        Carry out transitions among disease states
        """
        # Move unexposed -> susceptible
        self.make_susceptible()

        # Then handle transitions for existing infected
        self.progress_to_diseased()
        self.progress_to_chronic()
        self.progress_to_recovered()
        self.progress_to_susceptible()
        self.progress_to_dead()
        return

    def step(self):
        """
        Transmission of new cases, from both contact and environment
        """
        self.make_new_cases_sequential()
        return

    def step_die(self, uids):
        """
        Any required final changes for agents that have died:
        e.g. resetting states.
        """
        # Reset states for dead agents
        for state in [
            "susceptible",
            "infected",
            "unexposed",
            "prepatent",
            "acute",
            "subclinical",
            "chronic",
            "recovered",
        ]:
            self.statesdict[state][uids] = False
            if f"ti_{state}" in self.statesdict:
                self.statesdict[f"ti_{state}"][uids] = np.nan
        return

    #################################################################
    # Finalization and results
    #################################################################

    def init_results(self):
        """Initialize result objects for Typhoid fields."""
        super().init_results()
        npts = self.sim.npts
        self.results += [
            ss.Result('prevalence',     label="Prevalence",       dtype=float, scale=False, shape=npts),
            ss.Result('new_infections', label="New Infections",   dtype=int,   scale=True,  shape=npts),
            ss.Result('cum_infections', label="Cumulative Infections", dtype=int, scale=True, shape=npts),
            ss.Result('new_susceptible',   dtype=int, label="New Susceptible", scale=True, shape=npts),
            ss.Result('new_prepatent',    dtype=int, label="New Prepatent", scale=True, shape=npts),
            ss.Result('new_acute',        dtype=int, label="New Acute", scale=True, shape=npts),
            ss.Result('cum_acute',        dtype=int, label="Cumulative Acute", scale=True, shape=npts),
            ss.Result('new_subclinical',  dtype=int, label="New Subclinical", scale=True, shape=npts),
            ss.Result('new_chronic',      dtype=int, label="New Chronic", scale=True, shape=npts),
            ss.Result('new_recovered',    dtype=int, label="New Recovered", scale=True, shape=npts),
            ss.Result('new_deaths',       dtype=int, label="New Dead", scale=True, shape=npts),
            ss.Result('cum_deaths',       dtype=int, label="Cumulative Dead", scale=True, shape=npts),
        ]
        return

    def update_results(self):
        """
        Called after step is complete each time step to populate results.
        """
        super().update_results()
        ti = self.ti
        res = self.results
        alive = self.sim.people.alive.sum()
        if alive == 0:  # Edge case, if everyone dies
            res.prevalence[ti] = 0
            return

        # Calculate standard results
        inf_now = self.statesdict["infected"].sum()
        res.prevalence[ti] = inf_now / alive
        newinf = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            newinf += self.n_initial_cases  # Count initial cases as well
        res.new_infections[ti] = newinf
        res.cum_infections[ti] = res.new_infections[:ti+1].sum()

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]  = np.count_nonzero(self.ti_prepatent  == ti)
        res.new_acute[ti]      = np.count_nonzero(self.ti_acute      == ti)
        res.cum_acute[ti]      = res.new_acute[:ti+1].sum()
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]     = np.count_nonzero(self.ti_chronic     == ti)
        rec = np.count_nonzero(self.ti_recovered == ti)
        res.new_recovered[ti] = rec
        dth = np.count_nonzero(self.ti_dead == ti)
        res.new_deaths[ti] = dth
        res.cum_deaths[ti] = res.new_deaths[:ti+1].sum()
        return

    #################################################################
    # Typhoid parameter or helper functions
    #################################################################

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Default callback for p_unexp2sus: age-based transition from unexposed
        to susceptible. Adapted from EMOD code referencing Gauld 2018.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        age = sim.people.age[uids]
        prev_age = age - sim.pars.dt
        p2 = tyum.sigmoid(age, sat_age, slope)
        p1 = tyum.sigmoid(prev_age, sat_age, slope)
        # Probability that an agent transitions in the last dt
        # Handle t=0 separately
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return p_sus

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Return mean parameter for lognorm_ex distribution, dependent on CFU dose."""
        if uids is None:
            return []
        mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
        return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Return stdev parameter for lognorm_ex distribution, dependent on CFU dose."""
        if uids is None:
            return []
        std = module.partial_prep_dur_std(module.cfu_dose[uids])
        return np.array(std)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """Age-based mean for acute/subclinical lognorm_ex durations."""
        if uids is None:
            return []
        th_age = module.pars.inf_dur_th_age
        a = sim.people.age[uids]
        mean_arr = np.full(len(a), module.pars.inf_dur_mean_le, dtype=float)
        mean_arr[a >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """Age-based stdev for acute/subclinical lognorm_ex durations."""
        if uids is None:
            return []
        th_age = module.pars.inf_dur_th_age
        a = sim.people.age[uids]
        std_arr = np.full(len(a), module.pars.inf_dur_std_le, dtype=float)
        std_arr[a >= th_age] = module.pars.inf_dur_std_geq
        return std_arr

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection for the environmental route, per time step:
        p_infc = 1 - (1 - rel_sus*susceptibility*drc(cfu_dose_per_exposure))^(n_exposures).
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp)**module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection for contact route:
        p_infc = rel_sus*susceptibility*p_resp
        """
        return module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic depends on gallstone presence by age+sex.
        """
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        pchro = module.pars.p_cpg * module.pars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return pchro

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """If gallstone data not used, default to p_cpg constant."""
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    def drc(self, cfu_dose):
        """
        Dose-response curve from Enger et al. (QMRA). Cf. EMOD:
        p_resp = 1 - [1 + cfu_dose * ((2^(1./alpha)-1.)/n50)]^(-alpha)
        """
        alpha = self.pars.drc_alpha
        n50 = self.pars.drc_n50
        top = (2.0**(1.0/alpha) - 1.0)/n50
        p_resp = 1.0 - (1.0 + cfu_dose*top)**(-alpha)
        return p_resp

    #################################################################
    # Internal transitions
    #################################################################

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate the functions that return parameters for
        the prepatent duration lognorm_ex distribution (mean & std).
        """
        pdpars = self.pars.prep_dur_dpars
        fun = self.pars.prep_dur_fun
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        # partial for mean
        def partial_mean(x):
            return fun(x, l1=pdpars["mean_dur"]["lo"],
                          l2=pdpars["mean_dur"]["me"],
                          l3=pdpars["mean_dur"]["hi"],
                          x_12=th1, x_23=th2)
        def partial_std(x):
            return fun(x, l1=pdpars["std_dur"]["lo"],
                          l2=pdpars["std_dur"]["me"],
                          l3=pdpars["std_dur"]["hi"],
                          x_12=th1, x_23=th2)
        return (partial_mean, partial_std)

    @property
    def infectious(self):
        """Which agents are currently infectious?"""
        return self.infected

    @property
    def asymptomatic(self):
        """Prepatent, subclinical, or chronic."""
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        """Acute."""
        return self.acute

    #################################################################
    # Validate and finalize
    #################################################################

    def validate_beta(self):
        """
        Typhoid does not use "beta" for contact transmission,
        but the Starsim network structure requires a "beta".
        We set it to 1/dt if None, to effectively neutralize it.
        """
        nets = self.sim.networks
        if nets and len(nets):
            if 'beta' not in self.pars:
                err = f'Disease {self.name} is missing beta; keys are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(err)

            if self.pars.beta is None:
                # Set to 1/dt => net.beta_per_dt(...) => 1
                self.pars.beta = 1.0/self.dt

            # If scalar, apply to all networks bidirectionally
            if sc.isnumber(self.pars.beta):
                val = self.pars.beta
                self.pars.beta = sc.objdict({k: [val, val] for k in nets.keys()})
            elif isinstance(self.pars.beta, dict):
                # Ensure each key is a 2-list
                for k, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[k] = [val, val]
        return

    def validate_environment(self):
        """
        If an environment module is present in demographics with
        key "environmentalpool", set has_environment to True.
        """
        envkey = "environmentalpool"
        if self.sim.demographics and envkey in self.sim.demographics:
            self.pars.has_environment = True
        else:
            if self.pars.has_environment is None:
                self.pars.has_environment = False
        return

    #################################################################
    # Natural history transitions
    #################################################################

    def make_susceptible(self):
        """
        Move unexposed -> susceptible, based on p_unexp2sus or age-based logic.
        """
        never_exposed = self.unexposed.uids
        # Probability for each agent to become susceptible
        prob_sus = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[never_exposed] = prob_sus
        self.unexposed[never_exposed]  = ~self.susceptible[never_exposed]
        newly_sus = never_exposed[self.susceptible[never_exposed]]
        self.ti_susceptible[newly_sus] = self.ti
        return

    def progress_to_prepatent(self):
        """
        Mark newly infected as prepatent on the same time step (ti).
        This includes "incubation" changes: susceptible -> prepatent.
        """
        ti = self.ti
        newly_prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.susceptible[newly_prep] = False
        self.unexposed[newly_prep]   = False
        self.infected[newly_prep]    = True
        self.infected_ever[newly_prep] = True
        self.n_infections[newly_prep] += 1.0
        self.infectiousness[newly_prep] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self):
        """
        Prepatent -> acute or subclinical,
        at times ti_acute, ti_subclinical
        """
        ti = self.ti
        prep2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        if len(prep2acu):
            self.acute[prep2acu] = True
            self.prepatent[prep2acu] = False
            self.infectiousness[prep2acu] = self.pars.tai

        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        if len(prep2subcl):
            self.subclinical[prep2subcl]  = True
            self.prepatent[prep2subcl]    = False
            self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self):
        """
        acute or subclinical -> chronic
        at times ti_chronic
        """
        ti = self.ti
        # acute -> chronic
        ac2chr = (self.acute & (self.ti_chronic <= ti)).uids
        if len(ac2chr):
            self.chronic[ac2chr] = True
            self.acute[ac2chr] = False
            self.infectiousness[ac2chr] = self.pars.tai * self.pars.tcri

        # subclinical -> chronic
        sc2chr = (self.subclinical & (self.ti_chronic <= ti)).uids
        if len(sc2chr):
            self.chronic[sc2chr] = True
            self.subclinical[sc2chr] = False
            self.infectiousness[sc2chr] = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self):
        """
        Agents who have ti_dead == self.ti request death from the People object.
        """
        ti = self.ti
        dead_now = (self.ti_dead <= ti).uids
        if len(dead_now):
            self.sim.people.request_death(dead_now)
        return

    def progress_to_recovered(self):
        """
        acute or subclinical -> recovered,
        at times ti_recovered
        """
        ti = self.ti
        ac2rec = (self.acute & (self.ti_recovered <= ti)).uids
        if len(ac2rec):
            self.recovered[ac2rec] = True
            self.acute[ac2rec] = False
            self.infected[ac2rec] = False
            self.infectiousness[ac2rec] = 0.0

        sc2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        if len(sc2rec):
            self.recovered[sc2rec] = True
            self.subclinical[sc2rec] = False
            self.infected[sc2rec] = False
            self.infectiousness[sc2rec] = 0.0
        return

    def progress_to_susceptible(self):
        """
        Recovered -> susceptible, at time ti_susceptible
        """
        ti = self.ti
        rec2susc = (self.recovered & (self.ti_susceptible <= ti)).uids
        if len(rec2susc):
            self.susceptible[rec2susc] = True
            self.recovered[rec2susc] = False
            self.update_immunity(rec2susc)
        return

    def will_become_chronic_carrier(self, uids):
        """Decide who from acute/subclinical transitions to chronic."""
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, sources=None):
        """
        Called when new infection is determined, to set times for each
        stage: prepatent, acute/subclinical, chronic, recovery, etc.
        """
        p = self.pars
        ti = self.ti

        # Mark them prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Decide acute vs subclinical
        acu, sub = p.p_acute.filter(uids, both=True)
        # Prepatent -> acute
        self.ti_acute[acu] = ti + dur_pre[np.isin(uids, acu)]
        # Prepatent -> subclinical
        self.ti_subclinical[sub] = ti + dur_pre[np.isin(uids, sub)]

        # If acute, define time they might seek treatment
        dur_wait = self.get_wait_duration(acu)
        self.ti_seek_trtmnt[acu] = self.ti_acute[acu] + dur_wait

        # Decide who from acute or sub. is chronic
        acu2chro = self.will_become_chronic_carrier(acu)
        sub2chro = self.will_become_chronic_carrier(sub)

        # Set the times for each group
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(sub2chro)
        self.ti_chronic[sub2chro] = self.ti_subclinical[sub2chro] + dur_scl

        # Among the newly-chronic carriers, who recovers eventually?
        chro2rec = acu2chro[p.p_rec.filter(acu2chro)]
        chro2rec = chro2rec.concat(sub2chro[p.p_rec.filter(sub2chro)])
        if len(chro2rec):
            dur_chro = self.get_chronic_duration(chro2rec)
            self.ti_recovered[chro2rec] = self.ti_chronic[chro2rec] + dur_chro

        # Who never becomes chronic => either recovers or dies
        can_die = acu.excluding(acu2chro)
        # Probability of dying from acute
        will_die = p.p_death.filter(can_die)
        acu2rec  = can_die.excluding(will_die)

        # Next up: sub2rec
        scl2rec = sub.excluding(sub2chro)
        # Set recovery times for those
        if len(acu2rec):
            dur_acu2 = self.get_acute_duration_by_age(acu2rec)
            self.ti_recovered[acu2rec] = self.ti_acute[acu2rec] + dur_acu2
        if len(scl2rec):
            dur_scl2 = self.get_subclinical_duration_by_age(scl2rec)
            self.ti_recovered[scl2rec] = self.ti_subclinical[scl2rec] + dur_scl2

        # Among those who die
        if len(will_die):
            dur_dead = self.get_acute_duration_by_age(will_die)
            self.ti_dead[will_die] = self.ti_acute[will_die] + dur_dead

        # Recovered => susceptible
        recov = acu2rec.concat(scl2rec).concat(chro2rec)
        if len(recov):
            dur_r = self.get_recovered_duration(recov)
            self.ti_susceptible[recov] = self.ti_recovered[recov] + dur_r
        return

    #################################################################
    # Drawing durations for each stage
    #################################################################

    def get_prepatent_duration_by_exposure(self, uids):
        """Return # timesteps of prepatent stage, in discrete steps."""
        dur_prep_days = self.pars.dur_prep_dist.rvs(uids)
        dur_prep_yrs = dur_prep_days * tyd.day2year
        return sc.randround(dur_prep_yrs / self.dt)

    def get_acute_duration_by_age(self, uids):
        """Return # timesteps of acute stage."""
        dur_acu_weeks = self.pars.dur_inf_dist.rvs(uids)  # in weeks
        dur_acu_days = dur_acu_weeks * tyd.days_per_week
        dur_acu_yrs = dur_acu_days * tyd.day2year
        return sc.randround(dur_acu_yrs / self.dt)

    def get_subclinical_duration_by_age(self, uids):
        """Return # timesteps of subclinical stage."""
        dur_scl_weeks = self.pars.dur_inf_dist.rvs(uids)
        dur_scl_days = dur_scl_weeks * tyd.days_per_week
        dur_scl_yrs = dur_scl_days * tyd.day2year
        return sc.randround(dur_scl_yrs / self.dt)

    def get_wait_duration(self, uids):
        """Return # timesteps of waiting for treatment (during acute)."""
        raw = self.pars.dur_wait2treatment.rvs(uids)
        yrs = raw * tyd.day2year
        return sc.randround(yrs / self.dt)

    def get_chronic_duration(self, uids):
        """Return # timesteps of chronic stage."""
        dur_chro_weeks = self.pars.dur_chro_dist.rvs(uids)
        dur_chro_days = dur_chro_weeks * tyd.days_per_week
        dur_chro_yrs = dur_chro_days * tyd.day2year
        return sc.randround(dur_chro_yrs / self.dt)

    def get_recovered_duration(self, uids):
        """Return # timesteps from recovered -> next susceptible."""
        dur_rec_days = self.pars.dur_rec_dist.rvs(uids)
        dur_rec_yrs = dur_rec_days * tyd.day2year
        return sc.randround(dur_rec_yrs / self.dt)

    #################################################################
    # Transmission logic
    #################################################################

    def make_new_cases(self):
        """Kept only for backward-compatibility; replaced by step()."""
        self.step()
        return

    def make_new_cases_sequential(self):
        """
        For simultaneous multi-route transmission:
        1) contact route
        2) environment route
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        For each edge (src->trg), calculate infection probability based on
        EMOD-like contact approach. This is a "direct contact" route.
        """
        new_cases = []
        sources = []
        networks = []

        # Ensure we have betas for each network
        betamap = self._check_betas()
        dt = self.dt

        # Infectious source
        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

        for i, (nk, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            nbetas = betamap[nk]
            edges = net.edges
            p1, p2, b0 = edges.p1, edges.p2, nbetas[0]

            # Probability of infection
            if b0 == 0:  # no net connectivity
                continue

            # "p_resp" is local to each target
            self.p_resp[p2] = (self.infectiousness[p1] / self.pars.tai) * rel_trans[p1] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

            # Probability of actual infection
            new_bool = self.pars.transmission.ppl2ppl_p_inf.filter(p2)
            new_cases.append(p2[new_bool])
            sources.append(p1[new_bool])
            netsz = np.count_nonzero(new_bool)
            networks.append(np.full(netsz, i, dtype=ss_int_))

        # Consolidate
        if len(new_cases) and len(sources):
            all_new = ss.uids.cat(new_cases)
            all_src = ss.uids.cat(sources)
            all_net = np.concatenate(networks)
            all_new, inds = all_new.unique(return_index=True)
            all_src = all_src[inds]
            all_net = all_net[inds]
        else:
            all_new = np.empty(0, dtype=int)
            all_src = np.empty(0, dtype=int)
            all_net = np.empty(0, dtype=int)

        # Create new infections
        if len(all_new):
            # Contact route => assume large cfu => set cfu_dose > cfu_me_hi
            high = self.pars.cfu_me_hi
            self.cfu_dose[all_new] = high + 0.1*high
            self.set_prognoses(all_new, sources)
            self.progress_to_prepatent()
            self.infc_origin[all_new] = tyd.TransmissionRoute.CONTACT.value

        return all_new, all_src, all_net

    def make_new_cases_environmental(self):
        """
        For environment route, each step:
          1) Susc. agents get CFU dose from environment => infection prob.
          2) Infectious agents shed CFU to environment => higher CFU for next step
        """
        if not self.pars.has_environment:
            return []

        envkey = "environmentalpool"
        if envkey not in self.sim.demographics:
            return []

        dt = self.dt
        env_mod = self.sim.demographics[envkey]
        Epar = env_mod.pars.transmission
        Tpar = self.pars.transmission

        # Environmental route: who is susceptible?
        susc = (self.susceptible * self.rel_sus).uids  # scaled by rel_sus
        if not len(susc):
            # No new infections from environment if no susceptible
            # but we still do shedding below
            pass
        else:
            # "exposure_amount" is how many environment exposures
            # an agent is subject to in dt
            self.exposure_amount[susc] = (env_mod.pars.transmission.env2ppl_exposure_rate.rvs(len(susc)) / tyd.day2year) * dt
            env_vol = env_mod.pars.volume
            self.n_exposures[susc] = self.exposure_amount[susc] / env_vol

            # CFU per exposure
            cfu_conc = env_mod.sv.cfu_conc[self.ti - 1]
            self.cfu_dose_per_exposure[susc] = cfu_conc * (1.0 / self.sim.people.alive.count()) * Epar.rel_trans

            # Probability of infection
            got_inf = Tpar.env2ppl_p_inf.filter(susc)
            new_cases = susc[got_inf]
            if len(new_cases):
                self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
                self.set_prognoses(new_cases, sources=None)
                self.progress_to_prepatent()
                self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding from infected to environment
        # Infectiousness sums => CFU => environment
        if env_mod.pars.transmission.shedding_rate > 0:
            eff_shed = (env_mod.pars.transmission.shedding_rate / tyd.day2year) * dt
            shedded = (self.infectiousness[self.infected] * self.rel_trans[self.infected]).sum()
            c0 = env_mod.sv.cfu_conc[self.ti] * env_mod.pars.volume
            c1 = c0 + (shedded * eff_shed)
            env_mod.sv.cfu_conc[self.ti] = c1 / env_mod.pars.volume
            idx = (self.ti + 1) % env_mod.buffer_isteps
            env_mod.sv.cfu_conc_buffer[idx] = env_mod.sv.cfu_conc[self.ti]
        return new_cases if len(susc) else []

    #################################################################
    # Immunity
    #################################################################

    def update_immunity(self, uids):
        """
        Update 'susceptibility' upon re-susceptibilization.
        """
        # In EMOD-based approach: 1 - (1 - Tpar.tppi)^n_infections
        # For each re-infection, partial immunity accumulates
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        # Could add waning logic if needed
        return
