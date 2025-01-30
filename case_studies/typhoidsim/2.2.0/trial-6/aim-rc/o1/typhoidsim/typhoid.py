"""
Typhoid model compatible with Starsim.

This code serves as a refactored example of how to integrate a disease
model (originally referencing typhoidsim) into the Starsim framework.
It uses local helper functions and constants to replace external references.
"""

import numpy as np
import sciris as sc
import starsim as ss

from enum import Enum

__all__ = [
    "Typhoid",
    "unexp2sus_childhood_prob_function_gauld2018",
]


##############################################################################
# Placeholder constants, enumerations, and helper functions
##############################################################################

DAY2YEAR = 1.0 / 365.0
DAYS_PER_WEEK = 7.0

class TransmissionRoute(Enum):
    """Simple route enum to replicate the original code structure."""
    CONTACT      = 1
    ENVIRONMENT  = 2

def load_dataset(name):
    """
    Placeholder for loading external datasets. In practice, replace with
    your own data-loading logic or references to data files in the Starsim
    framework.
    """
    if name == "prepatent_dur_dist_pars":
        # Return example placeholders for the distribution parameters
        return dict(
            mean_dur=dict(lo=1.0, me=2.0, hi=3.0),
            std_dur =dict(lo=0.5, me=0.75, hi=1.0),
        )
    elif name == "gallstone_probs":
        # Return an example 2D array, e.g. shape [max_age, 2] for male/female
        # In practice, fill with real data as needed.
        arr = np.zeros((121, 2), dtype=float)
        # Example: for ages > 30, female gallstone prob is 0.1
        arr[30:, 1] = 0.1
        return arr
    else:
        # Provide a fallback or raise NotImplementedError
        return np.array([])

def sigmoid(x, xmid, slope):
    """Basic logistic function as a placeholder."""
    return 1.0 / (1.0 + np.exp(-slope*(x - xmid)))

def double_sigmoid_tanh(x, l1, l2, l3, x_12, x_23):
    """
    Example placeholder for a piecewise double-sigmoid or multi-level function.
    As a simple approach, pick among l1, l2, l3 based on thresholds x_12, x_23.
    If a more advanced function is required, replace with your own logic.
    """
    out = np.empty_like(x, dtype=float)
    out[x <  x_12] = l1
    out[(x >= x_12) & (x < x_23)] = l2
    out[x >= x_23] = l3
    return out

def digitize_ages(ages, edges):
    """
    Generic function to find which bin each age belongs to.
    Example implementation: returns indices in [0..len(edges)-2].
    """
    return np.searchsorted(edges, ages, side='right') - 1

def digitize_ages_1yr(ages):
    """
    Example for simple '1 year' binning; just truncate ages.
    """
    return np.floor(ages).astype(int)


##############################################################################
# Typhoid disease module
##############################################################################

class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent, refactored to run solely within the Starsim library (ss).
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        self.default_pars(
            # Initial conditions
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars = load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun   = double_sigmoid_tanh,
            dur_prep_dist  = ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                           std=self.prepatent_std_dur_function),

            cfu_lo_me = 5_050_000.0,
            cfu_me_hi = 55_000_000.0,

            # Immunity / partial protection
            immunity_age_bins        = [0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur       = [940.4, 240.9, 0.0, 0.0],
            immunity_decay           = [505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response= [1.0, 1.0, 1.0, 1.0],

            # Infected/diseased stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       std=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),

            # Long-term
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(102.0),
            dur_rec_dist=ss.constant(1.0),
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment parameters
            has_environment=None,
            transmission = ss.Pars(
                env2ppl_p_inf=self.infection_prob_function_env,
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=self.infection_prob_function_contact,
                p_route=ss.uniform(),
            ),
            # Note: set beta to None so that we can override it on validation
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Precompute partial functions to retrieve the appropriate CFU-dose-based
        # prepatent duration mean and std parameters
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity
        p = self.pars
        p.immunity_age_bins        = np.array(p.immunity_age_bins, dtype=float)
        p.immunity_fixed_dur       = np.array(p.immunity_fixed_dur, dtype=float)
        p.immunity_decay           = np.array(p.immunity_decay, dtype=float)
        p.immunity_max_acq_response= np.array(p.immunity_max_acq_response, dtype=float)

        # (Placeholders for example only; unused in the code for now)
        self.imm_fixed_dur   = self._stratify_parameter_by_age(
            p.immunity_age_bins, p.immunity_fixed_dur*DAY2YEAR)
        self.imm_waning_time = self._stratify_parameter_by_age(
            p.immunity_age_bins, p.immunity_decay*DAY2YEAR)
        self.imm_peak        = self._stratify_parameter_by_age(
            p.immunity_age_bins, p.immunity_max_acq_response)

        # States
        self.add_states(
            # Life cycle states
            ss.BoolArr("susceptible",   default=False),
            ss.BoolArr("infected",      default=False),
            ss.BoolArr("unexposed",     default=True),
            ss.BoolArr("prepatent",     default=False),
            ss.BoolArr("acute",         default=False),
            ss.BoolArr("subclinical",   default=False),
            ss.BoolArr("chronic",       default=False),
            ss.BoolArr("recovered",     default=False),
            ss.BoolArr("infected_ever", default=False),

            # Immunity/infection variables
            ss.FloatArr("n_exposures",         default=0.0),
            ss.FloatArr("exposure_amount",     default=0.0),
            ss.FloatArr("cfu_dose_per_exposure",default=0.0),
            ss.FloatArr("cfu_dose",            default=0.0),
            ss.FloatArr("infectiousness",      default=0.0),
            ss.FloatArr("n_infections",        default=0.0),
            ss.FloatArr("susceptibility",      default=1.0),
            ss.FloatArr("immunity_acquired",   default=0.0),

            # Transmission route probabilities
            ss.FloatArr("p_resp", default=0.0),
            ss.FloatArr("p_infc", default=0.0),
            ss.FloatArr("p_route",default=0.0),
            ss.FloatArr("infc_origin", label="Origin of infection"),

            # Standard Starsim infectiousness/susceptibility arrays
            ss.FloatArr("rel_sus",    default=1.0),
            ss.FloatArr("rel_trans",  default=1.0),

            # Timers
            ss.FloatArr("ti_infected"),
            ss.FloatArr("ti_susceptible"),
            ss.FloatArr("ti_prepatent"),
            ss.FloatArr("ti_subclinical"),
            ss.FloatArr("ti_acute"),
            ss.FloatArr("ti_seek_trtmnt"),
            ss.FloatArr("ti_chronic"),
            ss.FloatArr("ti_recovered"),
            ss.FloatArr("ti_dead"),
        )

        # For the CRN-based transmission mechanism
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')
        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """Init that runs before the simulation starts."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        For code that references contact networks, ensure that beta is defined.
        Typhoid sets beta=None initially to skip standard Starsim network
        infection logic, but we can define it if needed. By default, set to dt.
        """
        if self.sim.networks:
            if 'beta' not in self.pars:
                raise sc.KeyNotFoundError(f'Disease {self.name} missing beta param.')
            if self.pars.beta is None:
                # Force it to 1/dt => net effect is 1.0 per time step
                self.pars.beta = 1.0 / self.sim.dt
        return

    def validate_environment(self):
        """
        Detect whether an environment module is present. If absent, skip
        environment-based infections.
        """
        self.pars.has_environment = False
        if self.sim and self.sim.demographics:
            if "environmentalpool" in self.sim.demographics.keys():
                self.pars.has_environment = True
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate the function that returns parameters for mean and std
        of prepatent durations, each based on an agent's cfu_dose.  Typically
        these partial functions are used by lognorm_ex to compute per-UID
        distribution parameters.
        """
        from functools import partial
        dpars = self.pars.prep_dur_dpars
        th1   = self.pars.cfu_lo_me
        th2   = self.pars.cfu_me_hi

        f_mean = partial(self.pars.prep_dur_fun,
                         l1=dpars["mean_dur"]["lo"],
                         l2=dpars["mean_dur"]["me"],
                         l3=dpars["mean_dur"]["hi"],
                         x_12=th1, x_23=th2)
        f_std  = partial(self.pars.prep_dur_fun,
                         l1=dpars["std_dur"]["lo"],
                         l2=dpars["std_dur"]["me"],
                         l3=dpars["std_dur"]["hi"],
                         x_12=th1, x_23=th2)
        return f_mean, f_std

    @property
    def infectious(self):
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    def init_post(self):
        """
        Called after sim initialization but before stepping. 
        Assign initial conditions, including seeding initial cases if init_prev.
        """
        super().init_post()
        # Everyone starts in unexposed, so let's see who becomes susceptible
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return

        # Infect some fraction
        init_cases = self.pars.init_prev.filter((self.susceptible).uids)
        self.set_prognoses(init_cases)
        self.progress_to_prepatent(self.sim.ti)
        self.n_initial_cases = len(init_cases)
        return

    def init_results(self):
        super().init_results()
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, "prevalence",     npts, dtype=float, scale=False),
            ss.Result(self.name, "new_infections", npts, dtype=int,   scale=True),
            ss.Result(self.name, "cum_infections", npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_susceptible",npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_prepatent",  npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_acute",      npts, dtype=int,   scale=True),
            ss.Result(self.name, "cum_acute",      npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_subclinical",npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_chronic",    npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_recovered",  npts, dtype=int,   scale=True),
            ss.Result(self.name, "new_deaths",     npts, dtype=int,   scale=True),
            ss.Result(self.name, "cum_deaths",     npts, dtype=int,   scale=True),
        ]
        return

    # ------------------------------------------------------------------------
    # Key transitions
    # ------------------------------------------------------------------------

    def make_susceptible(self):
        """Transition new arrivals from unexposed → susceptible, with probability p_unexp2sus."""
        never_exposed = (self.unexposed).uids
        p = self.pars
        new_susc = p.p_unexp2sus.filter(never_exposed)
        self.susceptible[new_susc] = True
        self.unexposed[new_susc]   = False
        self.ti_susceptible[new_susc] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Reset states if an agent dies.
        Starsim calls disease.step_die() after deaths are processed.
        """
        for state in [
            "susceptible","infected","prepatent","acute","subclinical",
            "chronic","recovered","unexposed",
        ]:
            self.statesdict[state][uids]         = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        return

    def update_pre(self):
        """
        Called by the sim each step before transmissions. 
        Manages transitions among states, e.g. prepatent→(acute|subclinical), 
        acute→chronic, subclinical→recovered, etc.
        """
        ti = self.sim.ti
        # Possibly re-check who becomes susceptible
        self.make_susceptible()

        # Now handle disease progression
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def progress_to_prepatent(self, ti):
        """
        Mark newly infected people as prepatent. They were susceptible previously.
        Adjust states and counters.
        """
        # Everyone who was set to prepatent at time ti
        to_prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[to_prep]   = True
        self.susceptible[to_prep] = False
        self.unexposed[to_prep]   = False
        self.infected[to_prep]    = True
        self.infected_ever[to_prep] = True
        self.n_infections[to_prep]+= 1.0
        self.infectiousness[to_prep] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        Subset of prepatent → acute or subclinical, whichever starts sooner.
        """
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute]       = True
        self.prepatent[prep2acute]   = False
        self.infectiousness[prep2acute] = self.pars.tai

        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl]     = True
        self.prepatent[prep2subcl]       = False
        self.infectiousness[prep2subcl]  = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        Agents in acute or subclinical who reach time ti_chronic become chronic.
        """
        edges = (self.ti_chronic <= ti)
        acu2chro = (self.acute & edges).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro]   = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        sub2chro = (self.subclinical & edges).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro]  = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self, ti):
        """Agents who are set to die now request a death from the sim."""
        # Everyone who has ti_dead <= ti
        dead = (self.ti_dead <= ti).uids
        if len(dead):
            self.sim.people.request_death(dead)
        return

    def progress_to_recovered(self, ti):
        """
        Agents in acute or subclinical who reach time ti_recovered become recovered.
        """
        edges = (self.ti_recovered <= ti)

        acu2rec = (self.acute & edges).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec]     = False
        self.infected[acu2rec]  = False
        self.infectiousness[acu2rec] = 0.0

        sub2rec = (self.subclinical & edges).uids
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec]  = False
        self.infectiousness[sub2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        """
        Recovered agents who reach time ti_susceptible become susceptible again.
        """
        to_sus = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[to_sus] = True
        self.recovered[to_sus]   = False
        self.update_immunity(to_sus)
        return

    # ------------------------------------------------------------------------
    # Prognoses
    # ------------------------------------------------------------------------

    def set_prognoses(self, uids, source_uids=None):
        """
        Define how each newly infected agent will progress: prepatent durations,
        probability of acute vs subclinical, chance of chronic, fatality, etc.
        """
        p  = self.pars
        ti = self.sim.ti

        # Mark them infected
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Who goes acute vs subclinical
        acu_u, scl_u = p.p_acute.filter(uids, both=True)
        self.ti_acute[acu_u]       = ti + dur_pre[np.isin(uids, acu_u)]
        self.ti_subclinical[scl_u] = ti + dur_pre[np.isin(uids, scl_u)]

        # Time to treatment for acute
        dur_wait = self.get_wait_duration(acu_u)
        self.ti_seek_trtmnt[acu_u] = self.ti_acute[acu_u] + dur_wait

        # Chronic transitions
        acu2chro_uids = self.will_become_chronic_carrier(acu_u)
        scl2chro_uids = self.will_become_chronic_carrier(scl_u)
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids]      + dur_acu
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids]+ dur_scl

        # For those carriers who eventually recover
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
                        scl2chro_uids[p.p_rec.rvs(scl2chro_uids)])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Death or recovery from acute (non-chronic)
        can_die_uids = acu_u.remove(acu2chro_uids)
        will_die = p.p_death.filter(can_die_uids)
        acu2rec = can_die_uids.remove(will_die)

        # Subclinical → recover if not chronic
        scl2rec = scl_u.remove(scl2chro_uids )

        dur_acu = self.get_acute_duration_by_age(acu2rec)
        dur_scl = self.get_subclinical_duration_by_age(scl2rec)

        self.ti_recovered[acu2rec] = self.ti_acute[acu2rec] + dur_acu
        self.ti_recovered[scl2rec] = self.ti_subclinical[scl2rec] + dur_scl

        # Set death times
        if len(will_die):
            dur_acu = self.get_acute_duration_by_age(will_die)
            self.ti_dead[will_die] = self.ti_acute[will_die] + dur_acu

        # Rejoin them for next step
        will_recover = acu2rec.concat(scl2rec).concat(chro2rec_uids)
        dur_rec = self.get_recovered_duration(will_recover)
        self.ti_susceptible[will_recover] = self.ti_recovered[will_recover] + dur_rec
        return

    # ------------------------------------------------------------------------
    # Computation of durations
    # ------------------------------------------------------------------------

    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        # in days
        dur_days = self.pars.dur_prep_dist.rvs(uids).astype(float)
        # convert to years, then to # timesteps
        dur_yrs  = dur_days * DAY2YEAR
        return sc.randround(dur_yrs / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_weeks = self.pars.dur_inf_dist.rvs(uids) * DAYS_PER_WEEK
        dur_yrs   = dur_weeks * DAY2YEAR
        return sc.randround(dur_yrs / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_weeks = self.pars.dur_inf_dist.rvs(uids) * DAYS_PER_WEEK
        dur_yrs   = dur_weeks * DAY2YEAR
        return sc.randround(dur_yrs / dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        dur_days  = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur_yrs   = dur_days * DAY2YEAR
        return sc.randround(dur_yrs / dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        dur_days  = self.pars.dur_rec_dist.rvs(uids)
        dur_yrs   = dur_days * DAY2YEAR
        return sc.randround(dur_yrs / dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        dur_days  = self.pars.dur_chro_dist.rvs(uids) * DAYS_PER_WEEK
        dur_yrs   = dur_days * DAY2YEAR
        return sc.randround(dur_yrs / dt)

    # ------------------------------------------------------------------------
    # Probability functions (for parsing Dist object calls)
    # ------------------------------------------------------------------------

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """CFU-dose → mean param for lognorm_ex distribution."""
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """CFU-dose → std param for lognorm_ex distribution."""
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """Default function that always transitions from unexposed→susceptible."""
        return np.ones(len(uids), dtype=float)

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based probability unexposed→susceptible from Gauld (2018) approach.

        p2 = sigmoid(age , sat_age, slope)
        p1 = sigmoid(age - dt, sat_age, slope)
        p_sus = (p2 - p1)/(1 - p1)
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        dt      = sim.dt
        ages    = sim.people.age[uids]

        p2 = sigmoid(ages,         sat_age, slope)
        p1 = sigmoid(ages - dt,    sat_age, slope)
        if sim.ti == 0:
            return p2
        else:
            denom = (1.0 - p1)
            denom[denom == 0.0] = 1e-9
            return (p2 - p1) / denom

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability an infected person develops chronic infection, scaled by gallstone prevalence by age, sex.
        """
        p  = module.pars
        aind = digitize_ages_1yr(sim.people.age[uids])
        # female[] -> returns booleans
        # we convert to int so that female=1, male=0
        male_female = sim.people.female[uids].astype(int)
        # p.gall is shape (<=120,2)
        base_vals = p.gall[aind, male_female]
        return p.p_cpg * base_vals

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simplified version ignoring gallstone prevalence. 
        Everyone has the same chance p_cpg of becoming chronic.
        """
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    # Infectiousness from environment or contact
    def make_new_cases(self):
        """
        Entry point from the Sim: gather new cases from each route.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Standard StarSim contact-based infection approach, but forcibly
        sets beta=1 so we can incorporate probability from other parameters.
        """
        new_cases = []
        sources   = []
        networks  = []
        dt        = self.sim.dt

        if not self.sim.networks:
            return [], [], []

        # For certain or partial networks, enforce no transmission
        # or unify the logic
        # For each network
        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            edges = net.edges

            # For Typhoid, "beta" is basically 1.0 per step, so let's just skip it
            # We rely on self.pars.transmission.exposure2contact_rate as partial factor
            # src->trg
            src_array = edges.p1
            trg_array = edges.p2
            # Infectiousness
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # Probability of a "response" (some kind of partial exposure logic)
            self.p_resp[trg_array] = (
                (self.infectiousness[src_array] / self.pars.tai) * rel_trans[src_array]
                * ((self.pars.transmission.exposure2contact_rate / DAY2YEAR) * dt)
            )
            # Actual infection
            # p_infc = rel_sus[trg] * self.susceptibility[trg] * p_resp[trg]
            new_bool = self.pars.transmission.ppl2ppl_p_inf(trg_array)
            new_uids = trg_array[new_bool]

            # Accumulate
            new_cases.append(new_uids)
            sources.append(src_array[new_bool])
            networks.append(np.full(new_uids.shape, i, dtype=ss.dtypes.int))

        # Final merge
        if len(new_cases):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources   = ss.uids.cat(sources)[inds]
            networks  = np.concatenate(networks)[inds]
        else:
            new_cases = np.array([], dtype=int)
            sources   = np.array([], dtype=int)
            networks  = np.array([], dtype=int)

        # Infect them
        if len(new_cases):
            # For contact route, set cfu_dose to e.g. > cfu_me_hi
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi*1.1
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        If there's an environment, do env->people exposures and
        people->env shedding.
        """
        if not self.pars.has_environment:
            return []
        p, ti, dt = self.pars, self.sim.ti, self.sim.dt
        environment = self.sim.demographics["environmentalpool"]
        trans_pars  = environment.pars.transmission

        # All susceptible
        sus_uids = (self.susceptible).uids
        if not len(sus_uids):
            return []

        # Exposures - example approach
        # Suppose each agent receives some exposures from environment
        # cfu_dose_per_exposure = env_cfu_conc * volume
        # Let environment.sv.cfu_conc[ti-1] store the environment CFU concentration
        # (the user-supplied environment module is not shown here, but we assume
        # it has e.g. cfu_conc[t], cfu_conc_buffer, shedding_rate, etc.)
        env_cfu = environment.sv.cfu_conc[ti-1]
        # e.g. some fraction
        self.exposure_amount[sus_uids] = (trans_pars.env2ppl_exposure_rate.rvs(len(sus_uids)) / DAY2YEAR)*dt
        self.n_exposures[sus_uids]     = self.exposure_amount[sus_uids] / environment.pars.volume
        self.cfu_dose_per_exposure[sus_uids] = env_cfu * (1.0/ self.sim.people.alive.count()) * trans_pars.rel_trans

        # Probability of infection
        new_bool  = p.transmission.env2ppl_p_inf(sus_uids)
        new_cases = sus_uids[new_bool]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.ENVIRONMENT.value

        # People→env shedding
        # e.g. sum of infectious CFUs
        # environment.sv.cfu_conc[ti] ...
        if len(self.infected.uids):
            effective_shedding = (trans_pars.shedding_rate / DAY2YEAR)*dt
            # total cfu from all infected
            shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
            old_level   = environment.sv.cfu_conc[ti]*environment.pars.volume
            new_level   = old_level + (shedded_cfu * effective_shedding)
            environment.sv.cfu_conc[ti] = new_level / environment.pars.volume
            environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment based on CFU dose and
        agent susceptibility. 
        p_infc = 1 - (1 - rel_sus[uid]*susceptibility[uid]*p_resp)** n_exposures
        where p_resp = drc(cfu_dose_per_exposure)
        """
        cfu_amount = module.cfu_dose_per_exposure[uids]
        p_resp     = module.drc(cfu_amount)
        p_infc     = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp)** module.n_exposures[uids]
        return np.array(p_infc)

    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact route:
        p_infc = rel_sus[uid]*susceptibility[uid]*p_resp[uid]
        """
        return np.array(module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids])

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """Age-based mean param for infection duration distribution."""
        if uids is None:
            return np.array([])
        out = np.full(len(uids), module.pars.inf_dur_mean_geq, dtype=float)
        younger = sim.people.age[uids] < module.pars.inf_dur_th_age
        out[younger] = module.pars.inf_dur_mean_le
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """Age-based stdev param for infection duration distribution."""
        if uids is None:
            return np.array([])
        out = np.full(len(uids), module.pars.inf_dur_std_geq, dtype=float)
        younger = (sim.people.age[uids] < module.pars.inf_dur_th_age)
        out[younger] = module.pars.inf_dur_std_le
        return out

    def update_immunity(self, uids):
        """
        Simple example: each infection multiplies susceptibility by
        (1 - tppi). 
        """
        tppi = self.pars.tppi
        self.susceptibility[uids] = (1.0 - tppi)**(self.n_infections[uids])
        return

    def drc(self, cfu_dose):
        """
        Basic dose-response curve for environmental route:
        p_resp = 1 - (1 + cfu_dose * ((2^(1/alpha)-1)/N50))^(-alpha)
        """
        p = self.pars
        drc_alpha = p.drc_alpha
        drc_n50   = p.drc_n50

        top = (2.0**(1.0/drc_alpha) - 1.0)/ drc_n50
        base = 1.0 + cfu_dose * top
        return 1.0 - base ** (-drc_alpha)

    def will_become_chronic_carrier(self, uids):
        """ Bernoulli trial: does this agent eventually become chronic? """
        return self.pars.d_chro.filter(uids)

    # ------------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------------

    def update_results(self):
        """
        Post-transmission step in each time step. 
        Gather or compute summary stats, store them in self.results.
        """
        super().update_results()
        res = self.results
        ti  = self.sim.ti
        n   = self.sim.people.alive.count()

        res.prevalence[ti] = res.n_infected[ti] / n if n>0 else 0
        new_inf = np.count_nonzero(self.ti_prepatent == ti)
        # Include initial infections at ti=0
        if ti == 0 and self.n_initial_cases:
            new_inf += self.n_initial_cases
        res.new_infections[ti] = new_inf
        res.cum_infections[ti] = np.sum(res['new_infections'][:ti+1])

        # Additional counters
        res.new_susceptible[ti]  = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]    = np.count_nonzero(self.ti_prepatent   == ti)
        res.new_acute[ti]        = np.count_nonzero(self.ti_acute       == ti)
        res.cum_acute[ti]        = np.sum(res['new_acute'][:ti+1])
        res.new_subclinical[ti]  = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]      = np.count_nonzero(self.ti_chronic     == ti)
        res.new_recovered[ti]    = np.count_nonzero(self.ti_recovered   == ti)
        res.new_deaths[ti]       = np.count_nonzero(self.ti_dead        == ti)
        res.cum_deaths[ti]       = np.sum(res['new_deaths'][:ti+1])
        return

    # ------------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------------

    def _stratify_parameter_by_age(self, edges, values):
        """
        Create a function that returns the parameter value from the bin
        containing a given age. Example usage: for immunity parameters that vary
        with age. 
        """
        def stratify_ages(ages):
            bin_indices = digitize_ages(ages, edges)
            # Clip at limits
            bin_indices[bin_indices<0] = 0
            bin_indices[bin_indices>=len(values)] = len(values)-1
            return values[bin_indices]
        return stratify_ages


##############################################################################
# Additional function from original code
##############################################################################

def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Alternative approach for stepping unexposed→susceptible
    at discrete ages: 6 months, 3 years, 6 years. If an agent's
    age crosses one of these thresholds, use a user-defined
    Bernoulli distribution to see if it transitions.
    """

    p_sus = np.zeros(len(uids), dtype=float)

    # Simple placeholders
    age_6m = 0.5
    age_3y = 3.0
    age_6y = 6.0

    step_now = sim.ti
    dt       = sim.dt
    ages     = sim.people.age[uids]

    # Detect crossing for each threshold
    crossed_6m = (((ages - dt) < age_6m) & (ages >= age_6m))
    crossed_3y = (((ages - dt) < age_3y) & (ages >= age_3y))
    crossed_6y = (((ages - dt) < age_6y) & (ages >= age_6y))

    # For those that cross that threshold, check the associated parameter
    p_sus[crossed_6m] = module.pars.p_unexp2sus_6m.filter(uids[crossed_6m]).astype(float)
    p_sus[crossed_3y] = module.pars.p_unexp2sus_3y.filter(uids[crossed_3y]).astype(float)
    p_sus[crossed_6y] = module.pars.p_unexp2sus_6y.filter(uids[crossed_6y]).astype(float)
    return p_sus
