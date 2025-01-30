"""
Typhoid model compatible with the starsim library.

This file implements a Disease subclass called "Typhoid," as an example
demonstrating how to integrate custom logic and domain-specific parameters
(such as from the typhoid literature) with starsim’s classes and data structures.

Note:
• All references to the original "typhoidsim" library have been replaced here with
  local placeholders and minimal data/utility functions so it can run standalone.
• If you have a separate library providing real data or more sophisticated
  mathematical utilities, you can restore them by replacing the local placeholders.

Usage:
    import starsim as ss
    from typhoid import Typhoid

    sim = ss.Sim(diseases=Typhoid())
    sim.run()
    sim.plot()

"""

import numpy as np
import sciris as sc
import starsim as ss

# ---------------------------------------------------------------------------
# Placeholders: local enumerations, data, and math functions
# (replacing typhoidsim.* references from the original code)
# ---------------------------------------------------------------------------

from enum import IntEnum

class TransmissionRoute(IntEnum):
    CONTACT = 1
    ENVIRONMENT = 2

DAY_PER_YEAR = 1.0/365.0         # Simple days->year conversion
DAYS_PER_WEEK = 7.0              # 7 days in a week

def sigmoid(x, xmid, slope):
    """
    Smooth step function used to approximate age-based transitions.
    Example sigmoidal function used in EMOD-based code.
    """
    return 1.0/(1.0 + np.exp(-slope*(x - xmid)))


def double_sigmoid_tanh(x, l1, l2, l3, x_12, x_23):
    """
    Mock "double-sigmoid" function. Typically used to blend 'lo', 'me', 'hi' parameters
    for 3 dose levels. Here, it's a simple piecewise function for demonstration.
    """
    out = np.empty_like(x, dtype=float)
    out[x <= x_12] = l1
    out[(x > x_12) & (x < x_23)] = l2
    out[x >= x_23] = l3
    return out


def load_dataset(key):
    """
    Minimal placeholder for loading data; returns simple numbers or small dicts
    that mimic reading from a real dataset.
    """
    if key == "prepatent_dur_dist_pars":
        return dict(
            mean_dur=dict(lo=1.05, me=1.38, hi=1.65),
            std_dur=dict(lo=0.25, me=0.38, hi=0.68),
        )
    elif key == "gallstone_probs":
        # Suppose shape = [max_age+1, 2]; age range up to e.g. 120
        # This is a toy array with trivial age-based gallstone-prob values
        arr = []
        for age in range(121):
            # Example: female has a gallstone prob 2x that of males
            mgall = 0.01 if age<40 else 0.02
            fgall = 0.02 if age<40 else 0.04
            arr.append([mgall, fgall])
        return np.array(arr, dtype=float)
    else:
        return None


def digitize_ages_1yr(ages):
    """
    For demonstration, digitize ages to an integer bin 0..120 (?) for quick indexing.
    Typically done with np.floor(ages) or something similar.
    """
    # Clip ages to 0..120 to avoid out-of-bounds
    inds = np.floor(np.clip(ages, 0, 120)).astype(int)
    return inds


def digitize_ages(x, bin_edges):
    """
    Return bin_index for each x, based on bin_edges.
    """
    return np.digitize(x, bin_edges) - 1


# ---------------------------------------------------------------------------
# Typhoid Disease module
# ---------------------------------------------------------------------------

__all__ = ["Typhoid"]
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes a multi-stage natural history for the disease,
    including unexposed -> susceptible -> prepatent -> acute/subclinical -> chronic -> recovered.

    Also includes demonstration code for environmental vs. direct contact transmission.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        # Provide default parameters
        # (We call self.default_pars() -> typically you'd do self.define_pars() in starsim,
        #  but the code below uses "default_pars()" for clarity.)
        self.default_pars(
            # Initial conditions and “beta” (not used except for placeholders):
            init_prev = ss.bernoulli(p=0.005),
            beta      = None,  # Overridden to 1.0/dt later, so that net transmissions are effectively 1.0

            # Age-based transitions from unexposed -> susceptible
            p_unexp2sus_6m = ss.bernoulli(p=0.14),
            p_unexp2sus_3y = ss.bernoulli(p=0.29),
            p_unexp2sus_6y = ss.bernoulli(p=0.61),
            p_unexp2sus = ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function, std=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Some placeholders for “immunity” parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infectious stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean, stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),

            # Chronic stage
            p_cpg = 0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),  # 102 weeks => ~2 years
            dur_rec_dist=ss.constant(v=1.0),    # 1 day => 1 in code

            # Probability of death
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,               # Decrease in susceptibility per infection
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Whether environment is used
            has_environment=None,

            # “Transmission parameters” stubs to handle environment & contact logic
            transmission = ss.Pars(
                env2ppl_p_inf = ss.bernoulli(p=self.infection_prob_function_env),
                ppl2ppl_p_inf = ss.bernoulli(p=self.infection_prob_function_contact),
                exposure2contact_rate=1.0,
            )
        )
        self.update_pars(pars, **kwargs)

        # Precompute partial functions for prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Age-based placeholders for immunity
        bins = np.array(self.pars.immunity_age_bins, dtype=float)
        fixv = np.array(self.pars.immunity_fixed_dur, dtype=float)
        decay= np.array(self.pars.immunity_decay, dtype=float)
        peak = np.array(self.pars.immunity_max_acq_response, dtype=float)
        self.imm_fixed_dur   = stratify_parameter_by_age(bins, fixv/(1.0)) # replaced day2year with 1 for demonstration
        self.imm_waning_time = stratify_parameter_by_age(bins, decay/(1.0))
        self.imm_peak        = stratify_parameter_by_age(bins, peak)

        # Add state variables
        self.add_states(
            ss.BoolArr("susceptible",  default=False),
            ss.BoolArr("infected",     default=False),
            ss.BoolArr("unexposed",    default=True),
            ss.BoolArr("prepatent",    default=False),
            ss.BoolArr("acute",        default=False),
            ss.BoolArr("subclinical",  default=False),
            ss.BoolArr("chronic",      default=False),
            ss.BoolArr("recovered",    default=False),
            ss.BoolArr("infected_ever", default=False),

            ss.FloatArr("n_exposures",         default=0.0),
            ss.FloatArr("exposure_amount",     default=0.0),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0),
            ss.FloatArr("cfu_dose",            default=0.0),
            ss.FloatArr("infectiousness",      default=0.0),
            ss.FloatArr("n_infections",        default=0.0),
            ss.FloatArr("susceptibility",      default=1.0),
            ss.FloatArr("immunity_acquired",   default=0.0),
            ss.FloatArr("p_resp",             default=0.0),
            ss.FloatArr("p_infc",             default=0.0),
            ss.FloatArr("p_route",            default=0.0),
            ss.FloatArr("infc_origin"),

            ss.FloatArr("rel_sus",   default=1.0),
            ss.FloatArr("rel_trans", default=1.0),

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

        # Some random distributions for picking transmissions
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')
        self.n_initial_cases = None

        return

    # --- init methods
    def init_pre(self, sim):
        """Initialize with sim info, validate placeholders"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        If networks exist, ensure “beta” is present and convert to a dict-of-lists
        so that each network has a [beta_0, beta_1].
        For typhoid, we set beta = 1/dt so that the net effect is always “1.0” per timestep.
        """
        nets = self.sim.networks
        if nets and len(nets):
            if 'beta' not in self.pars:
                errormsg = f"Disease {self.name} is missing 'beta'; please supply or remove networks."
                raise sc.KeyNotFoundError(errormsg)
            if self.pars.beta is None:
                # Force to 1/dt so that starim's “beta_per_dt=1.0”
                self.pars.beta = 1.0/self.sim.dt
            # Convert to dict if needed
            if sc.isnumber(self.pars.beta):
                val = self.pars.beta
                self.pars.beta = {k: [val,val] for k in nets.keys()}

    def validate_environment(self):
        """Check if environment is used (just a placeholder)"""
        # If there's a demographics module named "environmentalpool", assume has_environment = True
        dems = self.sim.demographics
        if dems and len(dems):
            if 'environmentalpool' in dems.keys():
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
        else:
            self.pars.has_environment = False
        return

    def init_post(self):
        """
        Set initial states for agents:
        By default, we interpret “unexposed” => at t=0, some fraction become susceptible.
        Then seed any initial prevalence if requested
        """
        super().init_post()
        self.make_susceptible()

        # If using init_prev
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
        else:
            # Infect a subset of susceptible as initial cases
            to_infect = self.pars.init_prev.filter((self.susceptible).uids)
            self.set_prognoses(to_infect)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(to_infect)
        return

    def prepare_partial_prep_funs(self):
        """
        Prepare partial param for “mean_dur” and “std_dur” of prepatent,
        returning two callables. The logic uses double_sigmoid_tanh with
        thresholds cfu_lo_me, cfu_me_hi, or can be replaced as needed.
        """
        fmean = sc.partial(
            self.pars.prep_dur_fun,
            l1=self.pars.prep_dur_dpars["mean_dur"]["lo"],
            l2=self.pars.prep_dur_dpars["mean_dur"]["me"],
            l3=self.pars.prep_dur_dpars["mean_dur"]["hi"],
            x_12=self.pars.cfu_lo_me, x_23=self.pars.cfu_me_hi
        )
        fstd = sc.partial(
            self.pars.prep_dur_fun,
            l1=self.pars.prep_dur_dpars["std_dur"]["lo"],
            l2=self.pars.prep_dur_dpars["std_dur"]["me"],
            l3=self.pars.prep_dur_dpars["std_dur"]["hi"],
            x_12=self.pars.cfu_lo_me, x_23=self.pars.cfu_me_hi
        )
        return fmean, fstd

    # --- Overridden properties
    @property
    def infectious(self):
        """Used by starsim modules for e.g. transmission. For typhoid, “infected” means prepatent or beyond."""
        return self.infected

    @property
    def asymptomatic(self):
        """Return mask for prepatent | subclinical | chronic (these are not 'acute')."""
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        """Return mask for acute."""
        return self.acute

    # --- results
    def init_results(self):
        """Add a few basic results to track."""
        super().init_results()
        shape = self.sim.npts
        self.results += [
            ss.Result(self.name, "prevalence",     shape, dtype=float, scale=False),
            ss.Result(self.name, "new_infections", shape, dtype=int,   scale=True),
            ss.Result(self.name, "cum_infections", shape, dtype=int,   scale=True),
            ss.Result(self.name, "new_susceptible", shape, dtype=int,  scale=True),
            ss.Result(self.name, "new_prepatent",  shape, dtype=int,   scale=True),
            ss.Result(self.name, "new_acute",      shape, dtype=int,   scale=True),
            ss.Result(self.name, "cum_acute",      shape, dtype=int,   scale=True),
            ss.Result(self.name, "new_subclinical", shape, dtype=int,  scale=True),
            ss.Result(self.name, "new_chronic",    shape, dtype=int,   scale=True),
            ss.Result(self.name, "new_recovered",  shape, dtype=int,   scale=True),
            ss.Result(self.name, "new_deaths",     shape, dtype=int,   scale=True),
            ss.Result(self.name, "cum_deaths",     shape, dtype=int,   scale=True),
        ]
        return

    def update_results(self):
        """Update results after everything else is done on this timestep."""
        super().update_results()
        res = self.results
        ti  = self.sim.ti
        n   = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti]     = res.n_infected[ti]/n
        inc_today              = np.count_nonzero(self.ti_prepatent == ti)
        if ti==0 and self.n_initial_cases:
            inc_today += self.n_initial_cases
        res.new_infections[ti] = inc_today
        res.cum_infections[ti] = np.sum(res['new_infections'][:ti+1])
        res.new_susceptible[ti]= np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]  = np.count_nonzero(self.ti_prepatent  == ti)
        res.new_acute[ti]      = np.count_nonzero(self.ti_acute      == ti)
        res.cum_acute[ti]      = np.sum(res['new_acute'][:ti+1])
        res.new_subclinical[ti]= np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]    = np.count_nonzero(self.ti_chronic    == ti)
        res.new_recovered[ti]  = np.count_nonzero(self.ti_recovered  == ti)
        res.new_deaths[ti]     = np.count_nonzero(self.ti_dead       == ti)
        res.cum_deaths[ti]     = np.sum(res['new_deaths'][:ti+1])
        return

    # --- main states
    def make_susceptible(self):
        """
        Agents all start “unexposed.” This method uses an age-based probability
        to break out of unexposed into susceptible. By default, it calls
        p_unexp2sus, which can be age-based or a simpler function.
        """
        never_exposed = self.unexposed.uids
        prob_sus = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = prob_sus
        self.unexposed[never_exposed]   = ~prob_sus
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """When agents die, remove them from relevant states."""
        for state in [
            "susceptible","infected","prepatent","acute","subclinical",
            "chronic","recovered",
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Called near the start of each timestep by starsim. 
        This method updates the progression of the disease and transitions between states.
        """
        ti = self.sim.ti
        self.make_susceptible()
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    # --- transitions
    def progress_to_prepatent(self, ti):
        """
        Agents flagged to have become prepatent on time ti => set them infected & states
        """
        # We simply re-check if self.prepatent & (ti_prepatent==ti).
        # Usually inside set_prognoses() we set ti_prepatent=ti for new infections.
        idx = (self.prepatent & (self.ti_prepatent==ti)).uids
        self.prepatent[idx]   = True
        self.susceptible[idx] = False
        self.unexposed[idx]   = False
        self.infected[idx]    = True
        self.infected_ever[idx]= True
        self.n_infections[idx]+= 1.0
        self.infectiousness[idx] = self.pars.tai*self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        prepatent -> acute or subclinical as per ti_acute, ti_subclinical times
        """
        # prepatent -> acute
        p2a = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[p2a] = True
        self.prepatent[p2a] = False
        self.infectiousness[p2a] = self.pars.tai

        # prepatent -> subcl
        p2s = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[p2s] = True
        self.prepatent[p2s] = False
        self.infectiousness[p2s] = self.pars.tai*self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        # acute -> chronic
        a2c = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[a2c] = True
        self.acute[a2c]   = False
        self.infectiousness[a2c] = self.pars.tai*self.pars.tcri

        # subclinical -> chronic
        s2c = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[s2c] = True
        self.subclinical[s2c] = False
        self.infectiousness[s2c] = self.pars.tai*self.pars.tcri
        return

    def progress_to_dead(self, ti):
        """
        Request agent deaths for those who are scheduled to die now
        """
        to_die = (self.ti_dead <= ti).uids
        if len(to_die):
            self.sim.people.request_death(to_die)
        return

    def progress_to_recovered(self, ti):
        # acute -> recovered
        a2r = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[a2r] = True
        self.acute[a2r]     = False
        self.infected[a2r]  = False
        self.infectiousness[a2r] = 0.0

        # subcl -> recovered
        s2r = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[s2r] = True
        self.subclinical[s2r]= False
        self.infected[s2r]  = False
        self.infectiousness[s2r] = 0.0
        return

    def progress_to_susceptible(self, ti):
        rec2sus = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2sus] = True
        self.recovered[rec2sus]   = False
        # e.g. wane immunity
        self.update_immunity(rec2sus)
        return

    # --- durations
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        dur_prep_days = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep_yrs  = dur_prep_days*DAY_PER_YEAR
        return sc.randround(dur_prep_yrs/dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        days = self.pars.dur_inf_dist.rvs(uids)*DAYS_PER_WEEK
        yrs  = days*DAY_PER_YEAR
        return sc.randround(yrs/dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        days = self.pars.dur_inf_dist.rvs(uids)*DAYS_PER_WEEK
        yrs  = days*DAY_PER_YEAR
        return sc.randround(yrs/dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        days = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        yrs  = days*DAY_PER_YEAR
        return sc.randround(yrs/dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        days = self.pars.dur_rec_dist.rvs(uids).astype(float)
        yrs  = days*DAY_PER_YEAR
        return sc.randround(yrs/dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        days = self.pars.dur_chro_dist.rvs(uids).astype(float)*DAYS_PER_WEEK
        yrs  = days*DAY_PER_YEAR
        return sc.randround(yrs/dt)

    # --- parameter-based “function” overrides
    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Return the mean param as a function of each person's cfu_dose."""
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Return the std param as a function of cfu_dose."""
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """Placeholder: everyone becomes susceptible from unexposed each step."""
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Example function for age-based probability to become susceptible, referencing
        a logistic transition from ages <20 to >=20. 
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        ages = sim.people.age[uids]
        p2 = sigmoid(ages, sat_age, slope)
        p1 = sigmoid(ages - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            # fraction who newly crossed from p1->p2
            p_sus = (p2 - p1)/(1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of chronic carriage, scaled by gall bladder stone prevalence p_gall.
        We identify the age bin and whether agent is female vs male.
        """
        age_int = digitize_ages_1yr(sim.people.age[uids])
        p_cpg   = module.pars.p_cpg
        p_gall  = module.pars.p_gall
        fem_idxs= sim.people.female[uids].astype(int)  # 0 or 1
        return p_cpg * p_gall[age_int, fem_idxs]

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simplified version ignoring gallstones, returning a single p_cpg for all.
        """
        return np.full(len(uids), fill_value=module.pars.p_cpg, dtype=float)

    # --- define prognoses
    def set_prognoses(self, uids, source_uids=None):
        """
        For new exposures (prepatent). We define how each agent will move
        from prepatent -> acute/subcl -> possibly chronic -> recovered, etc.
        """
        ti = self.sim.ti
        p  = self.pars
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # durations in # of timesteps
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Decide who is acute vs subclinical
        a, s = p.p_acute.filter(uids, both=True)
        self.ti_acute[a]         = ti + dur_pre[np.isin(uids, a)]
        self.ti_subclinical[s]   = ti + dur_pre[np.isin(uids, s)]

        # For the acute group: when do they seek treatment
        wtime = self.get_wait_duration(a)
        self.ti_seek_trtmnt[a]  = self.ti_acute[a] + wtime

        # Decide who becomes chronic from acute / subclinical
        a2c = a[p.d_chro.filter(a)]
        s2c = s[p.d_chro.filter(s)]

        # Set their ti_chronic
        a_dur = self.get_acute_duration_by_age(a2c)
        s_dur = self.get_subclinical_duration_by_age(s2c)
        self.ti_chronic[a2c] = self.ti_acute[a2c] + a_dur
        self.ti_chronic[s2c] = self.ti_subclinical[s2c] + s_dur

        # Among those who do become chronic, some might eventually recover
        # after a certain chronic duration
        a2c_rec = a2c[p.p_rec.filter(a2c)]
        s2c_rec = s2c[p.p_rec.filter(s2c)]
        rec_ids = a2c_rec.concat(s2c_rec)
        chro_dur= self.get_chronic_duration(rec_ids)
        self.ti_recovered[rec_ids] = self.ti_chronic[rec_ids] + chro_dur

        # Among the acute group who do NOT become chronic, they either recover or die
        can_die = np.setdiff1d(a, a2c)
        dead_bool = p.p_death.filter(can_die)
        a_rec = can_die[~dead_bool]
        dead_list = can_die[dead_bool]
        if len(dead_list):
            a_dur_dead = self.get_acute_duration_by_age(dead_list)
            self.ti_dead[dead_list] = self.ti_acute[dead_list]+ a_dur_dead

        # Among the subclinical group who do NOT become chronic, they recover
        s_rec = np.setdiff1d(s, s2c)

        # For these recoverers (both from acute or subclinical)
        # set their ti_recovered
        d_a = self.get_acute_duration_by_age(a_rec)
        d_s = self.get_subclinical_duration_by_age(s_rec)
        self.ti_recovered[a_rec] = self.ti_acute[a_rec] + d_a
        self.ti_recovered[s_rec] = self.ti_subclinical[s_rec] + d_s

        # After “recovered”, define how long until they become susceptible again
        rec_all = rec_ids.concat(a_rec).concat(s_rec)
        rec_dur = self.get_recovered_duration(rec_all)
        self.ti_susceptible[rec_all] = self.ti_recovered[rec_all] + rec_dur
        return

    # --- final infection updates
    def make_new_cases(self):
        """
        Called by starsim each step to handle new transmissions
        (both contact-based and environment-based).
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Standard CRN approach: For each edge, sample whether infection occurs,
        skipping if no network or if “beta=0”.
        For Typhoid, we assume the actual probability from
        contact is derived from “exposure2contact_rate,” ignoring the typical
        “beta” approach by forcing it to 1.0.
        """
        new_cases = []
        sources   = []
        networks  = []
        dt = self.sim.dt

        # Validate each network’s “beta” and fetch edges / handle CRN
        # Usually we'd do “beta_per_dt.” We'll ignore and set it =1
        # to replicate “exposure2contact_rate” usage
        # 
        # We create a local function to handle probability of contacts -> infection

        # Build a dictionary of networks => betas
        if isinstance(self.pars.beta, dict):
            betamap = self.pars.beta.copy()
        else:
            betamap = {}
        netkeys = list(self.sim.networks.keys())
        for k in list(betamap.keys()):
            if k not in netkeys:
                # We skip or raise error. 
                # For demonstration, let's skip this key if net not present
                betamap.pop(k)

        rel_trans = self.rel_trans.asnew(self.infectious*self.rel_trans)
        iindex=0
        for nkey, net in self.sim.networks.items():
            if not len(net):
                continue
            # Each nkey should have [val0,val1], but we only handle one direction here
            nbetas = betamap.get(nkey, [0,0])
            edges  = net.edges

            # The code below is quite similar to the standard
            # “compute_transmission” logic in e.g. Infect()
            for sidebeta in nbetas[:1]:  # we just pick 1 side for demonstration
                if sidebeta==0:
                    continue
                src = edges.p1
                trg = edges.p2

                # Probability of infection =
                #   p_resp[trg] = (infectiousness[src]/tai)*rel_trans[src]*(exposure2contact_rate/dt)
                #   p_infc[trg] = rel_sus[trg]*susceptibility[trg]* p_resp[trg]
                self.p_resp[trg] = (self.infectiousness[src]/self.pars.tai)*rel_trans[src]*((self.pars.transmission.exposure2contact_rate)*dt)
                new_bool = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
                new_cases.append(trg[new_bool])
                sources.append(src[new_bool])
                networks.append(np.full(np.count_nonzero(new_bool), fill_value=iindex, dtype=int))

            iindex+=1

        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            _nets   = np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources   = np.empty(0, dtype=int)

        if len(new_cases):
            # For contact-based transmissions, we treat them as a “high dose”
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi*1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Example usage: environment -> agent.
        If the sim's demographics includes a "environmentalpool", we do env-based transmission:
        Everyone susceptible gets a certain cfu_dose => probability => new infection
        Meanwhile, infected agents can shed CFUs into that environment.
        """
        if not self.pars.has_environment:
            return []

        # Retrieve environment module from demographics
        # This is hypothetical code for demonstration.
        environment = self.sim.demographics.get('environmentalpool', None)
        if environment is None:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        p  = self.pars

        # Let’s define a hypothetical usage:
        susc_uids = (self.susceptible).uids
        # Exposures might be “(some daily rate)* dt”. Then cfu_dose is cfu_conc * volume.

        # Here we assume environment has .sv.cfu_conc array, etc.
        # We'll define a simple logic:
        # 1) Each susceptible picks cfu_dose based on environment.cfu_conc
        # 2) Probability infection => we set new infections
        # 3) Infectious folks shed back into environment ~ sum(infectiousness)

        # 1) cfu dose
        # placeholders for environment
        env_cfuc   = environment.sv.get('cfu_conc', np.zeros(ti+1))
        if len(env_cfuc)<=ti:
            # Possibly environment is not advanced enough?
            return []

        # We store cfu_dose for susceptible
        self.cfu_dose_per_exposure[susc_uids] = env_cfuc[ti]*1.0
        # Typically you'd do something more advanced, e.g. multiply by dt, handle assimilation, etc.

        # Probability of infection
        new_bool = p.transmission.env2ppl_p_inf.filter(susc_uids)
        new_cases = susc_uids[new_bool]
        if len(new_cases):
            # By default, “cfu_dose[new_cases] = cfu_dose_per_exposure[new_cases]”
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(ti)
            self.infc_origin[new_cases] = TransmissionRoute.ENVIRONMENT.value

        # Meanwhile shed from infected
        total_shedded = (self.rel_trans[self.infected]*self.infectiousness[self.infected]).sum()
        environment.sv['cfu_conc'][ti] += total_shedded*dt  # or some factor
        return new_cases

    # Probability-of-infection function placeholders
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment, uses e.g. dose response curve:
        p_response = 1- (1 + cfu_dose * ((2^(1/alpha)-1)/n50))^(-alpha)
        then p_infc = 1- (1- [rel_sus * susceptibility * p_response]) ^ #exposures
        """
        # simple approach
        cfu = module.cfu_dose_per_exposure[uids]
        alpha = module.pars.drc_alpha
        n50   = module.pars.drc_n50
        # dose response
        p_resp = 1.0 - (1.0 + cfu*((2.0**(1.0/alpha) -1.0)/n50))**(-alpha)
        # final
        prod = module.rel_sus[uids]*module.susceptibility[uids]*p_resp
        # number_exposures => 1 for demonstration
        return (np.random.random(len(uids)) < prod).astype(bool)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact route, simply p_infc = rel_sus*susceptibility*p_resp
        """
        # p_resp was set in code as p_resp[trg], we can interpret it as a direct “prob.”
        prob = module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]
        return (np.random.random(len(uids)) < prob).astype(bool)

    def drc(self, cfu_dose):
        """
        Example dose-response curve for environment route
        same as infection_prob_function_env's snippet
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        p_response = 1.0 - (1.0 + cfu_dose*((2.0**(1.0/alpha)-1.0)/n50))**(-alpha)
        return p_response

    def update_immunity(self, uids):
        """
        We do “(1-tppi)**N_infections.” Could also implement a wane or skipping, etc.
        """
        self.susceptibility[uids] = (1.0-self.pars.tppi)**(self.n_infections[uids])
        return


# -------------- Additional standalone function -------------- #

def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Example that divides up infancy into 6m,3y,6y checks, referencing
    p_unexp2sus_6m, p_unexp2sus_3y, p_unexp2sus_6y.
    If someone crosses these age “anniversaries,” they get a random draw
    to move unexposed->susceptible.
    """
    p_sus = np.zeros(len(uids), dtype=float)
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # detect who crosses from <6m to >=6m
    c1 = _detect_age_anniversary(sim, _6m)
    c2 = _detect_age_anniversary(sim, _3y)
    c3 = _detect_age_anniversary(sim, _6y)

    # for those who cross the boundary, sample from the respective param
    idx_6m = uids[c1[uids]]
    idx_3y = uids[c2[uids]]
    idx_6y = uids[c3[uids]]

    p_sus_6m = module.pars.p_unexp2sus_6m.filter(idx_6m)
    p_sus_3y = module.pars.p_unexp2sus_3y.filter(idx_3y)
    p_sus_6y = module.pars.p_unexp2sus_6y.filter(idx_6y)

    # place in the p_sus array
    if len(idx_6m):
        p_sus[np.isin(uids, idx_6m)] = p_sus_6m
    if len(idx_3y):
        p_sus[np.isin(uids, idx_3y)] = p_sus_3y
    if len(idx_6y):
        p_sus[np.isin(uids, idx_6y)] = p_sus_6y

    return p_sus


def _detect_age_anniversary(sim, boundary_age):
    """
    Return a boolean mask of shape (n_agents,) that is True for any agent who
    has just crossed boundary_age between last step and current step.
    If dt is 1.0 or smaller, we can do simpler checks:
        (age- dt < boundary_age <= age).
    """
    age_prev = sim.people.age - sim.dt
    age_next = sim.people.age
    return ((age_prev < boundary_age) & (age_next >= boundary_age))


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    For a given set of bins [b0, b1, b2...] and param values [v0, v1, ...],
    return a function that, given an array of ages, indexes into par_bin_values
    for whichever bin the agent's age belongs to.

    Example:
        age_bins = np.array([0, 2, 5, 120])
        par_vals = np.array([904.4, 240.9, 0.0])
        f = stratify_parameter_by_age(age_bins, par_vals)
        f(25) => 0.0
    """
    def age_stratified_parameter(age):
        bin_index = digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter