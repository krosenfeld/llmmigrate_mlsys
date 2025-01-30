"""typhoid.py - Example Typhoid model refactored for the starsim library."""

import numpy as np
import sciris as sc
import starsim as ss

__all__ = [
    "Typhoid",                           # Main disease class
    "unexp2sus_childhood_prob_function_gauld2018",  # Example age-based function
]

#------------------------------------------------------------------------
# Simple definitions to replace references to external libraries
#------------------------------------------------------------------------

DAY2YEAR       = 1.0/365.0
DAYS_PER_WEEK  = 7.0
DAYS_PER_YEAR  = 365.0

class TransmissionRoute:
    """ Simple enumerations for route of infection. """
    CONTACT      = 1
    ENVIRONMENT  = 2

def digitize_ages(ages, bin_edges):
    """
    Return indices of the bins to which each value in ages belongs.

    Example:
        bin_edges = [0, 5, 15, 120]
        idx = digitize_ages(ages, bin_edges)
    """
    return np.searchsorted(bin_edges, ages, side='right') - 1

def digitize_ages_1yr(ages):
    """ Sample function to bin ages by 1-year intervals. """
    # For simpler demonstration, just floor the age to the nearest integer
    return np.floor(ages).astype(int)

def load_dataset(name):
    """
    Stub function to retrieve dataset by name. Replace with real data or logic.
    Returns dummy data for 'prepatent_dur_dist_pars' or 'gallstone_probs'.
    """
    if name == "prepatent_dur_dist_pars":
        # Example example distribution parameters
        return {
            "mean_dur": {"lo": 1.2, "me": 2.0, "hi": 3.5},
            "std_dur":  {"lo": 0.8, "me": 1.1, "hi": 1.5},
        }
    if name == "gallstone_probs":
        # Probability of gallstones by age bin & sex: for demonstration,
        # assume up to 120 y, and sex=[False, True] => shape (120,2)
        arr = np.zeros((121,2))
        # Fill with small increasing probabilities
        for a in range(121):
            base = 0.001 + 0.0001*a
            arr[a,0] = base       # male
            arr[a,1] = base*1.3   # female slightly higher
        return arr
    return {}

def double_sigmoid_tanh(x, l1, l2, l3, x_12, x_23):
    """
    Example triple-level piecewise function (stub). You can replace with a real
    function if needed.
    """
    # For demonstration, we'll do a simple piecewise:
    return np.where(x < x_12, l1,
           np.where(x < x_23, l2, l3))

def sigmoid(x, xmid, slope):
    """
    Sigmoid function used for age-based transitions.
    """
    return 1./(1. + np.exp(-slope*(x - xmid)))


#------------------------------------------------------------------------
# Utility functions for age-based stratification
#------------------------------------------------------------------------

def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a function that maps a single age or array of ages
    to the parameter value assigned to that age bin.

    Example:
        age_bin_edges = [0, 2, 5, 120]
        par_bin_values = [904.4, 240.9, 0.0]  # length = #bins - 1
        fn = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        out = fn(age_arr)
    """
    def age_stratified_parameter(age):
        idx = digitize_ages(age, age_bin_edges)
        return par_bin_values[idx]
    return age_stratified_parameter


#------------------------------------------------------------------------
# MAIN DISEASE CLASS
#------------------------------------------------------------------------

class Typhoid(ss.Disease):
    """
    A sample Typhoid disease model, refactored to use starsim functionality only,
    with placeholders for data and external references. Replace the local stubs
    with your actual code or references as needed.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        # ---------------------------------------------------------------------
        # Provide default parameters (stubs can be replaced with real logic)
        # ---------------------------------------------------------------------
        prepatent_dpars = load_dataset("prepatent_dur_dist_pars")
        gallstone_probs = load_dataset("gallstone_probs")

        self.define_pars(
            # Basic infection seeding
            init_prev = ss.bernoulli(p=0.005),

            # Probability of unexposed -> susceptible
            p_unexp2sus_6m = ss.bernoulli(p=0.14),
            p_unexp2sus_3y = ss.bernoulli(p=0.29),
            p_unexp2sus_6y = ss.bernoulli(p=0.61),
            p_unexp2sus    = ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age = 20.0,
            unexp2sus_slope          = 1.0,

            # Prepatent stage distributions
            prep_dur_dpars = prepatent_dpars,
            prep_dur_fun   = double_sigmoid_tanh,
            dur_prep_dist  = ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                           std=self.prepatent_std_dur_function),

            cfu_lo_me = 5_050_000.0,
            cfu_me_hi = 55_000_000.0,

            # Immunity example placeholders
            immunity_age_bins       = [0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur      = [940.4, 240.9, 0.0, 0.0],
            immunity_decay          = [505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response = [1.0, 1.0, 1.0, 1.0],

            # Probability of acute infection
            p_acute      = ss.bernoulli(p=0.16),
            inf_dur_th_age   = 30.0,   # threshold in years
            inf_dur_mean_le  = 1.172,  # for age < threshold
            inf_dur_std_le   = 0.483,
            inf_dur_mean_geq = 1.172,  # for age >= threshold
            inf_dur_std_geq  = 0.788,
            dur_inf_dist     = ss.lognorm_ex(mean=self.inf_dur_mean,
                                             std=self.inf_dur_std),
            dur_wait2treatment = ss.lognorm_ex(mean=2.33, std=0.54),

            # Chronic carriers
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=gallstone_probs,
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovery
            dur_rec_dist=ss.constant(v=1.0),

            # Probability of death from acute
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness/within-host
            tai=40_000.0,   # Infectiousness scale factor
            tpri=0.5,       # relative prepatent
            tsri=1.0,       # relative subclinical
            tcri=0.241,     # relative chronic
            tppi=0.98,      # repeated infection immunity
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment placeholders
            has_environment=None,

            # Combined parameters for transmission
            transmission = ss.Pars(
                env2ppl_p_inf     = ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate = 1.0,
                ppl2ppl_p_inf     = ss.bernoulli(p=self.infection_prob_function_contact),
                p_route           = ss.uniform(),
            ),

            beta=None,  # We set or validate in init_pre
        )
        self.update_pars(pars, *args, **kwargs)

        # Precompute partial prepatent distribution lookups
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Age-based immunity placeholders
        p = self.pars
        p.immunity_age_bins = np.array(p.immunity_age_bins, dtype=float)
        p.immunity_fixed_dur = np.array(p.immunity_fixed_dur, dtype=float)
        p.immunity_decay = np.array(p.immunity_decay, dtype=float)
        p.immunity_max_acq_response = np.array(p.immunity_max_acq_response, dtype=float)

        self.imm_fixed_dur   = stratify_parameter_by_age(
            p.immunity_age_bins, p.immunity_fixed_dur / DAYS_PER_YEAR
        )
        self.imm_waning_time = stratify_parameter_by_age(
            p.immunity_age_bins, p.immunity_decay / DAYS_PER_YEAR
        )
        self.imm_peak        = stratify_parameter_by_age(
            p.immunity_age_bins, p.immunity_max_acq_response
        )

        # ---------------------------------------------------------------------
        # Boolean and float states
        # ---------------------------------------------------------------------
        self.define_states(
            ss.State('susceptible',   default=False),
            ss.State('infected',      default=False),
            ss.State('unexposed',     default=True),
            ss.State('prepatent',     default=False),
            ss.State('acute',         default=False),
            ss.State('subclinical',   default=False),
            ss.State('chronic',       default=False),
            ss.State('recovered',     default=False),
            ss.State('infected_ever', default=False),

            ss.FloatArr('n_exposures',       0.0),
            ss.FloatArr('exposure_amount',   0.0),
            ss.FloatArr('cfu_dose_per_exposure', 0.0),
            ss.FloatArr('cfu_dose',         0.0),
            ss.FloatArr('infectiousness',   0.0),
            ss.FloatArr('n_infections',     0.0),

            ss.FloatArr('susceptibility',   1.0),
            ss.FloatArr('immunity_acquired', 0.0),

            ss.FloatArr('p_resp',    0.0),
            ss.FloatArr('p_infc',    0.0),
            ss.FloatArr('p_route',   0.0),
            ss.FloatArr('infc_origin', np.nan),
            ss.FloatArr('rel_sus',   1.0),
            ss.FloatArr('rel_trans', 1.0),

            ss.FloatArr('ti_infected'),
            ss.FloatArr('ti_susceptible'),
            ss.FloatArr('ti_prepatent'),
            ss.FloatArr('ti_subclinical'),
            ss.FloatArr('ti_acute'),
            ss.FloatArr('ti_seek_trtmnt'),
            ss.FloatArr('ti_chronic'),
            ss.FloatArr('ti_recovered'),
            ss.FloatArr('ti_dead'),
        )

        # RNG placeholders
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    # -------------------------------------------------------------------------
    # Initialization & Validation
    # -------------------------------------------------------------------------
    def init_pre(self, sim):
        """Set up any needed validations or default parameters before the run."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        If no beta is supplied and we have networks, set it so that beta_per_dt=1.
        Hence, effectively forcing contact-based transitions to rely on the
        custom infection functions rather than scaling by beta.
        """
        if len(self.sim.networks) == 0:
            return

        if 'beta' not in self.pars:
            errormsg = f'Disease {self.name} is missing "beta".'
            raise sc.KeyNotFoundError(errormsg)

        if self.pars.beta is None:
            # Force effective beta=1.0 when converted to per-timestep
            # => means no extra scaling from the starim side
            self.pars.beta = 1./self.sim.dt

        # If scalar, broadcast to all networks
        if sc.isnumber(self.pars.beta):
            beta_val = self.pars.beta
            newmap = {}
            for net_key in self.sim.networks.keys():
                newmap[net_key] = [beta_val, beta_val]
            self.pars.beta = newmap
        elif isinstance(self.pars.beta, dict):
            # Check that each entry is well-formed
            for k, val in self.pars.beta.items():
                if sc.isnumber(val):
                    self.pars.beta[k] = [val, val]
        return

    def validate_environment(self):
        """Check whether an 'environmentalpool' module is loaded, if so, set has_environment=True."""
        try:
            # If "environmentalpool" is present in self.sim.demographics, set True
            if 'environmentalpool' in self.sim.demographics.str_keys():
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
        except:  # If no demographics or key missing
            self.pars.has_environment = False
        return

    def init_post(self):
        """
        Assign initial conditions, for example, everyone starts in 'unexposed' and
        some move to 'susceptible'; also seed infections if init_prev is not None.
        """
        super().init_post()

        # By default, everyone is unexposed => move them to susceptible if needed
        self.make_susceptible()

        # If we want to seed infections
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
        else:
            # Seed from the susceptible group
            newly_infected = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(newly_infected)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(newly_infected)
        return

    def prepare_partial_prep_funs(self):
        """
        Prepare partial functions returning mean/std for each agent's
        prepatent duration distribution, depending on agent's CFU dose.
        """
        def partial_mean(cfu):
            l1 = self.pars.prep_dur_dpars["mean_dur"]["lo"]
            l2 = self.pars.prep_dur_dpars["mean_dur"]["me"]
            l3 = self.pars.prep_dur_dpars["mean_dur"]["hi"]
            return self.pars.prep_dur_fun(cfu, l1, l2, l3,
                                          x_12=self.pars.cfu_lo_me,
                                          x_23=self.pars.cfu_me_hi)

        def partial_std(cfu):
            l1 = self.pars.prep_dur_dpars["std_dur"]["lo"]
            l2 = self.pars.prep_dur_dpars["std_dur"]["me"]
            l3 = self.pars.prep_dur_dpars["std_dur"]["hi"]
            return self.pars.prep_dur_fun(cfu, l1, l2, l3,
                                          x_12=self.pars.cfu_lo_me,
                                          x_23=self.pars.cfu_me_hi)
        return partial_mean, partial_std

    # -------------------------------------------------------------------------
    # Key property shortcuts
    # -------------------------------------------------------------------------
    @property
    def infectious(self):
        """In starsim, used to determine who can infect others."""
        return self.infected

    @property
    def asymptomatic(self):
        """All possible 'hidden' infection states."""
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        """All possible 'visible' infection states."""
        return self.acute

    # -------------------------------------------------------------------------
    # Creating Results
    # -------------------------------------------------------------------------
    def init_results(self):
        super().init_results()
        npts = self.sim.npts
        # Create module-named results with scale, etc.
        self.results += [
            ss.Result(name='prevalence',      module=self.name, shape=npts, dtype=float, scale=False),
            ss.Result(name='new_infections',  module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='cum_infections',  module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_susceptible', module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_prepatent',   module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_acute',       module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='cum_acute',       module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_subclinical', module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_chronic',     module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_recovered',   module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='new_deaths',      module=self.name, shape=npts, dtype=int,   scale=True),
            ss.Result(name='cum_deaths',      module=self.name, shape=npts, dtype=int,   scale=True),
        ]
        return

    # -------------------------------------------------------------------------
    # State-based and time-based updates
    # -------------------------------------------------------------------------
    def make_susceptible(self):
        """
        By default, everyone is initially unexposed (fully immune). This function
        moves those in unexposed => susceptible, based on an age-based function
        or probability distribution. If no function is given, everyone simply
        transitions to 'susceptible' automatically.
        """
        never_exposed = self.unexposed.uids
        # p_unexp2sus is a Dist with rvs() => boolean mask
        newly_sus = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[newly_sus] = True
        self.unexposed[newly_sus]   = False
        self.ti_susceptible[newly_sus] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Reset states for any agents who died on this timestep. In starsim,
        step_die() triggers calls to each disease's step_die() method. For Typhoid,
        we clear all disease states for them.
        """
        for state in [
            "susceptible","infected","prepatent","acute","subclinical","chronic","recovered"
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Update disease progressions. Typically called once per time step in the sim,
        before new infections occur. The typical order:

           1) Move unexposed->susceptible
           2) Move prepatent-> acute/subclinical
           3) Move acute/subclinical-> chronic or recovered or dead
           4) Possibly re-susceptible if recovered
        """
        ti = self.sim.ti
        self.make_susceptible()
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def progress_to_prepatent(self, ti):
        """
        For newly infected people, set them to the prepatent state, and remove them from susceptible/unexposed.
        Mark them as infected, record infection time.
        """
        new_i = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[new_i]    = True
        self.susceptible[new_i]  = False
        self.unexposed[new_i]    = False
        self.infected[new_i]     = True
        self.infected_ever[new_i] = True
        self.n_infections[new_i] += 1.0
        self.infectiousness[new_i] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """ prepatent -> acute or subclinical """
        # prepatent->acute
        prep2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acu]      = True
        self.prepatent[prep2acu]  = False
        self.infectiousness[prep2acu] = self.pars.tai

        # prepatent->subclinical
        prep2sub = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2sub]   = True
        self.prepatent[prep2sub]     = False
        self.infectiousness[prep2sub] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        Move acute->chronic or subclinical->chronic
        """
        # acute->chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro]  = True
        self.acute[acu2chro]    = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical->chronic
        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro]  = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self, ti):
        """
        Any scheduled mortalities this step become actual. We just queue them for
        removal from the sim. The sim will call self.update_death() in step_die().
        """
        dead = (self.ti_dead <= ti).uids
        if len(dead):
            self.sim.people.request_death(dead)
        return

    def progress_to_recovered(self, ti):
        """
        Agents finishing acute/subclinical become recovered, clearing infection.
        """
        # acute->recovered
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec]  = True
        self.acute[acu2rec]      = False
        self.infected[acu2rec]   = False
        self.infectiousness[acu2rec] = 0.0

        # subclinical->recovered
        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec]  = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec]   = False
        self.infectiousness[sub2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        """
        After a short 'recovered' period, re-susceptible if they do not remain immune.
        """
        rec2sus = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2sus] = True
        self.recovered[rec2sus]   = False
        self.update_immunity(rec2sus)
        return

    # -------------------------------------------------------------------------
    # Durations
    # -------------------------------------------------------------------------
    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Return mean prepatent durations as a function of cfu_dose of each agent."""
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Return standard deviations of prepatent durations as a function of agent's cfu_dose."""
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """ Simplest version: everyone moves unexposed->susceptible with prob=1. """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Example age-based approach for how unexposed => susceptible. Uses a
        smooth function with saturating age and slope, to approximate Gauld 2018.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        ages    = sim.people.age[uids]
        p2 = sigmoid(ages,      sat_age, slope)
        p1 = sigmoid(ages-sim.dt, sat_age, slope)
        if sim.ti == 0:
            # On the first step, interpret entire difference as probability
            out = p2
        else:
            out = (p2 - p1)/ np.clip((1.0 - p1), 1e-9, None)
        # Bound to [0,1]
        out = np.clip(out, 0.0, 1.0)
        return out

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Age-based gallstone probability from a data array. Multiply by base p_cpg.
        """
        p   = module.pars
        idx = digitize_ages_1yr(sim.people.age[uids])
        # Since gallstone array is shape (121,2), clamp idx to max 120
        idx = np.clip(idx, 0, 120)
        female_mask = sim.people.female[uids].astype(int)
        out = p.p_cpg * p.p_gall[idx, female_mask]
        return out

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """Simplest: everyone has same p_cpg => p_chronic."""
        return np.ones(len(uids))*module.pars.p_cpg

    def will_become_chronic_carrier(self, uids):
        """Use d_chro Dist to filter which UIDs become chronic carriers."""
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define durations of each disease stage and transitions. 
        For newly infected: define prepatent -> acute or subclinical -> possibly chronic, recovered, or death.
        """
        if len(uids) == 0:
            return

        p = self.pars
        ti= self.sim.ti
        dt= self.sim.dt

        # At infection
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # Prepatent durations (in days => convert to # timesteps)
        dur_pre = sc.randround(
            p.dur_prep_dist.rvs(uids)*DAY2YEAR / dt
        )

        # Decide acute vs subclinical
        acu, sub = p.p_acute.filter(uids, both=True)

        self.ti_acute[acu]       = ti + dur_pre[np.isin(uids, acu)]
        self.ti_subclinical[sub] = ti + dur_pre[np.isin(uids, sub)]

        # Time until (acute) tries to seek treatment
        dur_wait = sc.randround(p.dur_wait2treatment.rvs(acu)*DAY2YEAR / dt)
        self.ti_seek_trtmnt[acu] = self.ti_acute[acu] + dur_wait

        # Who becomes chronic from each path
        acu2chro = self.will_become_chronic_carrier(acu)
        sub2chro = self.will_become_chronic_carrier(sub)

        # Time to become chronic
        dur_acu = sc.randround(p.dur_inf_dist.rvs(acu2chro)*DAYS_PER_WEEK*DAY2YEAR/dt)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        dur_sub = sc.randround(p.dur_inf_dist.rvs(sub2chro)*DAYS_PER_WEEK*DAY2YEAR/dt)
        self.ti_chronic[sub2chro] = self.ti_subclinical[sub2chro] + dur_sub

        # Decide which of those chronic carriers might recover
        chro2rec_uids = acu2chro[p.p_rec.filter(acu2chro)]
        chro2rec_uids = chro2rec_uids.concat(sub2chro[p.p_rec.filter(sub2chro)])
        dur_chro = sc.randround(p.dur_chro_dist.rvs(chro2rec_uids)*DAYS_PER_WEEK*DAY2YEAR/dt)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # The others who do not become chronic: they either recover or die from acute
        can_die     = np.setdiff1d(acu, acu2chro)
        will_die    = p.p_death.filter(can_die)
        acu2die     = can_die[will_die]
        acu2recover = can_die[~will_die]

        # subclinical that do not become chronic => sub2recover
        sub2recover = np.setdiff1d(sub, sub2chro)
        all_recover = acu2recover.concat(sub2recover).concat(chro2rec_uids)

        # If they recover from acute, define time
        dur_acu = sc.randround(p.dur_inf_dist.rvs(acu2recover)*DAYS_PER_WEEK*DAY2YEAR/dt)
        self.ti_recovered[acu2recover] = self.ti_acute[acu2recover] + dur_acu

        dur_sub = sc.randround(p.dur_inf_dist.rvs(sub2recover)*DAYS_PER_WEEK*DAY2YEAR/dt)
        self.ti_recovered[sub2recover] = self.ti_subclinical[sub2recover] + dur_sub

        # Death schedule
        if len(acu2die):
            dur_die = sc.randround(p.dur_inf_dist.rvs(acu2die)*DAYS_PER_WEEK*DAY2YEAR/dt)
            self.ti_dead[acu2die] = self.ti_acute[acu2die] + dur_die

        # Then, from recovered => susceptible after some days
        dur_rec = sc.randround(p.dur_rec_dist.rvs(all_recover)*DAY2YEAR/dt)
        self.ti_susceptible[all_recover] = self.ti_recovered[all_recover] + dur_rec
        return

    # -------------------------------------------------------------------------
    # Transmission
    # -------------------------------------------------------------------------
    def make_new_cases(self):
        """ If multiple routes (contact, environment, etc.), call them in sequence. """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Contact-based transmission. By default, rely on self.pars.transmission.exposure2contact_rate
        and the function infection_prob_function_contact().
        """
        sims = []
        new_cases, sources, networks = [], [], []
        dt = self.sim.dt

        # Retrieve the dictionary of betas from self.pars.beta, matching the networks in self.sim.networks
        if not len(self.sim.networks):
            return [], [], []

        # Since we are ignoring standard starsim betas, we only account for
        # "exposure2contact_rate" to define how many exposures happen in a time step.
        # The actual infection is computed by a function in infection_prob_function_contact().
        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            edges = net.edges
            # For sources
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # Typically, we consider edges in both directions, but here we only
            # do one direction for demonstration. Use contact = net.p1->p2
            src = edges.p1
            trg = edges.p2

            # Probability of infection
            self.p_resp[trg] = (
                (self.infectiousness[src]/self.pars.tai)
                * rel_trans[src]
                * ((self.pars.transmission.exposure2contact_rate / DAYS_PER_YEAR)*dt)
            )

            # Probability of actual infection
            new_flags = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
            these_new = trg[new_flags]
            these_src = src[new_flags]

            new_cases.append(these_new)
            sources.append(these_src)
            networks.append(np.full(len(these_new), i, dtype=ss.dtypes.int))

        # Consolidate
        if new_cases:
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            return [], [], []

        # For each new infection, let's define cfu_dose to be high
        if len(new_cases):
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi*1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.CONTACT

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """ Example environment-based route, if 'environmentalpool' module is present. """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt

        # Retrieve environment module by name
        if 'environmentalpool' not in self.sim.demographics:
            return []
        environment = self.sim.demographics['environmentalpool']

        # For susceptible people, compute exposure
        suc = self.susceptible.uids
        # Hypothetical example: each time step, people have X exposures to environment
        self.exposure_amount[suc] = (
            (environment.pars.transmission.env2ppl_exposure_rate.rvs(len(suc)) / DAYS_PER_YEAR)
            * dt
        )
        self.n_exposures[suc] = self.exposure_amount[suc]/environment.pars.volume

        # cfu in environment => cfu dose per exposure
        self.cfu_dose_per_exposure[suc] = (
            environment.sv.cfu_conc[ti - 1]
            * (1.0/len(self.sim.people.auids))  # some fraction
            * environment.pars.transmission.rel_trans
        )

        # Now, infection probability from environment
        new_flags = self.pars.transmission.env2ppl_p_inf.filter(suc)
        new_cases = suc[new_flags]

        # For prepatent uses
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.ENVIRONMENT

        # Shedding from infected => environment
        eff_shed = (environment.pars.transmission.shedding_rate / DAYS_PER_YEAR)*dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        old_level = environment.sv.cfu_conc[ti]*environment.pars.volume
        new_level = (old_level + shedded_cfu*eff_shed)/environment.pars.volume
        environment.sv.cfu_conc[ti] = new_level

        # If environment has a ring buffer, update it
        bidx = (ti+1) % environment.buffer_isteps
        environment.sv.cfu_conc_buffer[bidx] = new_level
        return new_cases

    # -------------------------------------------------------------------------
    # Infectivity and immunity
    # -------------------------------------------------------------------------
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment. This calls module.drc(dose)
        for each agent, and multiplies by that agent's susceptibility, etc.
        """
        # Probability of responding to dose
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_sus  = module.susceptibility[uids]*module.rel_sus[uids]
        # If an agent has n_exposures>1, we do 1- (1- p_resp * p_sus)^n
        # For demonstration:
        out = 1.0 - (1.0 - p_resp*p_sus)**module.n_exposures[uids]
        return out

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability an agent becomes infected from contact with an infectious agent.
        """
        # Infectivity is module.p_resp[uids],
        # then we multiply by agent's susceptibility if needed
        return module.p_resp[uids]*module.susceptibility[uids]*module.rel_sus[uids]

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Return mean for infected durations (acute or subclinical) as function of age.
        """
        if uids is None:
            return np.array([])
        out = np.ones(len(uids))
        younger = sim.people.age[uids] < module.pars.inf_dur_th_age
        out[ younger] = module.pars.inf_dur_mean_le
        out[~younger] = module.pars.inf_dur_mean_geq
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Return stdev for infected durations (acute or subclinical) as function of age.
        """
        if uids is None:
            return np.array([])
        out = np.ones(len(uids))
        younger = sim.people.age[uids] < module.pars.inf_dur_th_age
        out[ younger] = module.pars.inf_dur_std_le
        out[~younger] = module.pars.inf_dur_std_geq
        return out

    def update_immunity(self, uids):
        """
        For demonstration: simple repeated-infections reduce susceptibility by factor tppi.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        # If implementing partial or time-limited immunity, apply or wane here.
        return

    def drc(self, cfu_dose):
        """ Dose-response curve: simple Enger/ QMRA style. """
        α = self.pars.drc_alpha
        n50= self.pars.drc_n50
        frac = (2.0**(1.0/α)-1.0)/n50
        p_resp = 1.0 - (1.0 + cfu_dose*frac)**(-α)
        return p_resp

    # -------------------------------------------------------------------------
    # Results
    # -------------------------------------------------------------------------
    def update_results(self):
        """Store relevant counts in results each step."""
        super().update_results()
        res = self.results
        ti  = self.sim.ti
        n   = np.count_nonzero(self.sim.people.alive)

        res.prevalence[ti]     = res.n_infected[ti]/n if n>0 else 0.0
        init_cases = self.n_initial_cases if (ti==0 and self.n_initial_cases) else 0
        new_i = np.count_nonzero(self.ti_prepatent == ti) + init_cases

        res.new_infections[ti]  = new_i
        res.cum_infections[ti]  = np.sum(res['new_infections'][:ti+1])
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]   = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti]       = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti]       = np.sum(res['new_acute'][:ti+1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]     = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti]   = np.count_nonzero(self.ti_recovered == ti)
        nd = np.count_nonzero(self.ti_dead == ti)
        res.new_deaths[ti]      = nd
        res.cum_deaths[ti]      = np.sum(res['new_deaths'][:ti+1])
        return


#------------------------------------------------------------------------
# Example function that can be used as input to p_unexp2sus
#------------------------------------------------------------------------

def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Example alternative approach to moving from unexposed->susceptible:
    at ages 6m, 3y, 6y, move a fraction of unexposed into susceptible.
    """
    p_sus = np.zeros(len(uids), dtype=float)
    # Age thresholds (years)
    t_6m  = 0.5
    t_3y  = 3.0
    t_6y  = 6.0

    # Detect who just crossed each threshold in this timestep
    def crossed_threshold(th):
        return ((sim.people.age - sim.dt) < th) & (sim.people.age >= th)

    became_6m = crossed_threshold(t_6m)
    became_3y = crossed_threshold(t_3y)
    became_6y = crossed_threshold(t_6y)

    # For demonstration, read from module
    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(np.count_nonzero(became_6m))
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(np.count_nonzero(became_3y))
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(np.count_nonzero(became_6y))

    return p_sus