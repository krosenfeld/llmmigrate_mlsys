"""
Typhoid model for starsim.
"""

import numpy as np
import sciris as sc
import starsim as ss

# ---------------------------------------------------------------------
# Minimal local definitions and placeholders (replacing typhoidsim.*)
# ---------------------------------------------------------------------

class TransmissionRoute:
    """
    Placeholder for enumerating routes; used to track whether infection
    came from contact or environment, etc.
    """
    ENVIRONMENT = 1
    CONTACT = 2

# Basic time conversions
DAY2YEAR = 1.0/365.0
DAYS_PER_WEEK = 7.0

def dummy_load_dataset(name):
    """
    Placeholder for loading external data. Returns example data.
    In practice, replace with actual data loading logic.
    """
    dummy_data = {
        "mean_dur": {"lo": 1.0,  "me": 2.0,  "hi": 3.0},
        "std_dur":  {"lo": 0.25, "me": 0.5,  "hi": 0.75},
    }
    if name == "prepatent_dur_dist_pars":
        return dummy_data
    if name == "gallstone_probs":
        # Probability of gallstones by [age, sex(0=female,1=male)], example
        return np.array([[0.02, 0.01], [0.05, 0.02], [0.07, 0.03], [0.12, 0.06]])
    return {}

def dummy_double_sigmoid_tanh(x, l1, l2, l3, x_12, x_23):
    """
    Placeholder for a continuous function smoothly interpolating across
    different CFU dose ranges. Typically a piecewise- or double-sigmoid
    function in the original Typhoid model.
    """
    # A trivial example: pick means based on thresholds
    out = np.ones_like(x) * l2
    out[x <= x_12] = l1
    out[x >= x_23] = l3
    return out

def digitize_ages(age, bin_edges):
    """
    Placeholder function that behaves like np.digitize(age, bin_edges) - 1
    but is specialized for ages. Example logic:
    """
    return np.searchsorted(bin_edges, age, side='right') - 1

def digitize_ages_1yr(age):
    """
    Placeholder for 1-year bins up to some maximum. 
    In practice, you can define the bin edges more completely.
    """
    return age.astype(int)

# We define some simple constants to replace references from "tyd"
days_per_week = DAYS_PER_WEEK
day2year      = DAY2YEAR

# ---------------------------------------------------------------------
# Typhoid model code
# ---------------------------------------------------------------------

__all__ = ["Typhoid"]
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]

class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent. Compatible with starsim.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        # Provide default parameters, replacing the references to external fields
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev = ss.bernoulli(0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed to susceptible
            p_unexp2sus_6m=ss.bernoulli(0.14),
            p_unexp2sus_3y=ss.bernoulli(0.29),
            p_unexp2sus_6y=ss.bernoulli(0.61),

            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0, 

            # Prepatent stage parameters
            prep_dur_dpars = dummy_load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun   = dummy_double_sigmoid_tanh,
            dur_prep_dist  = ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                           std=self.prepatent_std_dur_function),

            cfu_lo_me = 5_050_000.0,
            cfu_me_hi = 55_000_000.0,

            # Immunity age bins
            immunity_age_bins         = [0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur        = [940.4, 240.9, 0.0, 0.0],
            immunity_decay            = [505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response = [1.0, 1.0, 1.0, 1.0],

            p_acute = ss.bernoulli(0.16),

            # Duration for infection: age-threshold split
            inf_dur_th_age  = 30.0,
            inf_dur_mean_le = 1.172,
            inf_dur_std_le  = 0.483,
            inf_dur_mean_geq= 1.172,
            inf_dur_std_geq = 0.788,
            dur_inf_dist    = ss.lognorm_ex(mean=self.inf_dur_mean,
                                            std=self.inf_dur_std),
            dur_wait2treatment= ss.lognorm_ex(mean=2.33219066,
                                              std=0.5430),

            # Chronic
            p_cpg=0.15,
            d_chro=ss.bernoulli(self.chronic_gall_prob_function),
            p_gall=dummy_load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(0.0),
            dur_chro_dist=ss.constant(102.0),

            # Recovered
            dur_rec_dist=ss.constant(1.0),

            # Death
            p_death=ss.bernoulli(0.01),

            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment
            has_environment=None,

            # Transmission parameters
            transmission = ss.Pars(
                env2ppl_p_inf = ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),  # Not used by default
            ),

            # Beta: needed by starsim but set to None for Typhoid
            beta = None,
        )
        self.update_pars(pars, **kwargs)

        # Prepare partial functions for prepatent durations
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Age-based immunity placeholders
        self.pars.immunity_age_bins         = np.array(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur        = np.array(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay            = np.array(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = self.stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_fixed_dur / 365.0,  # Convert from days to ~years
        )
        self.imm_waning_time = self.stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_decay / 365.0,
        )
        self.imm_peak = self.stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_max_acq_response,
        )

        # Boolean states
        self.define_states(
            ss.BoolArr("susceptible", default=False),
            ss.BoolArr("infected", default=False),
            ss.BoolArr("unexposed", default=True),
            ss.BoolArr("prepatent", default=False),
            ss.BoolArr("acute", default=False),
            ss.BoolArr("subclinical", default=False),
            ss.BoolArr("chronic", default=False),
            ss.BoolArr("recovered", default=False),
            ss.BoolArr("infected_ever", default=False),

            # Additional states for exposures/immunity
            ss.FloatArr("n_exposures", default=0.0),
            ss.FloatArr("exposure_amount", default=0.0),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0),
            ss.FloatArr("cfu_dose", default=0.0),
            ss.FloatArr("infectiousness", default=0.0),
            ss.FloatArr("n_infections", default=0.0),
            ss.FloatArr("susceptibility", default=1.0),
            ss.FloatArr("immunity_acquired", default=0.0),

            ss.FloatArr("p_resp", default=0.0),
            ss.FloatArr("p_infc", default=0.0),
            ss.FloatArr("p_route", default=0.0),
            ss.FloatArr("infc_origin", default=0.0),

            ss.FloatArr("rel_sus", default=1.0),
            ss.FloatArr("rel_trans", default=1.0),

            # Times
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

        # RNGs
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def prepare_partial_prep_funs(self):
        """
        Create partial versions of the prepatent duration distribution
        (mean & std) to handle the CFU-based thresholds.
        """
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        def partial_mean(x):
            return self.pars.prep_dur_fun(
                x, 
                l1=pdpars["mean_dur"]["lo"],
                l2=pdpars["mean_dur"]["me"],
                l3=pdpars["mean_dur"]["hi"],
                x_12=th1,
                x_23=th2
            )
        def partial_std(x):
            return self.pars.prep_dur_fun(
                x,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1,
                x_23=th2
            )
        return partial_mean, partial_std

    @property
    def infectious(self):
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    def init_pre(self, sim):
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        If networks are present, ensure a 'beta' is defined in the parameters.
        For Typhoid we set a default so that beta_per_dt is effectively 1.0 if none is given.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if 'beta' not in self.pars:
                raise sc.KeyNotFoundError(f'Disease {self.name} is missing beta; available pars are {sc.strjoin(self.pars.keys())}')
            if self.pars.beta is None:
                # Make it so that net computations => beta=1 per dt
                self.pars.beta = 1.0/self.sim.dt
            if sc.isnumber(self.pars.beta):
                val = self.pars.beta
                self.pars.beta = {k: [val, val] for k in networks.keys()}
            elif isinstance(self.pars.beta, dict):
                for k,beta_val in self.pars.beta.items():
                    if sc.isnumber(beta_val):
                        self.pars.beta[k] = [beta_val, beta_val]
        return

    def validate_environment(self):
        """
        Check if there's a module named "environmentalpool".
        If not found, assume no environment is used.
        """
        if self.sim.demographics and 'environmentalpool' in self.sim.demographics:
            self.pars.has_environment = True
        else:
            self.pars.has_environment = False
        return

    def init_post(self):
        super().init_post()
        # Called after sim creation but prior to the first time step
        self.make_susceptible()
        if self.pars.init_prev is not None:
            # Infect a subset
            initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0
        return

    def make_susceptible(self):
        """
        Move never_exposed (unexposed) individuals to the susceptible class
        based on p_unexp2sus.
        """
        never_exposed = self.unexposed.uids
        moved = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[moved] = True
        self.unexposed[moved] = False
        self.ti_susceptible[moved] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Reset states for dead agents.
        """
        for state in ["susceptible","infected","prepatent","acute","subclinical","chronic","recovered"]:
            self[state][uids] = False
            self[f"ti_{state}"][uids] = np.nan
        self.unexposed[uids] = False
        return

    def step_state(self):
        """
        Called at start of the time step. Update disease states/progress.
        """
        self.progress_to_diseased(self.sim.ti)
        self.progress_to_chronic(self.sim.ti)
        self.progress_to_recovered(self.sim.ti)
        self.progress_to_susceptible(self.sim.ti)
        self.progress_to_dead(self.sim.ti)
        return

    def step_die(self, uids):
        """
        Reset states upon death for any relevant disease states.
        """
        self.update_death(uids)
        return

    def step(self):
        """
        After the states are updated, we proceed with new infections.
        """
        self.make_new_cases()
        return

    # --------------------------
    # State transitions
    # --------------------------

    def progress_to_prepatent(self, ti):
        """
        Mark newly infected people as moving from susceptible to prepatent.
        """
        prep_inds = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[prep_inds] = True
        self.susceptible[prep_inds] = False
        self.unexposed[prep_inds] = False
        self.infected[prep_inds] = True
        self.infected_ever[prep_inds] = True
        self.n_infections[prep_inds] += 1.0
        self.infectiousness[prep_inds] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        """
        Move from prepatent to acute or subclinical.
        """
        # Move from prepatent -> acute
        prep2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acu] = True
        self.prepatent[prep2acu] = False
        self.infectiousness[prep2acu] = self.pars.tai

        # Move from prepatent -> subclinical
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        """
        Move from acute/subclinical to chronic
        """
        # acute -> chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical -> chronic
        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_recovered(self, ti):
        """
        Move from acute/subclinical/chronic to recovered
        """
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec] = False
        self.infectiousness[sub2rec] = 0.0

    def progress_to_susceptible(self, ti):
        """
        Move from recovered back to susceptible if flagged
        """
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc]  = False
        self.update_immunity(rec2suc)

    def progress_to_dead(self, ti):
        """
        If scheduled for disease-related death, mark it here. Actual People death
        is requested from the sim object.
        """
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)

    # --------------------------
    # Duration logic
    # --------------------------

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns a mean prepatent duration parameter for each agent
        based on CFU dose. For a lognorm_ex distribution.
        """
        if uids is None:
            return np.array([])
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returns a std prepatent duration parameter for each agent
        based on CFU dose. For a lognorm_ex distribution.
        """
        if uids is None:
            return np.array([])
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_function_gauld2018(module, sim, uids):
        """
        Default function that transitions unexposed -> susceptible.
        By default, sets everything to 1.0
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Example age-dependent function from Gauld et al. 
        Introduces a smooth approach to moving from unexposed -> susceptible
        based on sim.people.age, the time step, etc.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        dt      = sim.dt
        # Simple "sigmoid" function
        def sigfun(x, x0, lam):
            return 1.0/(1.0 + np.exp(-lam*(x - x0)))

        if len(uids) == 0:
            return np.array([])

        p2 = sigfun(sim.people.age[uids], sat_age, slope)
        p1 = sigfun(sim.people.age[uids] - dt, sat_age, slope)
        if sim.ti == 0:
            # initial step
            p_sus = p2
        else:
            denom = (1.0 - p1)
            denom[denom == 0] = 1e-8
            p_sus = (p2 - p1)/denom
        return p_sus

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic carrier depends on gallstone
        probability by age & sex
        """
        p_cpg  = module.pars.p_cpg
        p_gall = module.pars.p_gall
        ages   = sim.people.age[uids]
        is_f   = sim.people.female[uids].astype(int)
        age_ints = digitize_ages_1yr(ages)
        age_ints[age_ints >= p_gall.shape[0]] = p_gall.shape[0]-1
        out = p_cpg * p_gall[ age_ints, is_f ]
        return out

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        If not using gallstones, a simpler approach that returns p_cpg
        """
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    def will_become_chronic_carrier(self, uids):
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Assign disease progression for newly-infected agents. 
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Mark them
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # Prepatent durations
        # For final transitions, we store the times below.
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Decide who becomes acute vs subclinical
        acu_list, subcl_list = p.p_acute.filter(uids, both=True)
        self.ti_acute[acu_list]       = ti + dur_pre[np.isin(uids, acu_list)]
        self.ti_subclinical[subcl_list] = ti + dur_pre[np.isin(uids, subcl_list)]

        # Wait to treatment for acute
        dur_wait = self.get_wait_duration(acu_list)
        self.ti_seek_trtmnt[acu_list] = self.ti_acute[acu_list] + dur_wait

        # Chronic
        acu2chro = self.will_become_chronic_carrier(acu_list)
        scl2chro = self.will_become_chronic_carrier(subcl_list)
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[acu2chro]  = self.ti_acute[acu2chro]       + dur_acu
        self.ti_chronic[scl2chro]  = self.ti_subclinical[scl2chro] + dur_scl

        # Recovery from chronic
        chro2rec = acu2chro[p.p_rec.rvs(acu2chro)].concat(scl2chro[p.p_rec.rvs(scl2chro)])
        dur_chro = self.get_chronic_duration(chro2rec)
        self.ti_recovered[chro2rec] = self.ti_chronic[chro2rec] + dur_chro

        # Death or Recovery among non-chronic
        can_die_uids = acu_list.remove(acu2chro)
        will_die     = p.p_death.filter(can_die_uids)
        dead_uids    = will_die
        acu2rec_uids = can_die_uids.remove(will_die)
        scl2rec_uids = subcl_list.remove(scl2chro)
        # For those who do not die or become chronic, they recover
        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        dur_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids]       + dur_acu
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl

        if len(dead_uids):
            dur_die = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_die

        # After recovered, eventually become susceptible again
        rec_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec)
        dur_rec  = self.get_recovered_duration(rec_uids)
        self.ti_susceptible[rec_uids] = self.ti_recovered[rec_uids] + dur_rec
        return

    def get_prepatent_duration_by_exposure(self, uids):
        dt  = self.sim.dt
        dur = self.pars.dur_prep_dist.rvs(uids)  # in days
        dur = dur*DAY2YEAR
        return sc.randround(dur/dt)

    def get_acute_duration_by_age(self, uids):
        dt  = self.sim.dt
        dur = self.pars.dur_inf_dist.rvs(uids)*DAYS_PER_WEEK  # days
        dur = dur*DAY2YEAR
        return sc.randround(dur/dt)

    def get_subclinical_duration_by_age(self, uids):
        dt  = self.sim.dt
        dur = self.pars.dur_inf_dist.rvs(uids)*DAYS_PER_WEEK
        dur = dur*DAY2YEAR
        return sc.randround(dur/dt)

    def get_wait_duration(self, uids):
        dt  = self.sim.dt
        dur = self.pars.dur_wait2treatment.rvs(uids)
        dur = dur*DAY2YEAR
        return sc.randround(dur/dt)

    def get_recovered_duration(self, uids):
        dt  = self.sim.dt
        dur = self.pars.dur_rec_dist.rvs(uids)
        dur = dur*DAY2YEAR
        return sc.randround(dur/dt)

    def get_chronic_duration(self, uids):
        dt  = self.sim.dt
        dur = self.pars.dur_chro_dist.rvs(uids)*DAYS_PER_WEEK
        dur = dur*DAY2YEAR
        return sc.randround(dur/dt)

    # ------------------------------------------------------------------
    # Transmission methods
    # ------------------------------------------------------------------

    def make_new_cases(self):
        """
        Combine environmental and contact transmissions.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Contact-based infection. This uses standard starsim logic with edges,
        but we do a custom probability function.
        """
        new_cases = []
        sources   = []
        networks  = []
        if not hasattr(self.pars, 'beta'):
            return

        netdic = self.sim.networks
        if not len(netdic):
            return

        dt = self.sim.dt
        # e.g. self.pars.beta is a dict
        betadict = self._check_betas()

        # Infect
        rel_trans_src = self.rel_trans.asnew(self.infectious * self.rel_trans)
        for i,(nk,net) in enumerate(netdic.items()):
            if not len(net):
                continue
            edges = net.edges
            bvals = betadict[nk]
            p1p2b0 = (edges.p1, edges.p2, bvals[0])
            # We only define one direction to reduce code
            src, trg, bval = p1p2b0
            if bval == 0:
                continue

            # Probability of exposure
            # "exposure2contact_rate" is in per day => multiply by dt
            # Infectiousness factor is determined by ratio to self.pars.tai
            self.p_resp[trg] = (self.infectiousness[src]/self.pars.tai)*rel_trans_src[src]*((self.pars.transmission.exposure2contact_rate*DAY2YEAR**(-1))*dt)

            # Probability of actual infection for each contact
            new_bool = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
            # We only keep those that pass the filter
            newly_infected = trg[new_bool]
            new_cases.append(newly_infected)
            sources.append(src[new_bool])
            networks.append(np.full(len(newly_infected), i, dtype=int))

        if len(new_cases):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            srcs = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            return

        if len(new_cases):
            # For contact route we treat all exposures as "high dose"
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi*1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.CONTACT
        return

    def make_new_cases_environmental(self):
        """
        Environmental route: environment -> people -> environment cycles
        """
        if not self.pars.has_environment:
            return

        ti = self.sim.ti
        dt = self.sim.dt
        alive_inds = self.sim.people.alive.uids
        n_agents   = len(alive_inds)
        if n_agents < 1:
            return

        environment = self.sim.demographics["environmentalpool"]
        trans_pars  = self.pars.transmission
        env_tp      = environment.pars.transmission

        # Receiving from environment
        susc_uids = self.susceptible.uids
        # The number of exposures is determined from environment
        # For simplicity, we do a very simple approach
        self.exposure_amount[susc_uids] = ((environment.pars.transmission.env2ppl_exposure_rate.rvs(len(susc_uids))/365.0)*dt)
        self.n_exposures[susc_uids]     = self.exposure_amount[susc_uids]/environment.pars.volume

        cfu_in_env = environment.sv.cfu_conc[ti - 1]
        cfu_volume = 1.0/float(n_agents) # or environment.pars.volume
        # We define cfu_dose_per_exposure for each susceptible person
        self.cfu_dose_per_exposure[susc_uids] = cfu_in_env*cfu_volume*env_tp.rel_trans
        # Then we pass through the infection probability function
        got_infected = trans_pars.env2ppl_p_inf.filter(susc_uids)
        new_infections = susc_uids[got_infected]
        if len(new_infections):
            self.cfu_dose[new_infections] = self.cfu_dose_per_exposure[new_infections]
            self.set_prognoses(new_infections)
            self.progress_to_prepatent(ti)
            self.infc_origin[new_infections] = TransmissionRoute.ENVIRONMENT

        # Shedding: Infectious individuals deposit CFUs back into environment
        shedders = self.infected.uids
        # Example of a single shedding term
        # environment.pars.transmission.shedding_rate is in #CFU/day => multiply by dt
        # we sum up all CFUs from all shedders
        total_cfu = (self.rel_trans[shedders]*self.infectiousness[shedders]).sum()
        eff_shedding = (environment.pars.transmission.shedding_rate * dt/365.0)
        new_level = environment.sv.cfu_conc[ti] * environment.pars.volume + total_cfu*eff_shedding
        environment.sv.cfu_conc[ti] = new_level / environment.pars.volume

        buffer_i = (ti+1) % environment.buffer_isteps
        environment.sv.cfu_conc_buffer[buffer_i] = environment.sv.cfu_conc[ti]
        return

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment route
        """
        if len(uids)==0:
            return np.array([])
        # p_resp is from the "dose-response curve," see module.drc()
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp)**module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact route
        """
        return module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]

    def drc(self, cfu_dose):
        """
        Dose-response curve, referencing alpha and n50.
        """
        top = ((2.0**(1.0/self.pars.drc_alpha)-1.0)/self.pars.drc_n50)
        out = 1.0 - (1.0 + cfu_dose*top)**(-self.pars.drc_alpha)
        return out

    def update_immunity(self, uids):
        """
        Simple version: each infection reduces future susceptibility by factor (1-tppi)^n_infections
        """
        self.susceptibility[uids] = (1.0-self.pars.tppi)**(self.n_infections[uids])
        return

    def _check_betas(self):
        """
        Convert self.pars.beta into a dictionary matching the sim's network keys.
        """
        if not isinstance(self.pars.beta, dict):
            # If it's not a dict, assume it's a scalar or something else
            # and we've already validated it
            return {}
        netkeys = list(self.sim.networks.keys())
        betamap = sc.objdict()
        for key,val in self.pars.beta.items():
            k_lower = key.lower()
            if k_lower not in netkeys:
                # If the suffix "net" is missing, try that
                if (k_lower+"net") in netkeys:
                    betamap[k_lower+"net"] = val
                else:
                    err = f"No network found matching {key}. Available are: {netkeys}"
                    raise ValueError(err)
            else:
                betamap[k_lower] = val
        return betamap

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def init_results(self):
        super().init_results()
        npts = self.sim.t.npts
        self.results += [
            ss.Result(self.name, "prevalence",    npts, dtype=float, scale=False),
            ss.Result(self.name, "new_infections",  npts, scale=True,  dtype=int),
            ss.Result(self.name, "cum_infections",  npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_susceptible", npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_prepatent",   npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_acute",       npts, scale=True,  dtype=int),
            ss.Result(self.name, "cum_acute",       npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_subclinical", npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_chronic",     npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_recovered",   npts, scale=True,  dtype=int),
            ss.Result(self.name, "new_deaths",      npts, scale=True,  dtype=int),
            ss.Result(self.name, "cum_deaths",      npts, scale=True,  dtype=int),
        ]
        return

    def update_results(self):
        """
        Fill results each timestep.
        """
        super().update_results()
        res = self.results
        ti  = self.sim.ti
        alive_count = np.count_nonzero(self.sim.people.alive)
        if alive_count>0:
            res.prevalence[ti]    = res.n_infected[ti]/float(alive_count)
        else:
            res.prevalence[ti]    = 0.0

        newly_infected_this_timestep = np.count_nonzero(self.ti_prepatent==ti)
        if ti==0 and self.n_initial_cases:
            newly_infected_this_timestep += self.n_initial_cases
        res.new_infections[ti]  = newly_infected_this_timestep
        res.cum_infections[ti]  = res.new_infections[:ti+1].sum()
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible==ti)
        res.new_prepatent[ti]   = np.count_nonzero(self.ti_prepatent==ti)
        res.new_acute[ti]       = np.count_nonzero(self.ti_acute==ti)
        res.cum_acute[ti]       = res.new_acute[:ti+1].sum()
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical==ti)
        res.new_chronic[ti]     = np.count_nonzero(self.ti_chronic==ti)
        res.new_recovered[ti]   = np.count_nonzero(self.ti_recovered==ti)
        res.new_deaths[ti]      = np.count_nonzero(self.ti_dead==ti)
        res.cum_deaths[ti]      = res.new_deaths[:ti+1].sum()
        return

    # ------------------------------------------------------------------
    # Additional local utility
    # ------------------------------------------------------------------

    @staticmethod
    def stratify_parameter_by_age(bin_edges, bin_values):
        """
        Returns a function that, given ages, returns the parameter value
        for the bin each age belongs to.
        """
        def age_stratified_parameter(age):
            idx = digitize_ages(age, bin_edges)
            idx = np.clip(idx, 0, len(bin_values)-1)
            return bin_values[idx]
        return age_stratified_parameter


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Another example function for age-based transitions from unexposed to
    susceptible. Uses ages 6m, 3y, 6y, etc. with user-specified probabilities.
    """
    p_sus = np.zeros(len(uids))

    # Hard-coded ages
    age_6m = 0.5
    age_3y = 3.0
    age_6y = 6.0

    # Identify who just crossed these thresholds
    # dt = sim.dt
    prev_age = sim.people.age[uids] - sim.dt
    curr_age = sim.people.age[uids]

    # Crossed 6 months
    crossed_6m = ((prev_age < age_6m) & (curr_age >= age_6m))
    # Crossed 3y
    crossed_3y = ((prev_age < age_3y) & (curr_age >= age_3y))
    # Crossed 6y
    crossed_6y = ((prev_age < age_6y) & (curr_age >= age_6y))

    p_sus[crossed_6m] = module.pars.p_unexp2sus_6m.filter(uids[crossed_6m])
    p_sus[crossed_3y] = module.pars.p_unexp2sus_3y.filter(uids[crossed_3y])
    p_sus[crossed_6y] = module.pars.p_unexp2sus_6y.filter(uids[crossed_6y])

    return p_sus
