# typhoid.py
"""
Typhoid model for Starsim.

This refactored code removes external references to "typhoidsim" and instead
uses local stub definitions for days_per_year, day2year, load_dataset, etc.
Please update these stubs as needed for your actual application.

Original structure and functionality have been maintained.
"""

import numpy as np
import sciris as sc
import starsim as ss

# -------------------------------------------------------------------
# STUBS FOR DATA/CONSTANTS/FUNCTIONS - REPLACE WITH YOUR ACTUAL LOGIC

days_per_week = 7.0
days_per_year = 365.0
day2year      = 1.0 / days_per_year

class TransmissionRoute:
    # Simple placeholder for the route types (CONTACT, ENVIRONMENT)
    CONTACT     = 0
    ENVIRONMENT = 1

def load_dataset(name):
    """
    Stub for loading external data. Replace with your real data loading logic.
    For demonstration, we return some plausible dictionary structures.
    """
    if name == "prepatent_dur_dist_pars":
        # Suppose these are parameters for the mean/std for low, medium, high doses
        return {
            "mean_dur": {"lo": 1.2, "me": 1.5, "hi": 1.9},
            "std_dur":  {"lo": 0.2, "me": 0.3, "hi": 0.5},
        }
    elif name == "gallstone_probs":
        # Probability of gallstones by age and sex, 1-year age bins
        # For simplicity, create a 100x2 array of random values
        # with shape [ages 0..99, male/female].
        probs = np.random.rand(100, 2) * 0.3
        return probs
    else:
        return {}

def double_sigmoid_tanh(x, l1, l2, l3, x_12, x_23):
    """
    Stub for a function representing a piecewise or multi-level function.
    Replace with your actual function used for dose-dependent durations.
    """
    # Example: we pick l1 if x <= x_12, l2 if x_12 < x < x_23, l3 if x >= x_23
    out = np.where(x <= x_12, l1, np.where(x >= x_23, l3, l2))
    return out

def sigmoid(x, xmid, slope=1.0):
    """
    Simple logistic-like function for demonstration. 
    Replace with your actual sigmoid as needed.
    """
    return 1.0 / (1.0 + np.exp(-slope*(x - xmid)))

def digitize_ages(ages, bin_edges):
    """
    Stub for binning ages against bin_edges, returning the bin index for each age.
    Similar to numpy.digitize(), but you can adjust if needed.
    """
    return np.searchsorted(bin_edges, ages, side='right') - 1

def digitize_ages_1yr(ages):
    """
    Convert float ages to integer “year” bins.
    Example: 3.2y → bin 3, 4.9y → bin 4, etc.
    """
    return np.minimum(np.floor(ages).astype(int), 99)  # up to 99 as an example

# -------------------------------------------------------------------
#  Typhoid disease model code

__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent, adapted for direct usage within starsim.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        self.define_pars(
            # Basic infection
            init_prev = ss.bernoulli(p=0.005),

            # Mechanism for switching from unexposed→susceptible
            p_unexp2sus_6m = ss.bernoulli(p=0.14),
            p_unexp2sus_3y = ss.bernoulli(p=0.29),
            p_unexp2sus_6y = ss.bernoulli(p=0.61),
            p_unexp2sus    = ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age = 20.0,
            unexp2sus_slope = 1.0,

            # Prepatent stage
            prep_dur_dpars = load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun   = double_sigmoid_tanh,
            dur_prep_dist  = ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                           std=self.prepatent_std_dur_function),
            cfu_lo_me = 5_050_000.0,
            cfu_me_hi = 55_000_000.0,

            # Immunity/waning stubs
            immunity_age_bins        = [0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur       = [940.4, 240.9, 0.0, 0.0],
            immunity_decay           = [505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response= [1.0, 1.0, 1.0, 1.0],

            # Infectiousness: transitions
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       std=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),
            # Chronic
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death from acute
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Transmission parameters
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),
            ),

            # This model sets “beta” to None, effectively ignoring standard
            # network-based “beta.” If a network is present, we forcibly override
            # it to 1/dt in init_pre() so that it’s neutral in effect.
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Partially evaluate prepatent distribution parameters
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Immunity age bins
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay     = np.array(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_fixed_dur / days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_decay / days_per_year
        )
        self.imm_peak        = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_max_acq_response
        )

        # Define boolean states and transitions
        self.define_states(
            ss.State("susceptible",    dtype=bool, default=False),
            ss.State("infected",       dtype=bool, default=False),
            ss.State("unexposed",      dtype=bool, default=True),
            ss.State("prepatent",      dtype=bool, default=False),
            ss.State("acute",          dtype=bool, default=False),
            ss.State("subclinical",    dtype=bool, default=False),
            ss.State("chronic",        dtype=bool, default=False),
            ss.State("recovered",      dtype=bool, default=False),
            ss.State("infected_ever",  dtype=bool, default=False),

            ss.FloatArr("n_exposures",     default=0.0),
            ss.FloatArr("exposure_amount", default=0.0),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0),
            ss.FloatArr("cfu_dose",        default=0.0),
            ss.FloatArr("infectiousness",  default=0.0),
            ss.FloatArr("n_infections",    default=0.0),
            ss.FloatArr("susceptibility",  default=1.0),
            ss.FloatArr("immunity_acquired", default=0.0),

            ss.FloatArr("p_resp", default=0.0),
            ss.FloatArr("p_infc", default=0.0),
            ss.FloatArr("p_route", default=0.0),
            ss.FloatArr("infc_origin", default=0.0),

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

        # RNG for handling pairwise transmission
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        If networks exist, override beta so that the net effect is neutral
        (i.e., result is effectively 1.0). If user supplies a numeric value,
        keep that, otherwise set to 1/(dt), ensuring beta_per_dt ~ 1.
        """
        nets = self.sim.networks
        if len(nets) == 0:
            return
        if "beta" not in self.pars:
            raise sc.KeyNotFoundError(f'Disease {self.name} requires "beta" for network usage.')
        if self.pars.beta is None:
            # Force no effect from standard network-based infection
            self.pars.beta = 1.0 / self.sim.dt
        # Convert to 2D if scalar
        if sc.isnumber(self.pars.beta):
            val = self.pars.beta
            self.pars.beta = {k: [val, val] for k in nets.keys()}
        return

    def init_post(self):
        super().init_post()
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return

        # If init_prev is given, set initial infected states
        initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
        self.set_prognoses(initial_cases)
        self.progress_to_prepatent(self.sim.ti)
        self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return mean, std for the prepatent
        durations. cfu_dose is used to pick whether low, medium, or high dose.
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        mean_fun = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["mean_dur"]["lo"],
            l2=pdpars["mean_dur"]["me"],
            l3=pdpars["mean_dur"]["hi"],
            x_12=th1,
            x_23=th2,
        )
        std_fun  = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["std_dur"]["lo"],
            l2=pdpars["std_dur"]["me"],
            l3=pdpars["std_dur"]["hi"],
            x_12=th1,
            x_23=th2,
        )
        return mean_fun, std_fun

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

    def validate_environment(self):
        """
        Check if an environmentalpool is present among demographics. If not present, 
        self.pars.has_environment remains False.
        """
        if "environmentalpool" in self.sim.demographics:
            self.pars.has_environment = True
        else:
            self.pars.has_environment = False
        return

    def make_susceptible(self):
        """
        Our model assumes all individuals are born unexposed and
        then transition to susceptible based on a probability function.
        """
        never_exposed = (self.unexposed).uids
        # p_unexp2sus is a Bernoulli distribution, possibly dependent on age
        sus_flags = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[never_exposed] = sus_flags
        self.unexposed[never_exposed]   = ~sus_flags
        self.ti_susceptible[never_exposed[sus_flags]] = self.sim.ti
        return

    def update_pre(self):
        """
        Update transitions for each part of the infection cycle, e.g. unexposed→susceptible,
        prepatent→acute/subclinical, etc., prior to new transmission events.
        """
        self.make_susceptible()
        self.progress_to_diseased(self.sim.ti)
        self.progress_to_chronic(self.sim.ti)
        self.progress_to_recovered(self.sim.ti)
        self.progress_to_susceptible(self.sim.ti)
        self.progress_to_dead(self.sim.ti)
        return

    def update_death(self, uids):
        """
        Clear all infection flags for agents who die.
        """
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
        self.unexposed[uids] = False
        return

    def progress_to_prepatent(self, ti):
        """
        When an agent first becomes infected, it transitions from susceptible
        to prepatent. This method is typically triggered by set_prognoses(),
        then ensures the agent’s infection flags and times are set properly.
        """
        new_prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[new_prep]     = True
        self.susceptible[new_prep]   = False
        self.unexposed[new_prep]     = False
        self.infected[new_prep]      = True
        self.infected_ever[new_prep] = True

        # Count how many times infected
        self.n_infections[new_prep] += 1.0
        self.infectiousness[new_prep] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        # Prepatent -> acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai  # Full “acute” infectiousness

        # Prepatent -> subclinical
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl]   = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        # acute -> chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro]   = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri
        # subclinical -> chronic
        scl2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[scl2chro] = True
        self.subclinical[scl2chro] = False
        self.infectiousness[scl2chro] = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self, ti):
        # Agents scheduled to die at time ti
        dead = (self.ti_dead <= ti).uids
        if len(dead):
            self.sim.people.request_death(dead)
        return

    def progress_to_recovered(self, ti):
        # acute -> recovered
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec]     = False
        self.infected[acu2rec]  = False
        self.infectiousness[acu2rec] = 0.0

        # subclinical -> recovered
        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec]     = False
        self.infectiousness[sub2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        # recovered -> susceptible (after a certain “cooldown” time)
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc]   = False
        self.update_immunity(rec2suc)
        return

    # ------------------------------------------------------------------
    #  Durations

    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        # lognorm_ex ~ distribution in days => convert to years => steps
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep * day2year  # in years
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_acu = self.pars.dur_inf_dist.rvs(uids) * days_per_week  # days
        dur_acu = dur_acu * day2year  # years
        return sc.randround(dur_acu / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_scl = self.pars.dur_inf_dist.rvs(uids) * days_per_week
        dur_scl = dur_scl * day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        dur_wait = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        dur_rec = self.pars.dur_rec_dist.rvs(uids)
        dur_rec = dur_rec * day2year
        return sc.randround(dur_rec / dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        dur_chro = self.pars.dur_chro_dist.rvs(uids) * days_per_week
        dur_chro = dur_chro * day2year
        return sc.randround(dur_chro / dt)

    # ------------------------------------------------------------------
    #  Probability-based transitions

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """
        Default simple version: 100% of unexposed become susceptible.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-dependent probability (simple logistic) of transitioning from
        unexposed to susceptible, from Gauld et al. 2018 (EMOD-based approach).
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        ages    = sim.people.age[uids]

        # Sigmoid difference
        p2 = sigmoid(ages, sat_age, slope)
        p1 = sigmoid(ages - sim.dt, sat_age, slope) if sim.ti > 0 else 0.0
        denom = 1.0 - p1
        # handle small denominators if needed
        safe_denom = np.maximum(denom, 1e-12)
        p_sus = (p2 - p1)/safe_denom
        return p_sus

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic depends on base p_cpg
        and the age/sex-based gallstone probability p_gall.
        """
        p_cpg = module.pars.p_cpg
        p_stones = module.pars.p_gall[digitize_ages_1yr(sim.people.age[uids]),
                                      sim.people.female[uids].astype(int)]
        return p_cpg * p_stones

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simplified version ignoring gallstones: all get p_cpg.
        """
        return np.full(len(uids), module.pars.p_cpg)

    # ------------------------------------------------------------------
    #  Infectiousness & new infection logic

    def update_immunity(self, uids):
        """
        Simple immunity: each infection lowers susceptibility by factor tppi.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-response curve for environmental exposures:
        1 - [1 + cfu_dose*(2^(1/α)-1)/N50]^(-α)
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        part  = (2.0**(1.0/alpha) - 1.0) / n50
        expo  = cfu_dose * part
        fac   = 1.0 + expo
        return 1.0 - fac**(-alpha)

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment:
           p_resp = module.drc(cfu_dose_per_exposure[uids])
           p_infc = 1 - (1 - (rel_sus[u]*susceptibility[u]*p_resp))^n_exposures[u]
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp)**module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact:
           p_infc = rel_sus[u]*susceptibility[u]*p_resp[u]
        """
        return module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]

    def make_new_cases(self):
        """
        Called each time step to handle transmissions from all routes.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Contact-based infection. 
        We do not multiply by a typical “beta”; we store a user-supplied
        contact “exposure2contact_rate” to mimic the original logic.
        """
        new_cases = []
        sources   = []
        networks  = []
        netmap    = self.pars.beta
        dt        = self.sim.dt

        # For each network, loop over edges
        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            edges = net.edges
            bvals = netmap[nkey] if nkey in netmap else [1.0, 1.0]  # default
            rel_trans_source = self.rel_trans.asnew(self.infectious * self.rel_trans)
            # Unpack net's edge arrays
            p1, p2, b0 = edges.p1, edges.p2, bvals[0]

            if b0 == 0:  # skip
                continue

            # For each pair, we define p_resp for the susceptible target
            # For the Typhoid model, we interpret p_resp as:
            #   p_resp ~ ( Infectiousness / tai) * rel_trans_source * (exposure2contact_rate * dt)
            self.p_resp[p2] = (self.infectiousness[p1]/self.pars.tai)*rel_trans_source[p1]*(self.pars.transmission.exposure2contact_rate/day2year)*dt

            # Probability of infection
            new_bools = self.pars.transmission.ppl2ppl_p_inf.filter(p2)
            new_cases.append(p2[new_bools])
            sources.append(p1[new_bools])
            networks.append(np.full(len(new_bools), i))

        if len(new_cases):
            new_cases_cat = ss.uids.cat(new_cases)
            new_cases_unique, inds = new_cases_cat.unique(return_index=True)
            src_all = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases_unique = np.array([], dtype=int)
            src_all          = np.array([], dtype=int)
            networks         = np.array([], dtype=int)

        # Actually set them up to be infected, with high-dose cfu
        if len(new_cases_unique):
            # Set high exposure dose for contact route
            self.cfu_dose[new_cases_unique] = self.pars.cfu_me_hi*1.1
            self.set_prognoses(new_cases_unique)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases_unique] = TransmissionRoute.CONTACT

        return new_cases_unique, src_all, networks

    def make_new_cases_environmental(self):
        """
        Environmental route transmissions. 
        Agents receive cfu_dose_per_exposure based on environment's cfu_conc 
        plus exposure logic.
        """
        if not self.pars.has_environment:
            return []
        n_agents = np.count_nonzero(self.sim.people.alive)
        if n_agents == 0:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        environment = self.sim.demographics['environmentalpool']
        envpars     = environment.pars.transmission
        transpars   = self.pars.transmission

        # 1) Exposure for susceptible
        suids = self.susceptible.uids
        # Suppose each agent gets an exposure_amount based on env2ppl_exposure_rate
        self.exposure_amount[suids] = (envpars.env2ppl_exposure_rate.rvs(len(suids))/day2year)*dt
        self.n_exposures[suids] = self.exposure_amount[suids]/environment.pars.volume

        # cfu_dose_per_exposure
        cfu_conc = environment.sv.cfu_conc[ti - 1] if (ti > 0) else environment.sv.cfu_conc[ti]
        cfu_dose_each = cfu_conc*(1.0/n_agents)*envpars.rel_trans
        self.cfu_dose_per_exposure[suids] = cfu_dose_each

        # Probability of infection for environment
        # store it so that p_infc can be used in other debugging
        new_bools = transpars.env2ppl_p_inf.filter(suids)
        new_env_cases = suids[new_bools]
        if len(new_env_cases):
            self.cfu_dose[new_env_cases] = self.cfu_dose_per_exposure[new_env_cases]
            self.set_prognoses(new_env_cases)
            self.progress_to_prepatent(ti)
            self.infc_origin[new_env_cases] = TransmissionRoute.ENVIRONMENT

        # 2) Shedding: sum from all infected to environment
        # environment's cfu_conc[t] is updated accordingly
        shedding_val = (environment.pars.transmission.shedding_rate/day2year)*dt
        # total CFU from infected
        total_cfu = (self.rel_trans[self.infected]*self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti]*environment.pars.volume + total_cfu*shedding_val
        environment.sv.cfu_conc[ti] = current_level/environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_env_cases

    def set_prognoses(self, uids, source_uids=None):
        """
        Called after an agent is determined to be newly infected. 
        We define how that infection will progress.
        """
        p = self.pars
        ti = self.sim.ti

        # immediate flags
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # who becomes acute vs subclinical?
        acu_u, scl_u = p.p_acute.filter(uids, both=True)
        # times for them to become acute vs subclinical
        self.ti_acute[acu_u]       = ti + dur_pre[np.isin(uids, acu_u)]
        self.ti_subclinical[scl_u] = ti + dur_pre[np.isin(uids, scl_u)]
        # time for acute to seek treatment
        w_acute = self.get_wait_duration(acu_u)
        self.ti_seek_trtmnt[acu_u] = self.ti_acute[acu_u] + w_acute

        # who will become chronic from acute vs subclinical
        acu2chro = self.will_become_chronic_carrier(acu_u)
        scl2chro = self.will_become_chronic_carrier(scl_u)
        # set times for them to become chronic
        acu_dur  = self.get_acute_duration_by_age(acu2chro)
        scl_dur  = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro]       + acu_dur
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + scl_dur

        # define partial sets: some will not become chronic so they must either recover or die
        # (1) from acute group
        can_die_uids = np.setdiff1d(acu_u, acu2chro)
        will_die = p.p_death.filter(can_die_uids)
        dead_uids = can_die_uids[will_die]
        survive_uids = can_die_uids[~will_die]
        # (2) from subclinical group
        scl_survive = np.setdiff1d(scl_u, scl2chro)
        # (3) from carriers: might or might not eventually recover
        # merges acute->chronic + subclinical->chronic
        chro_recover = acu2chro[p.p_rec.filter(acu2chro)].concat(
                       scl2chro[p.p_rec.filter(scl2chro)]
        )

        # final times for them to get out of these states
        # * for those who die
        if len(dead_uids):
            acu_dur_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + acu_dur_dead

        # * for survivors
        #   acute survivors
        ds_acute = self.get_acute_duration_by_age(survive_uids)
        self.ti_recovered[survive_uids] = self.ti_acute[survive_uids] + ds_acute
        #   subclinical survivors
        ds_subcl = self.get_subclinical_duration_by_age(scl_survive)
        self.ti_recovered[scl_survive] = self.ti_subclinical[scl_survive] + ds_subcl
        #   carriers who eventually recover
        ds_chro = self.get_chronic_duration(chro_recover)
        self.ti_recovered[chro_recover] = self.ti_chronic[chro_recover] + ds_chro

        # after they recover, they remain in "Recovered" for dur_rec_dist, then become susceptible
        big_survivors = survive_uids.concat(scl_survive).concat(chro_recover)
        rec_dur = self.get_recovered_duration(big_survivors)
        self.ti_susceptible[big_survivors] = self.ti_recovered[big_survivors] + rec_dur
        return

    def will_become_chronic_carrier(self, uids):
        """
        Subset of acute or subclinical who will become carriers
        """
        return self.pars.d_chro.filter(uids)

    def update_results(self):
        super().update_results()
        res  = self.results
        ti   = self.sim.ti
        n    = np.count_nonzero(self.sim.people.alive)

        # Prevalence
        res.prevalence[ti] = res.n_infected[ti] / n if n else 0
        # New infections and cumulative
        base_new = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            base_new += self.n_initial_cases
        res.new_infections[ti] = base_new
        res.cum_infections[ti] = res.new_infections[:ti+1].sum()
        # Other
        res.new_susceptible[ti]  = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]    = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti]        = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti]        = res.new_acute[:ti+1].sum()
        res.new_subclinical[ti]  = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]      = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti]    = np.count_nonzero(self.ti_recovered == ti)
        new_dead = np.count_nonzero(self.ti_dead == ti)
        res.new_deaths[ti]       = new_dead
        res.cum_deaths[ti]       = res.new_deaths[:ti+1].sum()
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Example alternative function for age-based transitions from unexposed→susceptible.

    Moves children at ages 6m, 3y, 6y to susceptible, with approximate 
    probabilities p_unexp2sus_6m, p_unexp2sus_3y, p_unexp2sus_6y.
    """
    p_sus = np.zeros(len(uids))

    # Simple “anniversary” detection
    ages = sim.people.age[uids]
    dt   = sim.dt
    ti   = sim.ti

    # 6 months = 0.5 years
    # 3 years, 6 years
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # Each time step, an agent crosses an “anniversary” if:
    #   (age - dt) < threshold <= age
    # (similar to having a “first birthday” detection)
    old_age = ages - dt
    # which ones crossed 6m?
    cross_6m = (old_age < _6m) & (ages >= _6m)
    cross_3y = (old_age < _3y) & (ages >= _3y)
    cross_6y = (old_age < _6y) & (ages >= _6y)

    # For each agent that crossed, pick from a Bernoulli distribution
    #  p_unexp2sus_6m, etc.
    x_6m = uids[cross_6m]
    x_3y = uids[cross_3y]
    x_6y = uids[cross_6y]

    if len(x_6m):
        p_sus[cross_6m] = module.pars.p_unexp2sus_6m.filter(x_6m)
    if len(x_3y):
        p_sus[cross_3y] = module.pars.p_unexp2sus_3y.filter(x_3y)
    if len(x_6y):
        p_sus[cross_6y] = module.pars.p_unexp2sus_6y.filter(x_6y)

    return p_sus


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Given a list of parameter values for each bin, returns a function that 
    returns par_bin_values[bin_index] for each agent’s age. Bins must be sorted. 
    """
    def age_stratified_parameter(age):
        idx = digitize_ages(age, age_bin_edges)
        # handle out-of-range gracefully
        idx_clamped = np.clip(idx, 0, len(par_bin_values)-1)
        return par_bin_values[idx_clamped]

    return age_stratified_parameter