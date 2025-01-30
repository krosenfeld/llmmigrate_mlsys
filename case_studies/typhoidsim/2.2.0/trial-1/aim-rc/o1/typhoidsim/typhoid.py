"""
Example Typhoid model refactored for the starsim library.
Retains the same functionality, style, and structure as the original code,
but removes external typhoidsim package references. Placeholders for domain-specific
utilities (tyu, tyd, tyum) are provided here for convenience.
"""

import numpy as np
import sciris as sc
import starsim as ss


###############################################################################
# Begin placeholder definitions for domain-specific utilities
#
# In an actual deployment, these should be replaced by real logic or data.
###############################################################################
class TransmissionRoute:
    CONTACT = 1
    ENVIRONMENT = 2


class _Tyd:
    """
    Placeholder for what used to be "typhoidsim.defaults" or similar.
    """
    day2year = 1.0 / 365.0
    days_per_week = 7.0
    days_per_year = 365.0

    # Stub for referencing route
    class TransmissionRoute:
        CONTACT = 1
        ENVIRONMENT = 2


tyd = _Tyd()


def load_dataset(name):
    """
    Placeholder for what used to be typhoidsim.utils.load_dataset().
    Returns a dummy dictionary or array of values.
    """
    # Return some dummy datasets unless name is recognized
    if name == "prepatent_dur_dist_pars":
        return {
            "mean_dur": {"lo": 0.5, "me": 1.0, "hi": 1.5},
            "std_dur":  {"lo": 0.2, "me": 0.4, "hi": 0.6},
        }
    elif name == "gallstone_probs":
        # Return a dummy Nx2 array for age x [male,female] usage
        # just for demonstration
        arr = np.zeros((150, 2)) + 0.01
        return arr
    # else, return a small default
    return {}


def digitize_ages(age_vals, bin_edges):
    """
    Placeholder function for age bin categorization.
    Returns array of bin indices for each age in age_vals.
    """
    return np.searchsorted(bin_edges, age_vals, side='right') - 1


def digitize_ages_1yr(age_vals):
    """
    Splits ages into integer-year bin indices.
    """
    return np.array(age_vals, dtype=int)


def double_sigmoid_tanh(x, l1, l2, l3, x_12, x_23):
    """
    Placeholder for a piecewise or continuous function used to return
    a level of something (e.g. durations) for 'low'/'medium'/'high' x values.
    This simple placeholder merges the 3 levels linearly for demonstration.
    """
    # If x < x_12, return l1
    # If x_12 <= x < x_23, blend l2
    # If x >= x_23, return l3
    out = np.zeros_like(x, dtype=float)
    out[x < x_12] = l1
    mid_mask       = (x >= x_12) & (x < x_23)
    out[mid_mask]  = l2
    out[x >= x_23] = l3
    return out


def sigmoid(x, sat_pt, slope):
    """
    Placeholder for an S-shaped function, used to approximate
    an age-based saturating effect. For instance:
    y = 1/(1 + exp(-(x-sat_pt)*slope))
    """
    return 1.0 / (1.0 + np.exp(-(x - sat_pt) * slope))


###############################################################################
# End placeholder definitions for domain-specific utilities
###############################################################################


__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age (scalar or array), returns
    the piecewise-constant parameter value from par_bin_values
    corresponding to the bin that age falls into.

    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        f = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        out = f(25)  # should return 0.0
    """
    def age_stratified_parameter(age):
        # Convert age to an array to handle both scalar and array
        age_arr = np.atleast_1d(age)
        bin_index = digitize_ages(age_arr, age_bin_edges)
        # Safety check
        bin_index = np.clip(bin_index, 0, len(par_bin_values)-1)
        return par_bin_values[bin_index]
    return age_stratified_parameter


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible, focusing on 3 age landmarks:
     - 6 months
     - 3 years
     - 6 years

    The user must supply, in the Typhoid module, parameters:
        p_unexp2sus_6m
        p_unexp2sus_3y
        p_unexp2sus_6y

    And this function will check which individuals have just crossed
    these ages, applying the corresponding probabilities.
    """

    p_sus = np.zeros(len(uids))

    # Landmarks (in years)
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # Who just passed each threshold?
    became_6m = ((sim.people.age - sim.dt) < _6m) & (sim.people.age >= _6m)
    became_3y = ((sim.people.age - sim.dt) < _3y) & (sim.people.age >= _3y)
    became_6y = ((sim.people.age - sim.dt) < _6y) & (sim.people.age >= _6y)

    # Filter those who are in the "uids" set
    became_6m = became_6m & np.isin(np.arange(len(sim.people.age)), uids)
    became_3y = became_3y & np.isin(np.arange(len(sim.people.age)), uids)
    became_6y = became_6y & np.isin(np.arange(len(sim.people.age)), uids)

    # Actually apply the probabilities
    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(np.count_nonzero(became_6m))
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(np.count_nonzero(became_3y))
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(np.count_nonzero(became_6y))

    return p_sus


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history (multi-stage infection):
      unexposed -> susceptible -> prepatent -> acute/subclinical -> chronic -> recovered
    plus the possibility of death.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        # Define default parameters
        self.define_pars(
            init_prev = ss.bernoulli(p=0.005),  # seeded prevalence

            # NATURAL HISTORY -- transitions
            # Probability from unexposed -> susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Mechanism that moves from unexposed->susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage durations
            prep_dur_dpars=load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        std=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Subpop immunities
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infectious stage, including transitions to subclinical vs acute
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
            dur_chro_dist=ss.constant(v=102.0),  # weeks
            dur_rec_dist=ss.constant(v=1.0),     # days

            # Death
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness within host
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,  # immunity exponents
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environmental parameters
            has_environment=None,  # toggled if an environment is found
            transmission=ss.Pars(
                env2ppl_p_inf = ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,  # effectively always 1 in original model
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform()  # not used, placeholder
            ),

            # Beta must exist for starism networks
            beta = None
        )
        # Overwrite with user-supplied parameters
        self.update_pars(pars, **kwargs)

        # Precompute partial functions for prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Age-based immunity placeholders
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins, dtype=float)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur, dtype=float)
        self.pars.immunity_decay = np.array(self.pars.immunity_decay, dtype=float)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response, dtype=float)

        self.imm_fixed_dur   = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_fixed_dur / tyd.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_decay / tyd.days_per_year)
        self.imm_peak        = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_max_acq_response)

        # Add states
        self.define_states(
            ss.State('susceptible',   label='Susceptible'),
            ss.State('infected',      label='Infected'),
            ss.State('unexposed',     label='Unexposed', default=True),
            ss.State('prepatent',     label='Prepatent'),
            ss.State('acute',         label='Acute'),
            ss.State('subclinical',   label='Subclinical'),
            ss.State('chronic',       label='Chronic'),
            ss.State('recovered',     label='Recovered'),
            ss.State('infected_ever', label='Ever Infected'),

            ss.FloatArr('n_exposures'),
            ss.FloatArr('exposure_amount'),
            ss.FloatArr('cfu_dose_per_exposure'),
            ss.FloatArr('cfu_dose'),
            ss.FloatArr('infectiousness'),
            ss.FloatArr('n_infections'),
            ss.FloatArr('susceptibility', default=1.0),
            ss.FloatArr('immunity_acquired'),
            ss.FloatArr('p_resp'),
            ss.FloatArr('p_infc'),
            ss.FloatArr('p_route'),
            ss.FloatArr('infc_origin'),
            ss.FloatArr('rel_sus', default=1.0),
            ss.FloatArr('rel_trans', default=1.0),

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

        # For contact transmissions
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    @property
    def infectious(self):
        """Return array of booleans for who is infectious"""
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    def init_pre(self, sim):
        """
        Initialize with the sim object before it runs
        """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        If the user is using network-based contact, ensure self.pars.beta is set
        and fill any missing needed keys. Typhoid sets beta=1/dt to effectively
        remove repeated multiplication for the contact route.
        """
        networks = self.sim.networks
        if not networks:
            return

        if 'beta' not in self.pars:
            errormsg = f"Disease {self.name} is missing 'beta' param. Available: {sc.strjoin(self.pars.keys())}"
            raise sc.KeyNotFoundError(errormsg)

        if self.pars.beta is None:
            # Force an effectively 1.0 per-step contact probability
            # => no repeated multiplication by dt
            self.pars.beta = 1.0 / self.sim.dt

        if sc.isnumber(self.pars.beta):
            # Make it match each network
            val = self.pars.beta
            self.pars.beta = {k: [val, val] for k in networks.keys()}

        elif isinstance(self.pars.beta, dict):
            for k, v in self.pars.beta.items():
                if sc.isnumber(v):
                    self.pars.beta[k] = [v, v]
        return

    def validate_environment(self):
        """
        If an 'environmentalpool' module is found among sim.demographics,
        set has_environment=True
        """
        self.pars.has_environment = False
        if self.sim.demographics is not None:
            if 'environmentalpool' in self.sim.demographics.keys():
                self.pars.has_environment = True
        return

    def init_post(self):
        """Initialize states for each agent and seed new cases if init_prev is set"""
        super().init_post()
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return
        # Otherwise, filter a subset to be infected
        if self.pars.init_prev is not None:
            susceptible_uids = self.susceptible.uids
            init_cases = self.pars.init_prev.filter(susceptible_uids)
            self.set_prognoses(init_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(init_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Generate partial functions for the prepatent mean and std
        as a function of cfu dose.
        """
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars
        # For merging "lo","me","hi" with a double_sigmoid or piecewise function
        return (
            sc.partial(self.pars.prep_dur_fun,
                       l1=pdpars["mean_dur"]["lo"],
                       l2=pdpars["mean_dur"]["me"],
                       l3=pdpars["mean_dur"]["hi"],
                       x_12=th1, x_23=th2),
            sc.partial(self.pars.prep_dur_fun,
                       l1=pdpars["std_dur"]["lo"],
                       l2=pdpars["std_dur"]["me"],
                       l3=pdpars["std_dur"]["hi"],
                       x_12=th1, x_23=th2),
        )

    def make_susceptible(self):
        """
        By default, all agents are born into an 'unexposed' state.
        We move them to 'susceptible' with probability p_unexp2sus.
        """
        never_exposed = self.unexposed.uids
        # Decide who transitions unexposed->susceptible
        is_sus = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = is_sus
        self.unexposed[never_exposed] = ~is_sus
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Clear all states upon death.
        Called by step_die() in People.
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
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Update disease progression before transmission is computed
        on each integration step. Include transitions to next disease stage, etc.
        """
        ti = self.sim.ti
        # unexposed->susceptible
        self.make_susceptible()
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def progress_to_prepatent(self, ti):
        # Prepatent
        new_prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[new_prep] = True
        self.susceptible[new_prep] = False
        self.unexposed[new_prep] = False
        self.infected[new_prep] = True
        self.infected_ever[new_prep] = True
        self.n_infections[new_prep] += 1.0
        self.infectiousness[new_prep] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        # prepatent->acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai

        # prepatent->subclinical
        prep2scl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2scl] = True
        self.prepatent[prep2scl] = False
        self.infectiousness[prep2scl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        # acute->chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical->chronic
        scl2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[scl2chro] = True
        self.subclinical[scl2chro] = False
        self.infectiousness[scl2chro] = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self, ti):
        # Anyone scheduled to die now dies
        to_die = (self.ti_dead <= ti).uids
        if len(to_die):
            self.sim.people.request_death(to_die)
        return

    def progress_to_recovered(self, ti):
        # acute->recovered
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        # subclinical->recovered
        scl2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[scl2rec] = True
        self.subclinical[scl2rec] = False
        self.infected[scl2rec] = False
        self.infectiousness[scl2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        # recovered->susceptible
        rec2susc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2susc] = True
        self.recovered[rec2susc] = False
        self.update_immunity(rec2susc)
        return

    def set_prognoses(self, uids, source_uids=None):
        """
        Assign durations and outcomes for new infections.
        Used in self.make_new_cases().
        """
        p = self.pars
        ti = self.sim.ti

        # Mark them as infected
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True
        self.infected[uids] = True
        self.infected_ever[uids] = True
        self.n_infections[uids] += 1.0
        self.infectiousness[uids] = p.tai * p.tpri

        # Prepatent durations
        dur_prep = self.get_prepatent_duration_by_exposure(uids)

        # Decide who is acute vs subclinical
        acu_uids, scl_uids = p.p_acute.filter(uids, both=True)
        self.ti_acute[acu_uids]       = ti + dur_prep[np.isin(uids, acu_uids)]
        self.ti_subclinical[scl_uids] = ti + dur_prep[np.isin(uids, scl_uids)]

        # For acute, define wait to treatment
        dur_wait = self.get_wait_duration(acu_uids)
        self.ti_seek_trtmnt[acu_uids] = self.ti_acute[acu_uids] + dur_wait

        # Among acute, who become chronic?
        acu2chro = self.will_become_chronic_carrier(acu_uids)
        # Among subclinical, who become chronic?
        scl2chro = self.will_become_chronic_carrier(scl_uids)

        # Next states
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + dur_scl

        # Among new chronic carriers, who eventually recovers
        rec_chro = acu2chro[p.p_rec.filter(acu2chro)]
        rec_chro2 = scl2chro[p.p_rec.filter(scl2chro)]
        all_rec_chro = rec_chro.concat(rec_chro2)
        dur_chro = self.get_chronic_duration(all_rec_chro)
        self.ti_recovered[all_rec_chro] = self.ti_chronic[all_rec_chro] + dur_chro

        # Among acute who do not become chronic, who recovers vs dies
        can_die_acute = np.setdiff1d(acu_uids, acu2chro)
        will_die = p.p_death.filter(can_die_acute)
        acu2rec = np.setdiff1d(can_die_acute, will_die)
        dur_acu_rec = self.get_acute_duration_by_age(acu2rec)
        self.ti_recovered[acu2rec] = self.ti_acute[acu2rec] + dur_acu_rec
        # Those who do die
        dur_acu_dead = self.get_acute_duration_by_age(will_die)
        self.ti_dead[will_die] = self.ti_acute[will_die] + dur_acu_dead

        # Among subclinical who do not become chronic, they recover
        not_chronic_scl = np.setdiff1d(scl_uids, scl2chro)
        dur_scl_rec = self.get_subclinical_duration_by_age(not_chronic_scl)
        self.ti_recovered[not_chronic_scl] = self.ti_subclinical[not_chronic_scl] + dur_scl_rec

        # Then from recovered->susceptible
        all_recover = acu2rec.concat(not_chronic_scl).concat(all_rec_chro)
        dur_rec = self.get_recovered_duration(all_recover)
        self.ti_susceptible[all_recover] = self.ti_recovered[all_recover] + dur_rec
        return

    def make_new_cases(self):
        """Compute new transmissions, if any, for both contact and environment"""
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        For each network, contact-based transmissions. By default, Typhoid sets
        beta=1/dt so that the net effect is a 1.0 probability multiplier,
        ignoring repeated transmissions.
        """
        # Check betas
        dt = self.sim.dt
        networks = self.sim.networks
        if not networks:
            return [], [], []

        # For each network, figure out who gets infected
        new_cases = []
        sources = []
        netidx = []
        for i, (nkey, net) in enumerate(networks.items()):
            if not len(net):
                continue
            # "Rel trans" for the source
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            edges = net.edges
            betalist = self.pars.beta.get(nkey.lower(), [0, 0])  # Typically [1/dt, 1/dt]
            # We'll consider p1->p2 only for simplicity
            src, trg, netbeta = edges.p1, edges.p2, betalist[0]
            if netbeta == 0:
                continue

            # Probability of responding
            self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * \
                               ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

            # Probability of infection
            new_bool = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
            new_uids = trg[new_bool]
            new_cases.append(new_uids)
            sources.append(src[new_bool])
            netidx.append(np.full(len(new_uids), i, dtype=int))

        if len(new_cases) == 0:
            return [], [], []

        # Flatten them
        new_cases = ss.uids.cat(new_cases)
        sources = ss.uids.cat(sources)
        netidx = np.concatenate(netidx)

        new_cases, inds = new_cases.unique(return_index=True)
        sources = sources[inds]
        netidx = netidx[inds]

        # Infect them
        # For contact route, we treat it as "high dose"
        self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
        self.set_prognoses(new_cases)
        self.progress_to_prepatent(self.sim.ti)
        self.infc_origin[new_cases] = TransmissionRoute.CONTACT
        return new_cases, sources, netidx

    def make_new_cases_environmental(self):
        """
        Agents can pick up S. Typhi from an environment if the
        'environmentalpool' module is found in sim.demographics.
        """
        if not self.pars.has_environment:
            return []

        environment = self.sim.demographics['environmentalpool']
        dt = self.sim.dt
        n_alive = self.sim.people.alive.count()
        if n_alive == 0:
            return []

        # The environment is well-mixed: CFUs are in environment with volume=1
        # We'll interpret exposure in a simple manner
        susc_uids = self.susceptible.uids

        # Each susceptible agent is exposed to environment
        # cfu dose = environment's cfu_conc * volume * ???. For simplicity, store in cfu_dose_per_exposure
        # Then the p_infc is from infection_prob_function_env
        self.exposure_amount[susc_uids] = (environment.pars.transmission.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year) * dt
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # We'll define "cfu_dose_per_exposure" as environment.sv.cfu_conc[ti] * a small factor
        ti = self.sim.ti
        env_conc = environment.sv.cfu_conc[ti-1] if ti > 0 else environment.sv.cfu_conc[0]
        # Suppose the total CFUs are equally allocated across the population
        # for demonstration
        cfu_dose_per_exposure_val = env_conc * (1.0 / n_alive) * environment.pars.transmission.rel_trans
        self.cfu_dose_per_exposure[susc_uids] = cfu_dose_per_exposure_val
        got_infected = self.pars.transmission.env2ppl_p_inf.filter(susc_uids)
        new_cases = susc_uids[got_infected]

        if len(new_cases):
            # For environment route, cfu_dose is cfu_dose_per_exposure times the number of exposures
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases] * self.n_exposures[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(ti)
            self.infc_origin[new_cases] = TransmissionRoute.ENVIRONMENT

        # Shedding from infected->environment
        effective_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected.uids] * self.infectiousness[self.infected.uids]).sum()
        new_cfu = env_conc * environment.pars.volume + (shedded_cfu * effective_shedding)
        environment.sv.cfu_conc[ti] = new_cfu / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    def get_prepatent_duration_by_exposure(self, uids):
        """
        Return prepatent durations in integer timesteps for each agent in uids.
        """
        dt = self.sim.dt
        # Dist is in days
        dur_days = self.pars.dur_prep_dist.rvs(uids).astype(float)
        dur_years = dur_days * tyd.day2year
        return sc.randround(dur_years / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        wks = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        yrs = wks * tyd.day2year
        return sc.randround(yrs / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        wks = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        yrs = wks * tyd.day2year
        return sc.randround(yrs / dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        out_days = self.pars.dur_wait2treatment.rvs(uids)
        out_yrs = out_days * tyd.day2year
        return sc.randround(out_yrs / dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        wks = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        yrs = wks * tyd.day2year
        return sc.randround(yrs / dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        daysv = self.pars.dur_rec_dist.rvs(uids).astype(float)
        yrs = daysv * tyd.day2year
        return sc.randround(yrs / dt)

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """
        Default unexposed->susceptible probability: always 1.0
        """
        return np.ones(len(uids), dtype=float)

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Basic age-based function using a simple logistic approach.
        If the user wants more detail (childhood stepping) can call
        unexp2sus_childhood_prob_function_gauld2018.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        dt = sim.dt
        # We use a difference of a sigmoid to get the incremental probability
        # that an agent crosses the threshold in this step.
        p2 = sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = sigmoid(sim.people.age[uids] - dt, sat_age, slope)
        if sim.ti == 0:
            out = p2
        else:
            eps = 1.0 - p1
            diff = p2 - p1
            with np.errstate(divide='ignore', invalid='ignore'):
                out = np.where(eps == 0, 0.0, diff / eps)
        return out

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Return mean durations for the lognorm_ex distribution
        controlling acute/subclinical transitions. Age-based.
        """
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        out = np.ones(len(uids), dtype=float)
        younger = sim.people.age[uids] < th
        out[younger] = module.pars.inf_dur_mean_le
        out[~younger] = module.pars.inf_dur_mean_geq
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        out = np.zeros(len(uids), dtype=float)
        younger = sim.people.age[uids] < th
        out[younger] = module.pars.inf_dur_std_le
        out[~younger] = module.pars.inf_dur_std_geq
        return out

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns lognorm_ex parameter "mean" for the prepatent duration
        based on cfu_dose (lo/me/hi).
        """
        if (uids is None) or (len(uids) == 0):
            return np.array([])
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returns lognorm_ex parameter "std" for the prepatent duration
        based on cfu_dose (lo/me/hi).
        """
        if (uids is None) or (len(uids) == 0):
            return np.array([])
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of going chronic depends on gallstone prevalence by
        age and sex, plus the base p_cpg parameter.
        """
        p_cpg = module.pars.p_cpg
        # Age indexes
        ages_ix = digitize_ages_1yr(sim.people.age[uids])
        # Clip to within range
        ages_ix = np.clip(ages_ix, 0, module.pars.p_gall.shape[0] - 1)
        # For sex indexing
        gals = sim.people.female[uids].astype(int)
        gall_prob = module.pars.p_gall[ages_ix, gals]
        return np.array(p_cpg * gall_prob)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simplified version that doesn't account for gallstones.
        """
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    def will_become_chronic_carrier(self, uids):
        """
        Return those who proceed to chronic states
        """
        return self.pars.d_chro.filter(uids)

    def update_immunity(self, uids):
        """
        Simple approach: each new infection multiplies the agent's "susceptibility"
        by tppi^(#infections). One can further incorporate a time-based waning if desired.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        # If immunities wane, we'd handle that here
        return

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment. Uses dose-response approach.
        cfu_dose_per_exposure[uids] * n_exposures[uids] => cfu_dose
        Then P(resp) from drc, final p_infc is 1-(1- r * sus )^n_exposures or so
        """
        # p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        # For each agent, the final probability is 1 - ...
        # but here we do a simpler approach:
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp)**module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from direct contact. We treat
        p_infc = p_resp * susceptibility * rel_sus
        where p_resp is the fraction of possible transmissions from the infectious
        agent, etc.
        """
        return module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]

    def drc(self, cfu_dose):
        """
        Dose-response curve for ingestion of CFUs.
        p_response = 1 - (1 + cfu_dose *((2^(1/alpha)-1)/n50))^(-alpha)
        """
        alpha = self.pars.drc_alpha
        n50 = self.pars.drc_n50
        factor = ((2.0**(1.0/alpha) - 1.0)/n50)
        p_resp = 1.0 - (1.0 + cfu_dose*factor)**(-alpha)
        return p_resp

    def init_results(self):
        """Create the main results arrays for the simulation."""
        super().init_results()
        npts = self.sim.t.npts
        self.results += [
            ss.Result(self.name, "prevalence",     shape=npts, dtype=float, scale=False, label="Prevalence"),
            ss.Result(self.name, "new_infections", shape=npts, dtype=int,   scale=True,  label="New Infections"),
            ss.Result(self.name, "cum_infections", shape=npts, dtype=int,   scale=True,  label="Cumulative Infections"),
            ss.Result(self.name, "new_susceptible",shape=npts, dtype=int,   scale=True,  label="New Susceptible"),
            ss.Result(self.name, "new_prepatent",  shape=npts, dtype=int,   scale=True,  label="New Prepatent"),
            ss.Result(self.name, "new_acute",      shape=npts, dtype=int,   scale=True,  label="New Acute"),
            ss.Result(self.name, "cum_acute",      shape=npts, dtype=int,   scale=True,  label="Cumulative Acute"),
            ss.Result(self.name, "new_subclinical",shape=npts, dtype=int,   scale=True,  label="New Subclinical"),
            ss.Result(self.name, "new_chronic",    shape=npts, dtype=int,   scale=True,  label="New Chronic"),
            ss.Result(self.name, "new_recovered",  shape=npts, dtype=int,   scale=True,  label="New Recovered"),
            ss.Result(self.name, "new_deaths",     shape=npts, dtype=int,   scale=True,  label="New Dead"),
            ss.Result(self.name, "cum_deaths",     shape=npts, dtype=int,   scale=True,  label="Cumulative Dead"),
        ]
        return

    def update_results(self):
        """
        Called each timestep after transmissions are resolved to
        update the model's result arrays.
        """
        super().update_results()
        r = self.results
        ti = self.sim.ti
        n_alv = self.sim.people.alive.count()
        if n_alv == 0:
            return

        r.prevalence[ti] = r.n_infected[ti] / n_alv
        # Count new infections, including initial if ti==0
        new_inf_count = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            new_inf_count += self.n_initial_cases
        r.new_infections[ti] = new_inf_count
        r.cum_infections[ti] = np.sum(r.new_infections[:ti+1])

        r.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        r.new_prepatent[ti]   = np.count_nonzero(self.ti_prepatent   == ti)
        r.new_acute[ti]       = np.count_nonzero(self.ti_acute       == ti)
        r.cum_acute[ti]       = np.sum(r.new_acute[:ti+1])
        r.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        r.new_chronic[ti]     = np.count_nonzero(self.ti_chronic     == ti)
        r.new_recovered[ti]   = np.count_nonzero(self.ti_recovered   == ti)
        new_dead = np.count_nonzero(self.ti_dead == ti)
        r.new_deaths[ti]  = new_dead
        r.cum_deaths[ti]  = np.sum(r.new_deaths[:ti+1])
        return
