"""
Typhoid model, refactored for compatibility with the Starsim library.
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


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.

    Important points:
    - Agents start in an 'unexposed' state and transition to susceptible.
    - Probability (and timing) of transitions between states are determined by
      distributions and probabilities set in the parameters of this module.
    - This module can optionally handle both contact-based transmission (via
      Starsim networks) and environmental transmission (via a separate environmental
      module).
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters."""
        super().__init__()
        self.default_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Probability at 6m
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Probability at 3y
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Probability at 6y

            # Default mechanism to move agents from never exposed to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),  # CFU dose-dependent
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(
                mean=self.prepatent_mean_dur_function,
                stdev=self.prepatent_std_dur_function
            ),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters (illustrative)
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infected/diseased stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,   # in weeks
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(
                mean=self.inf_dur_mean,
                stdev=self.inf_dur_std
            ),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Long-term stages
            p_cpg=0.15,  # Probability of chronic if gallstones
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),  # Age/sex gallstone
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),  # in weeks
            dur_rec_dist=ss.constant(v=1.0),     # in days

            # Death in acute
            p_death=ss.bernoulli(p=0.01),

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # ENVIRONMENT PARAMETERS
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform()
            ),

            # For the underlying networks, Typhoid doesn't usually use "beta",
            # but the library requires it. We set a default value, fixed later.
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Precompute partial functions for prepatent duration
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity by age
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = np.array(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_fixed_dur / typhoidsim.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_decay / typhoidsim.days_per_year
        )
        self.imm_peak = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_max_acq_response
        )

        # Define states
        self.add_states(
            # Life cycle (infection) states
            ss.BoolArr("susceptible", default=False),
            ss.BoolArr("infected", default=False),
            ss.BoolArr("unexposed", default=True),
            ss.BoolArr("prepatent", default=False),
            ss.BoolArr("acute", default=False),
            ss.BoolArr("subclinical", default=False),
            ss.BoolArr("chronic", default=False),
            ss.BoolArr("recovered", default=False),
            ss.BoolArr("infected_ever", default=False),

            # Immunity-related states
            ss.FloatArr("n_exposures", 0.0),
            ss.FloatArr("exposure_amount", 0.0),
            ss.FloatArr("cfu_dose_per_exposure", 0.0),
            ss.FloatArr("cfu_dose", 0.0),
            ss.FloatArr("infectiousness", 0.0),
            ss.FloatArr("n_infections", 0.0),
            ss.FloatArr("susceptibility", 1.0),
            ss.FloatArr("immunity_acquired", 0.0),

            # Probability placeholders
            ss.FloatArr("p_resp", 0.0),
            ss.FloatArr("p_infc", 0.0),
            ss.FloatArr("p_route", 0.0),
            ss.FloatArr("infc_origin", 0.0),

            ss.FloatArr("rel_sus", 1.0),
            ss.FloatArr("rel_trans", 1.0),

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

        # Random number generators
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """ Initialize objects prior to simulation run. """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation needed for 'beta'.
        In Typhoid, we normally don't use it, but the library requires it.
        We set a default of 1/dt so the net effect is 1.0 each time step,
        unless the user provides a different value or dict for networks.
        """
        networks = self.sim.networks
        if networks and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; keys are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                self.pars.beta = 1.0 / self.sim.dt

            if sc.isnumber(self.pars.beta):
                bval = self.pars.beta
                self.pars.beta = {k: [bval, bval] for k in networks.keys()}
            elif isinstance(self.pars.beta, dict):
                # Check that each network has a key, if needed
                # (The library also checks this in practice.)
                for k, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[k] = [val, val]

    def validate_environment(self):
        """
        Check if an environmental module is present. If not found, set has_environment=False.
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules and len(demographic_modules) > 0:
            try:
                if environmental_key in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{environmental_key} module not found; will run without environmental transmission."
                ss.warn(msg)
        return

    def init_post(self):
        """
        Initialize agent states. Some people move from 'unexposed' to 'susceptible';
        optionally seed new cases if init_prev is set.
        """
        super().init_post()
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return

        initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
        if len(initial_cases):
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0
        return

    def prepare_partial_prep_funs(self):
        """
        Precompute partial functions returning parameters of prepatent durations.
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        f_mean = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["mean_dur"]["lo"],
            l2=pdpars["mean_dur"]["me"],
            l3=pdpars["mean_dur"]["hi"],
            x_12=th1,
            x_23=th2
        )
        f_std = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["std_dur"]["lo"],
            l2=pdpars["std_dur"]["me"],
            l3=pdpars["std_dur"]["hi"],
            x_12=th1,
            x_23=th2
        )
        return f_mean, f_std

    @property
    def infectious(self):
        """Return a boolean array of infectious people."""
        return self.infected

    @property
    def asymptomatic(self):
        """Return a boolean array of prepatent, subclinical, or chronic."""
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        """Return a boolean array of acute."""
        return self.acute

    def init_results(self):
        """Create standard results for Typhoid."""
        super().init_results()
        npts = self.sim.npts
        self.results += [
            ss.Result(self.name, "prevalence", npts, float, scale=False, label="Prevalence"),
            ss.Result(self.name, "new_infections", npts, int, scale=True, label="New Infections"),
            ss.Result(self.name, "cum_infections", npts, int, scale=True, label="Cumulative Infections"),
            ss.Result(self.name, "new_susceptible", npts, int, scale=True, label="New Susceptible"),
            ss.Result(self.name, "new_prepatent", npts, int, scale=True, label="New Prepatent"),
            ss.Result(self.name, "new_acute", npts, int, scale=True, label="New Acute"),
            ss.Result(self.name, "cum_acute", npts, int, scale=True, label="Cumulative Acute"),
            ss.Result(self.name, "new_subclinical", npts, int, scale=True, label="New Subclinical"),
            ss.Result(self.name, "new_chronic", npts, int, scale=True, label="New Chronic"),
            ss.Result(self.name, "new_recovered", npts, int, scale=True, label="New Recovered"),
            ss.Result(self.name, "new_deaths", npts, int, scale=True, label="New Dead"),
            ss.Result(self.name, "cum_deaths", npts, int, scale=True, label="Cumulative Dead"),
        ]
        return

    def make_susceptible(self):
        """
        Move people from unexposed to susceptible. The probability is set by
        pars.p_unexp2sus, which may be age-dependent or constant.
        """
        never_exposed = self.unexposed.uids
        # Evaluate who transitions to susceptible
        to_sus = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[to_sus] = True
        self.unexposed[to_sus] = False
        self.ti_susceptible[to_sus] = self.sim.ti

    def update_death(self, uids):
        """
        Reset states for agents who die.
        """
        self.susceptible[uids] = False
        self.infected[uids] = False
        self.prepatent[uids] = False
        self.acute[uids] = False
        self.subclinical[uids] = False
        self.chronic[uids] = False
        self.recovered[uids] = False
        self.unexposed[uids] = False

        self.ti_susceptible[uids] = np.nan
        self.ti_infected[uids] = np.nan
        self.ti_prepatent[uids] = np.nan
        self.ti_acute[uids] = np.nan
        self.ti_subclinical[uids] = np.nan
        self.ti_chronic[uids] = np.nan
        self.ti_recovered[uids] = np.nan
        return

    def update_pre(self):
        """
        Update disease progression among those already infected.

        This is usually called prior to adding new infections on each timestep.
        """
        ti = self.sim.ti
        self.make_susceptible()
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)

    def progress_to_prepatent(self, ti):
        """Set infected -> prepatent, record states, etc."""
        # Everyone newly flagged as prepatent at this time
        new_prepatent = (self.prepatent & (self.ti_prepatent == ti)).uids
        if len(new_prepatent):
            self.prepatent[new_prepatent] = True
            self.susceptible[new_prepatent] = False
            self.unexposed[new_prepatent] = False
            self.infected[new_prepatent] = True
            self.infected_ever[new_prepatent] = True
            # Increase number of infections
            self.n_infections[new_prepatent] += 1.0
            # Infectiousness in prepatent
            self.infectiousness[new_prepatent] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        """Progress prepatent -> acute or subclinical."""
        # prepatent -> acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        if len(prep2acute):
            self.acute[prep2acute] = True
            self.prepatent[prep2acute] = False
            self.infectiousness[prep2acute] = self.pars.tai

        # prepatent -> subclinical
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        if len(prep2subcl):
            self.subclinical[prep2subcl] = True
            self.prepatent[prep2subcl] = False
            self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        """
        acute -> chronic
        subclinical -> chronic
        """
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        if len(acu2chro):
            self.chronic[acu2chro] = True
            self.acute[acu2chro] = False
            self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        if len(sub2chro):
            self.chronic[sub2chro] = True
            self.subclinical[sub2chro] = False
            self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        """Mark the time of death for some agents, to be reconciled with sim."""
        dead_now = (self.ti_dead <= ti).uids
        if len(dead_now):
            self.sim.people.request_death(dead_now)

    def progress_to_recovered(self, ti):
        """Move acute/subclinical -> recovered."""
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        if len(acu2rec):
            self.recovered[acu2rec] = True
            self.acute[acu2rec] = False
            self.infected[acu2rec] = False
            self.infectiousness[acu2rec] = 0.0

        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        if len(sub2rec):
            self.recovered[sub2rec] = True
            self.subclinical[sub2rec] = False
            self.infected[sub2rec] = False
            self.infectiousness[sub2rec] = 0.0

    def progress_to_susceptible(self, ti):
        """Move recovered -> susceptible after a certain waiting period."""
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        if len(rec2suc):
            self.susceptible[rec2suc] = True
            self.recovered[rec2suc] = False
            self.update_immunity(rec2suc)

    def get_prepatent_duration_by_exposure(self, uids):
        """Return an array of prepatent durations, in timesteps."""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids)
        # Convert to years, then to timesteps
        dur_years = dur_prep * tyd.day2year
        n_steps = sc.randround(dur_years / dt)
        return n_steps

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_years = dur * tyd.day2year
        n_steps = sc.randround(dur_years / dt)
        return n_steps

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_years = dur * tyd.day2year
        n_steps = sc.randround(dur_years / dt)
        return n_steps

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        dur_wait = self.pars.dur_wait2treatment.rvs(uids)
        dur_years = dur_wait * tyd.day2year
        n_steps = sc.randround(dur_years / dt)
        return n_steps

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        dur_rec = self.pars.dur_rec_dist.rvs(uids)
        dur_years = dur_rec * tyd.day2year
        n_steps = sc.randround(dur_years / dt)
        return n_steps

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        dur_chro = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_years = dur_chro * tyd.day2year
        n_steps = sc.randround(dur_years / dt)
        return n_steps

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Mean parameter for prepatent duration, used by dur_prep_dist."""
        if uids is None:
            return []
        mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
        return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Stdev parameter for prepatent duration, used by dur_prep_dist."""
        if uids is None:
            return []
        std = module.partial_prep_dur_std(module.cfu_dose[uids])
        return np.array(std)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Default method to move all unexposed to susceptible instantly.
        Return an array of ones => probability = 1 for each agent in uids.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based probability of moving from unexposed to susceptible.
        Follows Gauld2018 approach.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope

        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of chronic infection, factoring in gallstone prevalence.
        """
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        No gallstone usage -- the probability is just p_cpg for all.
        """
        mpars = module.pars
        return np.array([mpars.p_cpg] * len(uids))

    def will_become_chronic_carrier(self, uids):
        """Return who (from a set of UIDs) becomes chronic."""
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define how each new infection will progress. This assigns durations for
        each disease stage. The natural history flow is:
            unexposed -> susceptible -> infected -> prepatent -> [acute or subclinical] -> possibly chronic or recovered -> possibly die
        """
        p = self.pars
        ti = self.sim.ti

        # Mark as prepatent at this time step
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Who becomes acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Assign transitions for those who become acute
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
        # And for subclinical
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # If we interpret waiting time for acute
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Chronic carriers
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu

        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Possibly recover from chronic after some time
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        )
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Among acutes who do not become carriers, some recover, some die
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Among subclinicals who do not become carriers, they recover
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        # Time of death for those who do not survive
        dead_uids = can_die_uids[will_die]
        if dead_uids.size:
            dr_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dr_acu

        # Time of recovery for those who do not become carriers
        dr_acu = self.get_acute_duration_by_age(acu2rec_uids)
        dr_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dr_acu
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dr_scl

        # Then become susceptible again after a certain duration
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec

    def make_new_cases(self):
        """
        Public method to handle all new infections for this disease module.
        Possibly includes multiple modes of transmission (contact, environment).
        """
        self.make_new_cases_sequential()

    def make_new_cases_sequential(self):
        """
        Example approach: handle contact route, then environment route.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()

    def _check_betas(self):
        """ Lower-level method to ensure the sim networks match the Beta dictionary. """
        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:
            for bkey, val in self.pars.beta.items():
                if bkey not in netkeys:
                    # Attempt guess
                    if not bkey.endswith('net'):
                        guess = bkey + 'net'
                        if guess in netkeys:
                            betamap[guess] = val
                        else:
                            errormsg = f'No network for beta param "{bkey}"; net keys: {netkeys}'
                            raise ValueError(errormsg)
                    else:
                        errormsg = f'No network for beta param "{bkey}"; net keys: {netkeys}'
                        raise ValueError(errormsg)
                else:
                    betamap[bkey] = val
        return betamap

    def make_new_cases_contact(self):
        """
        Transmission from contact edges. Each src->trg pair has 1 "exposure;"
        probability of infection depends on the source's infectiousness
        plus target's susceptibility, etc.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        # Relative transmissibility for sources
        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            nbetas = betamap[nkey]
            edges = net.edges

            # We only implement a single direction transmissions, override below
            p1p2 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, this_beta in [p1p2]:
                if this_beta == 0:
                    continue

                # Probability of an exposure each step
                # Here we interpret exposure as "exposure2contact_rate per year" -> multiply by dt
                # Infectiousness factor
                self.p_resp[trg] = (
                    (self.infectiousness[src] / self.pars.tai)
                    * rel_trans[src]
                    * (self.pars.transmission.exposure2contact_rate / tyd.day2year)
                    * dt
                )

                # Probability of infection
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_inf = trg[new_cases_bool]
                src_inf = src[new_cases_bool]

                if len(new_inf):
                    new_cases.append(new_inf)
                    sources.append(src_inf)
                    networks.append(np.full(len(src_inf), ss_int_, fill_value=i))

        if len(new_cases):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources = np.empty(0, dtype=int)
            networks = np.empty(0, dtype=int)

        # If new cases found, set prognoses
        if len(new_cases):
            # In contact route, we treat as high dose
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1*self.pars.cfu_me_hi
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Transmission route: environment -> people, and people -> environment.
        """
        if not self.pars.has_environment:
            return []
        ti = self.sim.ti
        dt = self.sim.dt
        alive_count = np.count_nonzero(self.sim.people.alive)
        if alive_count == 0:
            return []

        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Weighted exposure volume "shared" among all living agents
        exposure_volume = 1.0 / alive_count

        # 1) environment -> people
        susc_uids = self.susceptible.asnew(self.susceptible * self.rel_sus).uids
        self.exposure_amount[susc_uids] = ( environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size)
                                            / tyd.day2year * dt )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # CFUs each susceptible agent obtains
        self.cfu_dose_per_exposure[susc_uids] = ( environment.sv.cfu_conc[ti - 1]
                                                  * exposure_volume
                                                  * env_trans_pars.rel_trans )
        got_infected_bool = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected_bool]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # 2) people -> environment (shedding)
        effective_shedding = environment.pars.transmission.shedding_rate / tyd.day2year * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from the environment route, using a dose-response curve.
        """
        # p_response ~ "drc" with number of CFUs each agent receives from environment
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = (1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids])
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact with an infected agent.
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.array(p_infc)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-dependent mean (lognormal_ex) for acute/subclinical duration.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        mean_arr = np.ones(len(uids))
        mean_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_mean_le
        mean_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent std (lognormal_ex) for acute/subclinical duration.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        std_arr = np.zeros(len(uids))
        low_age = sim.people.age[uids] < th_age
        std_arr[low_age] = module.pars.inf_dur_std_le
        std_arr[~low_age] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        """
        After each infection, we update susceptibility according to T-Cell or
        humoral immunity, using a factor self.pars.tppi per infection.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]

    def drc(self, cfu_dose):
        """
        Dose-response curve for environment-based infection.
        """
        alpha = self.pars.drc_alpha
        n50 = self.pars.drc_n50
        numerator = (2.0 ** (1.0 / alpha) - 1.0) / n50
        pr = 1.0 - (1.0 + cfu_dose * numerator) ** (-alpha)
        return pr

    def update_results(self):
        """
        Gather results: number infected, new infections, etc.
        """
        super().update_results()
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)

        # Shortcut references
        res = self.results
        # Prevalence
        res.prevalence[ti] = res.n_infected[ti] / n_alive if n_alive else 0.0
        # With new infections, include any at time 0
        new_infs = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            new_infs += self.n_initial_cases
        res.new_infections[ti] = new_infs
        res.cum_infections[ti] = np.sum(res.new_infections[:ti+1])

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = np.sum(res.new_acute[:ti+1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = np.sum(res.new_deaths[:ti+1])


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-partitioned transitions from unexposed to susceptible at:
      - 6 months -> p_unexp2sus_6m
      - 3 years -> p_unexp2sus_3y
      - 6 years -> p_unexp2sus_6y
    Default: no transitions outside these ages, i.e., they're handled in code.

    People who cross these age thresholds in the time step are tested against
    the corresponding probability to transition to susceptible.
    """
    p_sus = np.zeros(len(uids))

    # Named ages in years
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # Detect who crosses each threshold
    def _crossed_age_thr(age_thr):
        return ((sim.people.age - sim.dt) < age_thr) & (sim.people.age >= age_thr)

    became_6m = _crossed_age_thr(_6m)
    became_3y = _crossed_age_thr(_3y)
    became_6y = _crossed_age_thr(_6y)

    inds_6m = uids[became_6m[uids]]
    inds_3y = uids[became_3y[uids]]
    inds_6y = uids[became_6y[uids]]
    p_sus[became_6m[uids]] = module.pars.p_unexp2sus_6m(inds_6m).astype(float)
    p_sus[became_3y[uids]] = module.pars.p_unexp2sus_3y(inds_3y).astype(float)
    p_sus[became_6y[uids]] = module.pars.p_unexp2sus_6y(inds_6y).astype(float)

    return p_sus


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a function that maps each age to a parameter value based on
    user-supplied bins.

    This is used, for example, to define a piecewise constant immunity function
    with respect to age. Each bin corresponds to an age range.
    """
    def fn_age_stratified(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return fn_age_stratified
