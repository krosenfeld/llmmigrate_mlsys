"""
Refactored Typhoid model for compatibility with updated starsim library.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim
import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

ss_int_ = ss.dtypes.int

__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human agent.
    Refactored to match starsim library's step-based flow:
      • step_state()   -- early in each timestep, update states
      • step()         -- create new infections, request deaths
      • step_die(uids) -- finalize state changes after death
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize module parameters."""
        super().__init__()
        self.default_pars(
            # Initial conditions and transmissibility
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infected/Diseased stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Long-term stages: Chronic
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death
            p_death=ss.bernoulli(p=0.01),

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
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),
            ),

            # starsim requires beta for networks, set to 1/dt to neutralize
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Prepatent distribution partials
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Immunity parameters
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay     = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_fixed_dur / typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_decay / typhoidsim.days_per_year)
        self.imm_peak        = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
            ss.State("susceptible",  default=False, label="Susceptible"),
            ss.State("infected",     default=False, label="Infectious"),
            ss.State("unexposed",    default=True,  label="Unexposed"),
            ss.State("prepatent",    default=False, label="Prepatent"),
            ss.State("acute",        default=False, label="Acute"),
            ss.State("subclinical",  default=False, label="Subclinical"),
            ss.State("chronic",      default=False, label="Chronic"),
            ss.State("recovered",    default=False, label="Recovered"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            # Numeric states
            ss.FloatArr("n_exposures",       default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount",   default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFUs per Single Exposure"),
            ss.FloatArr("cfu_dose",          default=0.0, label="Current CFU Dose"),
            ss.FloatArr("infectiousness",    default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections",      default=0.0, label="Number of Infections Over Life"),
            ss.FloatArr("susceptibility",    default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            ss.FloatArr("p_resp",    default=0.0, label="Probability of Response"),
            ss.FloatArr("p_infc",    default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route",   default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin",label="Origin of Infection"),

            # Overridden from base disease states
            ss.FloatArr("rel_sus",   default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative Transmissibility"),

            # Timers
            ss.FloatArr("ti_infected",    label="Time of Infection"),
            ss.FloatArr("ti_susceptible", label="Time Susceptible"),
            ss.FloatArr("ti_prepatent",   label="Time Prepatent"),
            ss.FloatArr("ti_subclinical", label="Time Subclinical"),
            ss.FloatArr("ti_acute",       label="Time Acute"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.FloatArr("ti_chronic",     label="Time Chronic"),
            ss.FloatArr("ti_recovered",   label="Time Recovered"),
            ss.FloatArr("ti_dead",        label="Time of Death"),
        )

        # RNGs for contact transmission
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """Executed before the simulation starts; validate parameters."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if init_prev is defined.
        """
        super().init_post()
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
        else:
            # Infect a subset who are currently susceptible
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            if len(initial_cases):
                self.set_prognoses(initial_cases)
                self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        return

    def step_state(self):
        """
        Called at the start of each timestep:
        • Move unexposed → susceptible
        • Update disease progression
        • Move acute/subclinical → chronic, etc.
        • Move recovered → susceptible
        """
        super().step_state()

        # 1. Set newly susceptible
        self.make_susceptible()

        # 2. Progress disease states (but do NOT request death here)
        #    That is done in step => progress_to_dead => request_death
        self.progress_to_diseased(self.sim.ti)
        self.progress_to_chronic(self.sim.ti)
        self.progress_to_recovered(self.sim.ti)
        # do not progress_to_dead here: keep for step (transmission) so that newly infected can also die in same step
        return

    def step(self):
        """
        Called after step_state() in each timestep:
        • Perform new infections
        • Request deaths
        """
        super().step()

        # 1. Infect new cases from each route
        self.make_new_cases_sequential()

        # 2. Trigger death
        self.progress_to_dead(self.sim.ti)
        return

    def step_die(self, uids):
        """
        Called after sim.people.request_death(uids) has confirmed those agents will die.
        Perform final cleanup for dead agents (reset states, etc.).
        """
        super().step_die(uids)
        self._update_death(uids)
        return

    def finalize(self):
        """Called at the end of the simulation."""
        super().finalize()
        return

    def update_results(self):
        """Store results each timestep."""
        super().update_results()
        res = self.results
        ti  = self.ti
        n   = np.count_nonzero(self.sim.people.alive)

        res.prevalence[ti]     = res.n_infected[ti] / n
        new_inf                = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            new_inf           += self.n_initial_cases
        res.new_infections[ti] = new_inf
        res.cum_infections[ti] = np.sum(res.new_infections[:ti+1])

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]   = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti]       = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti]       = np.sum(res.new_acute[:ti+1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]     = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti]   = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti]      = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti]      = np.sum(res.new_deaths[:ti+1])
        return

    # ----------------------------------------------------------------
    # Validation and minor utilities
    # ----------------------------------------------------------------
    def validate_beta(self):
        """
        Typhoid doesn't usually use a per-edge "beta" in the standard sense,
        but to remain compatible with starsim, define or override it if needed.
        """
        networks = self.sim.networks
        if networks and len(networks):
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)
            if self.pars.beta is None:
                # Neutralize effect: set beta=1/dt
                self.pars.beta = 1.0 / self.sim.dt
            # If scalar, apply for each network
            if sc.isnumber(self.pars.beta):
                val = self.pars.beta
                self.pars.beta = sc.objdict({k: [val, val] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k, num in self.pars.beta.items():
                    if sc.isnumber(num):
                        self.pars.beta[k] = [num, num]
        return

    def validate_environment(self):
        """Check if we have an environment in sim.demographics['environmentalpool']. """
        dem_mods = self.sim.demographics
        if dem_mods and len(dem_mods):
            env_key = "environmentalpool"
            try:
                if env_key in dem_mods.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{env_key} module not found -- no environmental transmission."
                ss.warn(msg)
        return

    def prepare_partial_prep_funs(self):
        """Partial application of prepatent distribution parameters, CFU-dose dependent."""
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdp = self.pars.prep_dur_dpars
        return (
            partial(self.pars.prep_dur_fun,
                    l1=pdp["mean_dur"]["lo"], l2=pdp["mean_dur"]["me"], l3=pdp["mean_dur"]["hi"],
                    x_12=th1, x_23=th2),
            partial(self.pars.prep_dur_fun,
                    l1=pdp["std_dur"]["lo"], l2=pdp["std_dur"]["me"], l3=pdp["std_dur"]["hi"],
                    x_12=th1, x_23=th2),
        )

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based probability that unexposed → susceptible transitions occur,
        see swirl code from EMOD. Implementation uses a simple slope-based approach.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        ages    = sim.people.age[uids]
        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - sim.dt, sat_age, slope)
        if sim.ti == 0:
            return p2
        out = ((p2 - p1)/(1.0 - p1))
        return np.clip(out, 0.0, 1.0)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Simplest function for unexposed → susceptible: always 1.0.
        """
        return np.ones(len(uids))

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """Use gallstone prevalence to scale chronic-carrier probability."""
        p = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        return p.p_cpg * p.p_gall[age_ints, sim.people.female[uids].astype(int)]

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """Fallback: just return p_cpg directly, ignoring gallstones."""
        return np.ones(len(uids))*module.pars.p_cpg

    # ----------------------------------------------------------------
    # State transitions from unexposed → susceptible
    # ----------------------------------------------------------------
    def make_susceptible(self):
        """
        People are born unexposed, then move to susceptible at age-based or
        probability-based intervals.
        """
        never_exposed = self.unexposed.uids
        # Decide who becomes susceptible
        to_sus = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[to_sus] = True
        self.unexposed[to_sus]   = False
        self.ti_susceptible[to_sus] = self.sim.ti
        return

    # ----------------------------------------------------------------
    # Step-die finalization
    # ----------------------------------------------------------------
    def _update_death(self, uids):
        """Reset states for agents who have died."""
        for state in [
            "susceptible", "infected", "prepatent", "acute", "subclinical",
            "chronic", "recovered",
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.unexposed[uids] = False
        return

    # ----------------------------------------------------------------
    # Disease lifecycle progression (besides new infections)
    # ----------------------------------------------------------------
    def progress_to_prepatent(self, ti):
        """Set prepatent for newly infected agents."""
        prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.infected[prep]    = True
        self.infected_ever[prep] = True
        self.susceptible[prep] = False
        self.unexposed[prep]   = False
        self.n_infections[prep] = self.n_infections[prep] + 1.0
        self.infectiousness[prep] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        Move prepatent → acute or subclinical.
        """
        # prepatent → acute
        p2a = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[p2a] = True
        self.prepatent[p2a] = False
        self.infectiousness[p2a] = self.pars.tai

        # prepatent → subclinical
        p2s = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[p2s] = True
        self.prepatent[p2s] = False
        self.infectiousness[p2s] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        acute/subclinical -> chronic
        """
        # acute → chronic
        a2c = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[a2c] = True
        self.acute[a2c]   = False
        self.infectiousness[a2c] = self.pars.tai * self.pars.tcri

        # subclinical → chronic
        s2c = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[s2c] = True
        self.subclinical[s2c] = False
        self.infectiousness[s2c] = self.pars.tai * self.pars.tcri
        return

    def progress_to_recovered(self, ti):
        """
        acute/subclinical -> recovered
        """
        # acute
        a2r = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[a2r] = True
        self.acute[a2r]     = False
        self.infected[a2r]  = False
        self.infectiousness[a2r] = 0.0

        # subclinical
        s2r = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[s2r] = True
        self.subclinical[s2r] = False
        self.infected[s2r]  = False
        self.infectiousness[s2r] = 0.0
        return

    def progress_to_dead(self, ti):
        """
        Agents with ti_dead <= ti are scheduled to die (request_death).
        This is invoked in step().
        """
        dead = (self.ti_dead <= ti).uids
        if len(dead):
            self.sim.people.request_death(dead)
        return

    def progress_to_susceptible(self, ti):
        """
        Recovered → susceptible.
        """
        r2s = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[r2s] = True
        self.recovered[r2s]   = False
        self.update_immunity(r2s)
        return

    # ----------------------------------------------------------------
    # Infections: main "step()" logic
    # ----------------------------------------------------------------
    def make_new_cases_sequential(self):
        """Default approach: contact-route, then environmental-route."""
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Contact-based transmission route. For each edge (src→trg) per step,
        calculate infection probability, etc.
        """
        new_cases = []
        sources   = []
        networks  = []
        betamap   = self._check_betas()
        dt        = self.sim.dt

        rel_trans = self.rel_trans.asnew(self.infected * self.rel_trans)
        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            edges    = net.edges
            nbetas   = betamap[nkey]
            # We only do forward direction (p1->p2) for Typhoid
            p1p2b0   = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                # skip if no transmission
                if beta == 0:
                    continue

                # Probability of response
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) \
                                   * rel_trans[src] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year)*dt)
                # Probability of infection
                new_bool = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
                new_cases.append(trg[new_bool])
                sources.append(src[new_bool])
                networks.append(np.full(np.count_nonzero(new_bool), dtype=ss_int_, fill_value=i))

        # combine
        if new_cases and sources:
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = []
            sources   = []
            networks  = []

        if len(new_cases):
            # set high dose
            high_val = self.pars.cfu_me_hi
            self.cfu_dose[new_cases] = high_val + 0.1*high_val
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
        return

    def make_new_cases_environmental(self):
        """
        Environment-route approach:
        susceptible agents get cfu_dose from environment with some frequency,
        then decide infection via dose-response curve. Infectious agents shed CFUs
        back to environment.
        """
        if not self.pars.has_environment:
            return
        dt   = self.sim.dt
        env_mod = self.sim.demographics["environmentalpool"]
        trans = self.pars.transmission

        # Expose susceptible
        s_uids = (self.susceptible).uids
        env_conc = env_mod.sv.cfu_conc[self.ti-1] if self.ti > 0 else env_mod.sv.cfu_conc[self.ti]
        n_alive = np.count_nonzero(self.sim.people.alive)
        expo_vol = 1.0 / max(n_alive, 1.0)

        # Number of exposures
        rate_arr = env_mod.pars.transmission.env2ppl_exposure_rate.rvs(len(s_uids))
        self.exposure_amount[s_uids] = (rate_arr / tyd.day2year)*dt
        self.n_exposures[s_uids] = self.exposure_amount[s_uids] / env_mod.pars.volume

        # Single-dose CFUs
        rel_t = env_mod.pars.transmission.rel_trans
        self.cfu_dose_per_exposure[s_uids] = env_conc*expo_vol*rel_t

        # Probability of infection
        new_bool = trans.env2ppl_p_inf.filter(s_uids)
        new_cases = s_uids[new_bool]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding from infected
        shed_rate = (env_mod.pars.transmission.shedding_rate / tyd.day2year)*dt
        cfu_shedded = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = env_mod.sv.cfu_conc[self.ti]*env_mod.pars.volume + cfu_shedded* shed_rate
        env_mod.sv.cfu_conc[self.ti] = current_level / env_mod.pars.volume

        buf_ind = (self.ti + 1) % env_mod.buffer_isteps
        env_mod.sv.cfu_conc_buffer[buf_ind] = env_mod.sv.cfu_conc[self.ti]
        return

    # ----------------------------------------------------------------
    # Prognoses: define durations and transitions for new infectees
    # ----------------------------------------------------------------
    def set_prognoses(self, uids, source_uids=None):
        """Define natural history timeline for new infection(s)."""
        p  = self.pars
        ti = self.sim.ti

        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        # who goes acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acu, scl = acu_scl

        # prepatent → acute or subclinical times
        self.ti_acute[acu]       = ti + dur_pre[np.isin(uids, acu)]
        self.ti_subclinical[scl] = ti + dur_pre[np.isin(uids, scl)]

        # time to seek treatment (only for acute)
        dur_wait = self.get_wait_duration(acu)
        self.ti_seek_trtmnt[acu] = self.ti_acute[acu] + dur_wait

        # who becomes a chronic carrier
        acu2chro = self.will_become_chronic_carrier(acu)
        scl2chro = self.will_become_chronic_carrier(scl)

        # durations
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + dur_scl

        # carriers can recover
        c2recover = acu2chro[p.p_rec.rvs(acu2chro)].concat(scl2chro[p.p_rec.rvs(scl2chro)])
        dur_chro  = self.get_chronic_duration(c2recover)
        self.ti_recovered[c2recover] = self.ti_chronic[c2recover] + dur_chro

        # non-carriers: some recover, some die
        can_die = np.setdiff1d(acu, acu2chro)
        to_die  = p.p_death.filter(can_die)
        acu2rec = can_die[~to_die]
        scl2rec = np.setdiff1d(scl, scl2chro)
        all2rec = acu2rec.concat(scl2rec).concat(c2recover)

        # set times
        dur_a = self.get_acute_duration_by_age(acu2rec)
        self.ti_recovered[acu2rec] = (self.ti_acute[acu2rec] + dur_a)
        dur_s = self.get_subclinical_duration_by_age(scl2rec)
        self.ti_recovered[scl2rec] = (self.ti_subclinical[scl2rec] + dur_s)

        # death
        dead = can_die[to_die]
        if len(dead):
            dur_dead = self.get_acute_duration_by_age(dead)
            self.ti_dead[dead] = self.ti_acute[dead] + dur_dead

        # after recovered
        dur_r = self.get_recovered_duration(all2rec)
        self.ti_susceptible[all2rec] = self.ti_recovered[all2rec] + dur_r
        return

    # ----------------------------------------------------------------
    # Helper methods to get durations
    # ----------------------------------------------------------------
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        arr = self.pars.dur_prep_dist.rvs(uids).astype(float) # days
        arr *= tyd.day2year
        return sc.randround(arr / dt)

    def get_acute_duration_by_age(self, uids):
        p  = self.pars
        dt = self.sim.dt
        arr = p.dur_inf_dist.rvs(uids)*tyd.days_per_week
        arr *= tyd.day2year
        return sc.randround(arr / dt)

    def get_subclinical_duration_by_age(self, uids):
        p  = self.pars
        dt = self.sim.dt
        arr = p.dur_inf_dist.rvs(uids)*tyd.days_per_week
        arr *= tyd.day2year
        return sc.randround(arr / dt)

    def get_wait_duration(self, uids):
        p  = self.pars
        dt = self.sim.dt
        arr = p.dur_wait2treatment.rvs(uids).astype(float)
        arr *= tyd.day2year
        return sc.randround(arr / dt)

    def get_recovered_duration(self, uids):
        p  = self.pars
        dt = self.sim.dt
        arr = p.dur_rec_dist.rvs(uids)
        arr *= tyd.day2year
        return sc.randround(arr / dt)

    def get_chronic_duration(self, uids):
        p  = self.pars
        dt = self.sim.dt
        arr = p.dur_chro_dist.rvs(uids)*tyd.days_per_week
        arr *= tyd.day2year
        return sc.randround(arr / dt)

    # ----------------------------------------------------------------
    # Probability-of-infection for different routes
    # ----------------------------------------------------------------
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """Dose-response for environment route."""
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp)**module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """Simplest contact function: rel_sus * susceptibility * p_resp."""
        return module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]

    def drc(self, cfu_dose):
        """
        Dose-response curve for environment-based infections.
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        top   = (2.0**(1.0/alpha) - 1.0)/n50
        p_response = 1.0 - (1.0 + cfu_dose*top)**(-alpha)
        return p_response

    # ----------------------------------------------------------------
    # Additional logic
    # ----------------------------------------------------------------
    def will_become_chronic_carrier(self, uids):
        """Check who (in uids) will become chronic carriers."""
        return self.pars.d_chro.filter(uids)

    def update_immunity(self, uids):
        """
        Basic mechanism: each infection gives partial immunity, tppi factor.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    # ----------------------------------------------------------------
    # Age-based param for infection durations
    # ----------------------------------------------------------------
    @staticmethod
    def inf_dur_mean(module, sim, uids):
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        out = np.ones(len(uids))
        out[sim.people.age[uids] < th_age] = module.pars.inf_dur_mean_le
        out[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        out = np.zeros(len(uids))
        out[sim.people.age[uids] < th_age] = module.pars.inf_dur_std_le
        out[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return out

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Dose-dependent mean prepatent duration."""
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Dose-dependent std dev prepatent duration."""
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Example alternative unexposed→susceptible function:
    Move fractions at 6mo, 3y, 6y. Gauld 2018, Fig. 2B
    """
    p_sus = np.zeros(len(uids))
    _6m, _3y, _6y = 0.5, 3.0, 6.0

    # Find who crosses each boundary
    # Because dt <=1, detect if agent's current age >= boundary, but was < boundary in the previous step
    def detect_boundary(age_thr):
        prev_age = sim.people.age[uids] - sim.dt
        curr_age = sim.people.age[uids]
        return (prev_age < age_thr) & (curr_age >= age_thr)

    cross_6m = detect_boundary(_6m)
    cross_3y = detect_boundary(_3y)
    cross_6y = detect_boundary(_6y)

    # Assign probabilities from Typhoid module parameters
    p_sus[cross_6m] = module.pars.p_unexp2sus_6m.filter(uids[cross_6m])
    p_sus[cross_3y] = module.pars.p_unexp2sus_3y.filter(uids[cross_3y])
    p_sus[cross_6y] = module.pars.p_unexp2sus_6y.filter(uids[cross_6y])
    return p_sus


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Return a callable for per-age bin parameter assignment.
    Example:
        age_bins = [0, 2, 5, 120]
        par_vals = [904.4, 240.9, 0.0]
        fn = stratify_parameter_by_age(age_bins, par_vals)
        val = fn(25) # => 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter