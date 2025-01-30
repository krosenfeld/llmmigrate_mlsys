"""
Typhoid model
"""
import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum


ss_int_ = ss.dtypes.int

__all__ = ["Typhoid"]  # The disease module
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]  # Context-specific functions


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent. Refactored to maintain compatibility with the starsim library.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Set default parameters
        self.default_pars(
            # Initial conditions and transmissibility
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # Mechanism to move agents from never-exposed to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),  # CFU dose-dependent params
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(
                mean=self.prepatent_mean_dur_function,
                stdev=self.prepatent_std_dur_function,
            ),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infection stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(
                mean=self.inf_dur_mean,
                stdev=self.inf_dur_std,
            ),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Chronic
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death
            p_death=ss.bernoulli(p=0.01),

            # Within-host parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment parameters
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),  # placeholder for multi-route selection
            ),

            # Note: Typhoid does not use beta in the conventional sense,
            # but we supply it to keep network code happy. By default, it
            # is set to 1/dt such that effective per-step is 1.0.
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Precompute partial functions for prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Stratify immunity parameters by age
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = np.array(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = np.array(
            self.pars.immunity_max_acq_response
        )

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_fixed_dur / typhoidsim.days_per_year,
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_decay / typhoidsim.days_per_year,
        )
        self.imm_peak = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_max_acq_response
        )

        # Define disease states
        self.add_states(
            # Infection progression
            ss.State("susceptible", default=False),
            ss.State("infected", default=False),
            ss.State("unexposed", default=True),
            ss.State("prepatent", default=False),
            ss.State("acute", default=False),
            ss.State("subclinical", default=False),
            ss.State("chronic", default=False),
            ss.State("recovered", default=False),
            ss.State("infected_ever", default=False),

            # Immunity/infectiousness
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

            # Event timings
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

        # RNGs for contact-based new infections
        self.rng_target = ss.rand_raw(name="target")
        self.rng_source = ss.rand_raw(name="source")

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """
        Called during sim.init() (pre-people-init-post).
        Validate parameters, environment, etc.
        """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        For typhoid, set beta=1/dt if not defined, so that the net effect is 1.0
        for the contact route. Or store it in a dict with keys matching networks.
        """
        networks = self.sim.networks
        if networks and len(networks) > 0:
            if "beta" not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; keys: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            # We effectively set beta=1/dt so that net effect is ~1
            if self.pars.beta is None:
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this bi-directionally
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})

            # If beta is a dict, check each entry is also a 2-element list
            elif isinstance(self.pars.beta, dict):
                for netkey, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[netkey] = [val, val]
        return

    def validate_environment(self):
        """
        Check if an 'environmentalpool' module is present, indicating environmental route
        """
        if not self.sim.demographics:
            return
        demog_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if environmental_key in demog_modules:
            self.pars.has_environment = True
        else:
            self.pars.has_environment = False
        return

    def init_post(self):
        """
        Set initial values for agent states, e.g. how many start as susceptible,
        or seed new cases if init_prev is provided.
        """
        super().init_post()

        # Move from unexposed to susceptible
        self.make_susceptible()

        # Seed new cases
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
        else:
            candidates = (self.susceptible).uids
            init_cases = self.pars.init_prev.filter(candidates)
            self.set_prognoses(init_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(init_cases)
        return

    def init_results(self):
        """
        Make custom results
        """
        super().init_results()
        npts = self.sim.npts
        self.define_results(
            ss.Result("prevalence",     dtype=float, scale=False, shape=npts, label="Prevalence"),
            ss.Result("new_infections", dtype=int,   scale=True,  shape=npts, label="New Infections"),
            ss.Result("cum_infections", dtype=int,   scale=True,  shape=npts, label="Cumulative Infections"),
            ss.Result("new_susceptible",dtype=int,   scale=True,  shape=npts, label="New Susceptible"),
            ss.Result("new_prepatent",  dtype=int,   scale=True,  shape=npts, label="New Prepatent"),
            ss.Result("new_acute",      dtype=int,   scale=True,  shape=npts, label="New Acute"),
            ss.Result("cum_acute",      dtype=int,   scale=True,  shape=npts, label="Cumulative Acute"),
            ss.Result("new_subclinical",dtype=int,   scale=True,  shape=npts, label="New Subclinical"),
            ss.Result("new_chronic",    dtype=int,   scale=True,  shape=npts, label="New Chronic"),
            ss.Result("new_recovered",  dtype=int,   scale=True,  shape=npts, label="New Recovered"),
            ss.Result("new_deaths",     dtype=int,   scale=True,  shape=npts, label="New Dead"),
            ss.Result("cum_deaths",     dtype=int,   scale=True,  shape=npts, label="Cumulative Dead"),
        )
        return

    # -- Step methods for the new library: rename old usage to match new style --

    def step_state(self):
        """
        Replaces old "update_pre": at the start of the timestep, handle
        disease progression updates in each agent (e.g. going from prepatent
        to acute, etc.). In the new library, called once per step at the start.
        """
        self.make_susceptible()
        self.progress_to_diseased(self.sim.ti)
        self.progress_to_chronic(self.sim.ti)
        self.progress_to_recovered(self.sim.ti)
        # We'll handle "progress_to_dead" in self.step(), so we can request deaths
        return

    def step_die(self, uids):
        """
        Replaces old "update_death": called by the Sim after these agents are
        actually removed. We want to reset internal states if needed.
        """
        for state in [
            "susceptible",
            "infected",
            "prepatent",
            "acute",
            "subclinical",
            "chronic",
            "recovered",
            "unexposed",
        ]:
            self.statesdict[state][uids] = False
            tistate = f"ti_{state}"
            if tistate in self.statesdict:
                self.statesdict[tistate][uids] = np.nan
        return

    def step(self):
        """
        Replaces old "make_new_cases": handle new infections from different routes,
        also handle any deaths that arise from the disease.
        Called once each timestep after step_state().
        """
        # Transmission from contact route
        self.make_new_cases_contact()

        # Transmission from environment
        self.make_new_cases_environmental()

        # For any agent who is scheduled to die (ti_dead <= now),
        # request that they die. Then the sim will call step_die().
        death_uids = (self.ti_dead <= self.sim.ti).uids
        if len(death_uids):
            self.sim.people.request_death(death_uids)
        return

    def update_results(self):
        """
        Called by the sim at the end of the timestep. Replaces old "update_results".
        """
        super().update_results()
        res = self.results
        ti = self.ti  # new library: self.ti is the module's time index
        alive = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res.n_infected[ti] / alive if alive else 0.0

        # Count new_infections and cumulative
        initial_cases = self.n_initial_cases if (ti == 0) else 0
        newly_infected = np.count_nonzero(self.ti_prepatent == ti) + initial_cases
        res.new_infections[ti] = newly_infected
        res.cum_infections[ti] = res.cum_infections[ti - 1] + newly_infected if ti > 0 else newly_infected

        # The rest
        res.new_susceptible[ti]  = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]    = np.count_nonzero(self.ti_prepatent == ti)
        new_acute                = np.count_nonzero(self.ti_acute == ti)
        res.new_acute[ti]        = new_acute
        res.cum_acute[ti]        = (res.cum_acute[ti - 1] + new_acute) if ti > 0 else new_acute
        res.new_subclinical[ti]  = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]      = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti]    = np.count_nonzero(self.ti_recovered == ti)
        new_deaths               = np.count_nonzero(self.ti_dead == ti)
        res.new_deaths[ti]       = new_deaths
        res.cum_deaths[ti]       = (res.cum_deaths[ti - 1] + new_deaths) if ti > 0 else new_deaths
        return

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate the function that returns parameters for prepatent durations
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        pp_mean = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["mean_dur"]["lo"],
            l2=pdpars["mean_dur"]["me"],
            l3=pdpars["mean_dur"]["hi"],
            x_12=th1,
            x_23=th2,
        )
        pp_std = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["std_dur"]["lo"],
            l2=pdpars["std_dur"]["me"],
            l3=pdpars["std_dur"]["hi"],
            x_12=th1,
            x_23=th2,
        )
        return pp_mean, pp_std

    @property
    def infectious(self):
        """For starsim standard interface: who is infectious?"""
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    # ------------------------------------------------------------------
    # State progression
    # ------------------------------------------------------------------
    def make_susceptible(self):
        """
        Our model: everyone starts in unexposed -> some become susceptible based
        on an age-based probability (p_unexp2sus).
        """
        never_exposed = (self.unexposed).uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.ti
        return

    def progress_to_prepatent(self, ti):
        """
        Once new infections are set, these newly infected become prepatent
        """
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
        """
        prepatent -> either acute or subclinical
        """
        # prepatent -> acute
        prep2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acu] = True
        self.prepatent[prep2acu] = False
        self.infectiousness[prep2acu] = self.pars.tai

        # prepatent -> subclinical
        prep2scl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2scl] = True
        self.prepatent[prep2scl] = False
        self.infectiousness[prep2scl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        acute/subclinical -> chronic
        """
        # acute -> chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical -> chronic
        scl2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[scl2chro] = True
        self.subclinical[scl2chro] = False
        self.infectiousness[scl2chro] = self.pars.tai * self.pars.tsri
        return

    def progress_to_recovered(self, ti):
        """
        acute/subclinical -> recovered -> eventually susceptible
        """
        # acute -> recovered
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        # subclinical -> recovered
        scl2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[scl2rec] = True
        self.subclinical[scl2rec] = False
        self.infected[scl2rec] = False
        self.infectiousness[scl2rec] = 0.0

        # recovered -> susceptible
        rec2sus = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2sus] = True
        self.recovered[rec2sus] = False
        self.update_immunity(rec2sus)
        return

    # ------------------------------------------------------------------
    # Prognosis (who gets acute vs subclinical, who recovers vs dies, etc.)
    # ------------------------------------------------------------------
    def set_prognoses(self, uids, source_uids=None):
        """
        For newly infected agents, set the entire disease course times.
        """
        p = self.pars
        ti = self.sim.ti

        # Mark as prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Who becomes acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acu_uids, scli_uids = acu_scl

        # Times to acute
        self.ti_acute[acu_uids] = ti + dur_pre[np.isin(uids, acu_uids)]

        # Times to subclinical
        self.ti_subclinical[scli_uids] = ti + dur_pre[np.isin(uids, scli_uids)]

        # For acute, schedule potential treatment
        dur_wait = self.get_wait_duration(acu_uids)
        self.ti_seek_trtmnt[acu_uids] = self.ti_acute[acu_uids] + dur_wait

        # Which acute or subclinical become chronic
        acu2chro = self.will_become_chronic_carrier(acu_uids)
        scli2chro = self.will_become_chronic_carrier(scli_uids)
        # Times to chronic from acute
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        # Times to chronic from subclinical
        dur_scl = self.get_subclinical_duration_by_age(scli2chro)
        self.ti_chronic[scli2chro] = self.ti_subclinical[scli2chro] + dur_scl

        # Potentially recover from chronic
        chro2rec_uids = acu2chro[p.p_rec.rvs(acu2chro)]
        chro2rec_uids = chro2rec_uids.concat(scli2chro[p.p_rec.rvs(scli2chro)])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Now handle those who do not become chronic
        can_die_uids = np.setdiff1d(acu_uids, acu2chro)
        will_die = p.p_death.filter(can_die_uids)
        dead_acute = can_die_uids[will_die]
        acu2rec_uids = can_die_uids[~np.isin(can_die_uids, dead_acute)]

        # subclinical -> recovered
        scl2rec_uids = np.setdiff1d(scli_uids, scli2chro)
        # combine them so we can handle them similarly
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        # Times: acute -> recovered
        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu

        # Times: subclinical -> recovered
        dur_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl

        # Times: those who die
        if len(dead_acute):
            dur_dead = self.get_acute_duration_by_age(dead_acute)
            self.ti_dead[dead_acute] = self.ti_acute[dead_acute] + dur_dead

        # Times: recovered -> susceptible
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    def will_become_chronic_carrier(self, uids):
        """
        Decide who transitions to chronic
        """
        return self.pars.d_chro.filter(uids)

    # ------------------------------------------------------------------
    # Transmission: contact and environmental
    # ------------------------------------------------------------------
    def make_new_cases_contact(self):
        """
        Old "make_new_cases_contact", used by self.step().
        Common-random-number-safe approach is done via edges + rng.
        """
        # We do the mapping from external code
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            βs = betamap[nkey]
            edges = net.edges
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # We'll do only p1->p2
            p1p2b0 = [edges.p1, edges.p2, βs[0]]
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # Probability of exposure + infection
                # For Typhoid, we skip "beta_per_dt" because we set it to ~1/dt
                # Instead, we do p_resp = ...
                # an approximate measure from relative transmissibility
                self.p_resp[trg] = (
                    (self.infectiousness[src] / self.pars.tai)
                    * rel_trans[src]
                    * (self.pars.transmission.exposure2contact_rate / tyd.day2year)
                    * self.sim.dt
                )

                # final probability
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), ss_int_ , i))

        if not (len(new_cases) and len(sources)):
            return [], [], []

        new_cases = ss.uids.cat(new_cases)
        new_cases, inds = new_cases.unique(return_index=True)
        sources = ss.uids.cat(sources)[inds]
        networks = np.concatenate(networks)[inds]

        if len(new_cases):
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi * 1.1  # large enough to count as "high dose"
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Add new cases from environment -> people route.
        Called by self.step().
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        environment = self.sim.demographics["environmentalpool"]
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        alive = self.sim.people.alive.count()
        if alive < 1:
            return []

        # Distribute cfu's among susceptible
        susc_uids = self.susceptible.asnew(self.susceptible * self.rel_sus).uids

        # exposures
        self.exposure_amount[susc_uids] = (
            environment.pars.transmission.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year
        ) * dt
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # cfu conc
        exposure_vol = 1.0 / alive  # approx volume share for each agent
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_vol * env_trans_pars.rel_trans
        )

        # Final probability
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: People -> environment
        effective_shdding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shed_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume
        current_level += shed_cfu * effective_shdding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    # ------------------------------------------------------------------
    # Durations
    # ------------------------------------------------------------------
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        dur_prep_days = self.pars.dur_prep_dist.rvs(uids)
        dur_prep_years = dur_prep_days * tyd.day2year
        return sc.randround(dur_prep_years / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_acu_days = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu_years = dur_acu_days * tyd.day2year
        return sc.randround(dur_acu_years / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_scl_days = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl_years = dur_scl_days * tyd.day2year
        return sc.randround(dur_scl_years / dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        dur_wait_days = self.pars.dur_wait2treatment.rvs(uids)
        dur_wait_years = dur_wait_days * tyd.day2year
        return sc.randround(dur_wait_years / dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        dur_rec_days = self.pars.dur_rec_dist.rvs(uids)
        dur_rec_years = dur_rec_days * tyd.day2year
        return sc.randround(dur_rec_years / dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        dur_chro_days = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro_years = dur_chro_days * tyd.day2year
        return sc.randround(dur_chro_years / dt)

    # ------------------------------------------------------------------
    # Probability-of-infection helper methods
    # ------------------------------------------------------------------
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment route, applying a standard dose-response curve
        plus partial immunity.
        """
        cfu = module.cfu_dose_per_exposure[uids]
        p_resp = module.drc(cfu)
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact route: depends on p_resp (source->target)
        plus partial immunity.
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.array(p_infc)

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based probability of moving from unexposed to susceptible.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        ages = sim.people.age[uids]

        # Sigmoids at times
        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - sim.dt, sat_age, slope)

        if sim.ti == 0:
            return p2
        else:
            return ((p2 - p1) / (1.0 - p1))

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic carriers if they have gallstones, etc.
        """
        p = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        # gall info by [age, sex]
        p_chronic = p.p_cpg * p.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chronic)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        If ignoring gallstone data, revert to a single p_cpg
        """
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    def drc(self, cfu_dose):
        """
        Dose-response curve for environment route, from Enger 2013 (QMRA).
        p_response = 1 - [1 + cfu_dose * (2^(1/alpha) -1)/N50]^(-alpha)
        """
        alpha = self.pars.drc_alpha
        n50 = self.pars.drc_n50
        scale = (2.0 ** (1.0 / alpha) - 1.0) / n50
        p_response = 1.0 - (1.0 + cfu_dose * scale) ** (-alpha)
        return p_response

    # For infected->recovered->susceptible transitions
    def update_immunity(self, uids):
        """
        Basic mechanism: each infection multiplies by tppi, so susceptibility
        is (1 - tppi)^(n_infections).
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    # ------------------------------------------------------------------
    # Durations for acute/subclinical
    # ------------------------------------------------------------------
    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-based mean for lognormal_ex distribution,
        depends on whether age < inf_dur_th_age or not
        """
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        arr = np.ones(len(uids))
        older = sim.people.age[uids] >= th
        arr[~older] = module.pars.inf_dur_mean_le
        arr[ older] = module.pars.inf_dur_mean_geq
        return arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-based std for lognormal_ex distribution
        """
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        arr = np.zeros(len(uids))
        older = sim.people.age[uids] >= th
        arr[~older] = module.pars.inf_dur_std_le
        arr[older] = module.pars.inf_dur_std_geq
        return arr


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    At 6 months, 3 years, 6 years, a fraction of unexposed people
    become susceptible. See Gauld 2018.
    """
    p_sus = np.zeros(len(uids))

    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # Detect who passes each age
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    # Assign probabilities
    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Return a boolean array for who crosses age_anniversary this step
    """
    prev = sim.people.age - sim.dt
    curr = sim.people.age
    return ((prev < age_anniversary) & (curr >= age_anniversary))


def _detect_birthday(sim):
    """
    Return bool array for who had birthdays, i.e. age crosses an integer boundary
    """
    prev_int_age = (sim.people.age - sim.dt).astype(int)
    curr_int_age = (sim.people.age).astype(int)
    return (curr_int_age - prev_int_age) == 1


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a function that maps ages into a parameter, e.g. for immunity.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
