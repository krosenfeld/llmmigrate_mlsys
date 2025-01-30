"""
Typhoid model.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

ss_int_ = ss.dtypes.int

__all__ = ["Typhoid"]
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """
        Initialize with parameters. This module is structured so that all
        default parameter values are defined here, and then updated from
        user input or project defaults.
        """
        super().__init__(*args, **kwargs)

        # Define default parameter values
        self.define_pars(
            # Basic setup: initial conditions and "beta" placeholders
            init_prev=ss.bernoulli(p=0.005),

            # Mechanism controlling transitions from "never exposed" to "susceptible"
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            unexp2sus_saturation_age=20.0,    
            unexp2sus_slope=1.0,

            # Durations for the prepatent (incubation) stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity waning
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Probabilities of acute vs subclinical
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Chronic states
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),  # weeks
            dur_rec_dist=ss.constant(v=1.0),

            # Mortality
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

            # Beta placeholder: by default set to None. We'll handle it in validate_beta().
            beta=None,
        )

        # Update with user-supplied parameters
        self.update_pars(pars, **kwargs)

        # Partial function creation for prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Stratification for immunity waning w.r.t. age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_fixed_dur / typhoidsim.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_decay / typhoidsim.days_per_year
        )
        self.imm_peak        = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_max_acq_response
        )

        # Define the states
        self.define_states(
            ss.State("susceptible",  default=False, label="Susceptible"),
            ss.State("infected",     default=False, label="Infectious"),
            ss.State("unexposed",    default=True,  label="Unexposed"),
            ss.State("prepatent",    default=False, label="Prepatent"),
            ss.State("acute",        default=False, label="Acute"),
            ss.State("subclinical",  default=False, label="Subclinical"),
            ss.State("chronic",      default=False, label="Chronic"),
            ss.State("recovered",    default=False, label="Recovered"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            # Immunity-related states
            ss.FloatArr("n_exposures",        default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount",    default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.FloatArr("cfu_dose",           default=0.0, label="Exposure amount (CFUs)"),
            ss.FloatArr("infectiousness",     default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections",       default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility",     default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired",  default=0.0, label="Acquired Immunity Level"),

            ss.FloatArr("p_resp",      default=0.0, label="Probability of Response"),
            ss.FloatArr("p_infc",      default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route",     default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", default=np.nan, label="Origin of infection"),

            ss.FloatArr("rel_sus",  default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # Timing states
            ss.FloatArr("ti_infected",    label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
            ss.FloatArr("ti_prepatent",   label="Start of prepatent stage"),
            ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
            ss.FloatArr("ti_acute",       label="Start of acute stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic",     label="Start of chronic stage"),
            ss.FloatArr("ti_recovered",   label="Time of recovery"),
            ss.FloatArr("ti_dead",        label="Time of death"),
        )

        # RNGs
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None  # track initial cases
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation for beta
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # This ensures effectively no scaling from network-based "beta"
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply it across all networks bidirectionally
            if sc.isnumber(self.pars.beta):
                b = self.pars.beta
                self.pars.beta = sc.objdict({k: [b, b] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[k] = [val, val]
        return

    def validate_environment(self):
        """
        Validate presence or absence of an environment module, if needed
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            try:
                if environmental_key in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{environmental_key} module not found. Will run simulation without environmental transmission."
                ss.warn(msg)
        return

    def init_post(self):
        """
        Set initial values, e.g. which individuals are susceptible,
        seed initial prevalence, etc.
        """
        super().init_post()

        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return

        if self.pars.init_prev is not None:
            susceptibles = self.susceptible.uids
            initial_cases = self.pars.init_prev.filter(susceptibles)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.ti)
            self.n_initial_cases = len(initial_cases)

        return

    def init_results(self):
        """
        Initialize result objects
        """
        super().init_results()
        self.define_results(
            ss.Result('prevalence',     dtype=float, scale=False, label='Prevalence'),
            ss.Result('new_infections', dtype=int,   scale=True,  label='New Infections'),
            ss.Result('cum_infections', dtype=int,   scale=True,  label='Cumulative Infections'),
            ss.Result('new_susceptible', dtype=int,  scale=True,  label='New Susceptible'),
            ss.Result('new_prepatent',  dtype=int,   scale=True,  label='New Prepatent'),
            ss.Result('new_acute',      dtype=int,   scale=True,  label='New Acute'),
            ss.Result('cum_acute',      dtype=int,   scale=True,  label='Cumulative Acute'),
            ss.Result('new_subclinical', dtype=int,  scale=True,  label='New Subclinical'),
            ss.Result('new_chronic',    dtype=int,   scale=True,  label='New Chronic'),
            ss.Result('new_recovered',  dtype=int,   scale=True,  label='New Recovered'),
            ss.Result('new_deaths',     dtype=int,   scale=True,  label='New Dead'),
            ss.Result('cum_deaths',     dtype=int,   scale=True,  label='Cumulative Dead'),
        )
        return

    @property
    def infectious(self):
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    def prepare_partial_prep_funs(self):
        """
        Prepare partial functions for prepatent durations, dependent on CFU doses.
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        meanfun = partial(self.pars.prep_dur_fun,
                          l1=pdpars["mean_dur"]["lo"],
                          l2=pdpars["mean_dur"]["me"],
                          l3=pdpars["mean_dur"]["hi"],
                          x_12=th1, x_23=th2)
        stdfun = partial(self.pars.prep_dur_fun,
                         l1=pdpars["std_dur"]["lo"],
                         l2=pdpars["std_dur"]["me"],
                         l3=pdpars["std_dur"]["hi"],
                         x_12=th1, x_23=th2)
        return meanfun, stdfun

    def make_susceptible(self):
        """
        Mechanism to move unexposed->susceptible based on an age-based or user-supplied function.
        By default, everyone moves from unexposed to susceptible instantly.
        If a custom function is defined in the parameters (p_unexp2sus), it is used instead.
        """
        never_exposed = self.unexposed.uids
        prob_sus = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = prob_sus
        self.unexposed[never_exposed] = ~prob_sus
        self.ti_susceptible[never_exposed] = self.ti
        return

    def update_death(self, uids):
        """ Reset states upon death """
        for state in [
            "susceptible", "infected", "prepatent", "acute", "subclinical",
            "chronic", "recovered", "unexposed"
        ]:
            self.statesdict[state][uids] = False
            st_time = f"ti_{state}"
            if st_time in self.statesdict:
                self.statesdict[st_time][uids] = np.nan
        return

    def update_pre(self):
        """
        Update the disease progression before new infections are calculated.
        This includes people moving from unexposed->susceptible, transitions,
        etc., but does not handle new infections from contact or the environment.
        """
        # Move never-exposed to susceptible
        self.make_susceptible()

        # Progress disease states
        self.progress_to_diseased(self.ti)
        self.progress_to_chronic(self.ti)
        self.progress_to_recovered(self.ti)
        self.progress_to_susceptible(self.ti)
        self.progress_to_dead(self.ti)
        return

    def progress_to_prepatent(self, ti):
        """
        Setup for newly infected who enter the 'prepatent' stage.
        """
        # We do not look up here for which individuals are susceptible at the
        # time of infection. We only do the final assignment to prepatent.
        # The actual logic to figure out who is newly infected is in set_prognoses().
        new_pre = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[new_pre] = True
        self.susceptible[new_pre] = False
        self.unexposed[new_pre] = False
        self.infected[new_pre] = True
        self.infected_ever[new_pre] = True
        self.n_infections[new_pre] = self.n_infections[new_pre] + 1.0
        self.infectiousness[new_pre] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        Move from prepatent to acute or subclinical
        """
        # prepatent -> acute
        pre2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[pre2acute] = True
        self.prepatent[pre2acute] = False
        self.infectiousness[pre2acute] = self.pars.tai

        # prepatent -> subclinical
        pre2subc = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[pre2subc] = True
        self.prepatent[pre2subc] = False
        self.infectiousness[pre2subc] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        Move from acute or subclinical to chronic
        """
        # acute->chronic
        acu2chr = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chr] = True
        self.acute[acu2chr] = False
        self.infectiousness[acu2chr] = self.pars.tai * self.pars.tcri

        # subclinical->chronic
        sbc2chr = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sbc2chr] = True
        self.subclinical[sbc2chr] = False
        self.infectiousness[sbc2chr] = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self, ti):
        """
        For those scheduled to die of disease (ti_dead <= ti), request death
        from the sim.
        """
        dead = (self.ti_dead <= ti).uids
        if len(dead):
            self.sim.people.request_death(dead)
        return

    def progress_to_recovered(self, ti):
        """
        Move from acute/subclinical to recovered
        """
        # acute->recovered
        ac2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[ac2rec] = True
        self.acute[ac2rec] = False
        self.infected[ac2rec] = False
        self.infectiousness[ac2rec] = 0.0

        # subclinical->recovered
        sb2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sb2rec] = True
        self.subclinical[sb2rec] = False
        self.infected[sb2rec] = False
        self.infectiousness[sb2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        """
        After recovered, eventually become susceptible again
        """
        to_sus = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[to_sus] = True
        self.recovered[to_sus] = False
        self.update_immunity(to_sus)
        return

    def make_new_cases(self):
        """
        Perform transmission to create new cases from different routes
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Transmission from contact-based interactions on networks.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        # Weighted by rel_trans for sources, and by rel_sus for targets
        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap[nkey]
            edges = net.edges

            # Only do forward direction for Typhoid, but can be extended as needed
            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # Probability agent i has a 'contact exposure event' for dt
                # exposure2contact_rate is from EMOD-based logic
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) \
                                   * rel_trans[src] \
                                   * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

                # Probability of infection depends on host rel_sus and susceptibility
                new_infections_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_infections_bool])
                sources.append(src[new_infections_bool])
                networks.append(np.full(new_infections_bool.sum(), ss_int_, fill_value=i))

        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources = np.empty(0, dtype=int)
            networks = np.empty(0, dtype=int)

        if len(new_cases):
            # Contact route => dose is "high" to ensure the high prepatent distribution
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi * 1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Environmental route: environment -> people. Also handle shedding from
        infected people -> environment.
        """
        if not self.pars.has_environment:
            return []
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        environment = self.sim.demographics['environmentalpool']
        env_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Distribute exposures among susceptible agents
        susc_uids = (self.susceptible * self.rel_sus).uids  # Weighted by rel_sus
        if len(susc_uids):
            # number of exposures
            self.exposure_amount[susc_uids] = ((environment.pars.transmission.env2ppl_exposure_rate.rvs(len(susc_uids))) / tyd.day2year) * dt
            self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

            # cfu dose per single exposure
            exposure_volume = 1.0 / float(n_agents)
            self.cfu_dose_per_exposure[susc_uids] = environment.sv.cfu_conc[self.ti - 1] * exposure_volume * env_pars.rel_trans

            # Probability of infection
            got_infected = trans_pars.env2ppl_p_inf(susc_uids)
            new_cases = susc_uids[got_infected]
        else:
            new_cases = np.array([])

        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding from infectious to environment
        # effective_shedding is how many CFUs are added to environment
        eff_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        total_shed_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_cfu_in_env = environment.sv.cfu_conc[self.ti] * environment.pars.volume
        new_cfu = current_cfu_in_env + (total_shed_cfu * eff_shedding)
        environment.sv.cfu_conc[self.ti] = new_cfu / environment.pars.volume
        environment.sv.cfu_conc_buffer[(self.ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[self.ti]
        return new_cases

    def set_prognoses(self, uids, source_uids=None):
        """
        Define how infected individuals progress through different states:
        prepatent->(acute or subclinical)->(chronic or recovery or dead)
        """
        p = self.pars
        ti = self.ti
        # Mark them as prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Decide who is acute vs subclinical
        acu, scl = p.p_acute.filter(uids, both=True)
        self.ti_acute[acu] = ti + dur_pre[np.isin(uids, acu)]
        self.ti_subclinical[scl] = ti + dur_pre[np.isin(uids, scl)]

        # For acute: time to seek treatment
        dur_wait = self.get_wait_duration(acu)
        self.ti_seek_trtmnt[acu] = self.ti_acute[acu] + dur_wait

        # If become chronic from acute
        acu2chro = self.will_become_chronic_carrier(acu)
        scl2chro = self.will_become_chronic_carrier(scl)

        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + dur_scl

        # Chronic carriers who eventually recover
        cchro = acu2chro[p.p_rec.rvs(acu2chro)].concat(scl2chro[p.p_rec.rvs(scl2chro)])
        dur_chr = self.get_chronic_duration(cchro)
        self.ti_recovered[cchro] = self.ti_chronic[cchro] + dur_chr

        # For those who do not become chronic, either recover or die
        can_die_acu = np.setdiff1d(acu, acu2chro)
        will_die = p.p_death.rvs(can_die_acu)
        acu2rec = can_die_acu[~will_die]

        scl2rec = np.setdiff1d(scl, scl2chro)
        will_recover = acu2rec.concat(scl2rec).concat(cchro)

        # times they get fully recovered
        dur_acu2 = self.get_acute_duration_by_age(acu2rec)
        self.ti_recovered[acu2rec] = self.ti_acute[acu2rec] + dur_acu2
        dur_scl2 = self.get_subclinical_duration_by_age(scl2rec)
        self.ti_recovered[scl2rec] = self.ti_subclinical[scl2rec] + dur_scl2

        # Time of death
        dead_uids = can_die_acu[will_die]
        if dead_uids.size:
            dur_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_dead

        # If eventually recovered, define how long they remain "recovered"
        dur_rec = self.get_recovered_duration(will_recover)
        self.ti_susceptible[will_recover] = self.ti_recovered[will_recover] + dur_rec
        return

    def will_become_chronic_carrier(self, uids):
        """
        Determine who will become a chronic carrier
        """
        return self.pars.d_chro.filter(uids)

    # Duration methods
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        durp = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        durp = durp * tyd.day2year
        return sc.randround(durp / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur = dur * tyd.day2year
        return sc.randround(dur / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur = dur * tyd.day2year
        return sc.randround(dur / dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur = dur * tyd.day2year
        return sc.randround(dur / dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_rec_dist.rvs(uids)
        dur = dur * tyd.day2year
        return sc.randround(dur / dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        dur = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur = dur * tyd.day2year
        return sc.randround(dur / dt)

    # Probability-of-infection (dose-response) methods
    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Default age-dependent probability from Gauld et al 2018
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        dt      = sim.dt

        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - dt, sat_age, slope)
        if sim.t.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1)/ (1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Everyone transitions from unexposed to susceptible with prob=1
        """
        return np.ones(len(uids))

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Use age- and sex-specific gallstone prevalence
        """
        p_cpg = module.pars.p_cpg
        p_gall = module.pars.p_gall
        age_bins = tyu.digitize_ages_1yr(sim.people.age[uids])
        # female=1, male=0
        out = p_cpg * p_gall[age_bins, sim.people.female[uids].astype(int)]
        return np.array(out)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simple fallback if gallstone-based data not used
        """
        return np.full(len(uids), module.pars.p_cpg)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-based mean for the lognormal_ex distribution
        """
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        out = np.ones(len(uids))
        younger = sim.people.age[uids] < th
        older   = sim.people.age[uids] >= th
        out[younger] = module.pars.inf_dur_mean_le
        out[older]   = module.pars.inf_dur_mean_geq
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-based stdev for the lognormal_ex distribution
        """
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        out = np.zeros(len(uids))
        younger = sim.people.age[uids] < th
        older   = sim.people.age[uids] >= th
        out[younger] = module.pars.inf_dur_std_le
        out[older]   = module.pars.inf_dur_std_geq
        return out

    def update_immunity(self, uids):
        """
        Simple immunity update: repeated infections -> decreased susceptibility
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-response curve -> probability of infection from environment route
        """
        num = (2.0 ** (1.0/self.pars.drc_alpha) - 1.0)/self.pars.drc_n50
        p_resp = 1.0 - (1.0 + cfu_dose * num) ** (-self.pars.drc_alpha)
        return p_resp

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Evaluate probability of infection for environment route
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp)**module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Evaluate probability of infection for contact route
        """
        return np.array(module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids])

    def update_results(self):
        """
        Populate module results each timestep
        """
        super().update_results()

        res = self.results
        ti = self.ti
        n_alive = np.count_nonzero(self.sim.people.alive)

        # Prevalence
        res.prevalence[ti] = res.n_infected[ti] / float(n_alive) if n_alive else 0.0

        # Record new infections, including those at ti=0
        newly_infected = (self.ti_prepatent == ti).sum()
        newly_infected += self.n_initial_cases if (ti == 0 and self.n_initial_cases is not None) else 0
        res.new_infections[ti] = newly_infected
        res.cum_infections[ti] = np.sum(res.new_infections[:ti+1])

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]   = np.count_nonzero(self.ti_prepatent   == ti)
        res.new_acute[ti]       = np.count_nonzero(self.ti_acute       == ti)
        res.cum_acute[ti]       = np.sum(res.new_acute[:ti+1])

        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]     = np.count_nonzero(self.ti_chronic     == ti)
        res.new_recovered[ti]   = np.count_nonzero(self.ti_recovered   == ti)
        res.new_deaths[ti]      = np.count_nonzero(self.ti_dead        == ti)
        res.cum_deaths[ti]      = np.sum(res.new_deaths[:ti+1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Alternative function: age-based transitions from unexposed to susceptible
    at discrete ages: 6 months, 3 years, 6 years, etc.
    """
    p_sus = np.zeros(len(uids))
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # Check who just crossed these ages
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_3y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Helper to detect who just crossed a threshold age.
    """
    prev_age = sim.people.age - sim.dt
    curr_age = sim.people.age
    return (prev_age < age_anniversary) & (curr_age >= age_anniversary)


def _detect_birthday(sim):
    """
    Example function to detect birthdays.
    """
    prev_int_age = sim.people.age - sim.dt
    curr_int_age = sim.people.age
    had_bday = (curr_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Create a function that maps ages to parameter values, based on bins.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
