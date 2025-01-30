Below is a refactored version of the typhoid model code that aligns with recent updates in the starsim library, such as using self.ti and self.t.dt in place of sim.ti and sim.dt, and using self.define_states() instead of self.add_states(). The styling, structure, and functionality are otherwise the same as before. Please ensure you have the latest version of starsim and typhoidsim installed for full compatibility.

--------------------------------------------------------------------------------
# Refactored code begins here
--------------------------------------------------------------------------------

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

__all__ = [
    "Typhoid",
    "unexp2sus_childhood_prob_function_gauld2018",
]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        self.default_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,  # Age after which 100% of people are susceptible
            unexp2sus_slope=1.0,            # Slope of function controlling the proportion that transitions by age

            # Prepatent stage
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

            # Disease states
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066,
                                             stdev=0.5430),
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
            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,     # decrease in susceptibility per successive infection
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Transmission
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),
            ),

            # Typhoid does not truly use "beta", but networks expect it:
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Partially evaluate prepatent duration distribution
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity waning
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins, dtype=float)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur, dtype=float)
        self.pars.immunity_decay    = np.array(self.pars.immunity_decay, dtype=float)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / typhoidsim.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_decay / typhoidsim.days_per_year
        )
        self.imm_peak        = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_max_acq_response
        )

        # Define states -- changed from add_states(...) to define_states(...)
        self.define_states(
            ss.BoolArr("susceptible",  default=False, label="Susceptible"),
            ss.BoolArr("infected",     default=False, label="Infectious"),
            ss.BoolArr("unexposed",    default=True,  label="Unexposed"),
            ss.BoolArr("prepatent",    default=False, label="Prepatent"),
            ss.BoolArr("acute",        default=False, label="Acute"),
            ss.BoolArr("subclinical",  default=False, label="Subclinical"),
            ss.BoolArr("chronic",      default=False, label="Chronic"),
            ss.BoolArr("recovered",    default=False, label="Recovered"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            ss.FloatArr("n_exposures",      default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount",  default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single environmental dose (CFU)"),
            ss.FloatArr("cfu_dose",         default=0.0, label="Exposure CFUs"),
            ss.FloatArr("infectiousness",   default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections",     default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility",   default=1.0, label="Susceptibility"),
            ss.FloatArr("immunity_acquired", default=0.0,label="Acquired Immunity"),
            ss.FloatArr("p_resp",          default=0.0, label="Prob. of immune response"),
            ss.FloatArr("p_infc",          default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route",         default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin",     default=0.0, label="Origin of infection"),

            ss.FloatArr("rel_sus",   default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            ss.FloatArr("ti_infected",    label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Time became susceptible"),
            ss.FloatArr("ti_prepatent",   label="Time prepatent started"),
            ss.FloatArr("ti_subclinical", label="Time subclinical started"),
            ss.FloatArr("ti_acute",       label="Time acute started"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic",     label="Time chronic started"),
            ss.FloatArr("ti_recovered",   label="Time recovered"),
            ss.FloatArr("ti_dead",        label="Time of death"),
        )

        # Define RNG
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """ Called prior to sim run """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Provide a minimal beta if needed, since Typhoid does not truly
        use a typical contact-based beta in the same sense as e.g. an SIR model.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:

            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; keys are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Force an effective no-op
                self.pars.beta = 1.0 / self.t.dt

            if sc.isnumber(self.pars.beta):
                b = self.pars.beta
                self.pars.beta = sc.objdict({k: [b, b] for k in networks.keys()})

            elif isinstance(self.pars.beta, dict):
                for k, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[k] = [val, val]
        return

    def validate_environment(self):
        """Check if there's an environment module among demographics"""
        key_env = "environmentalpool"
        if len(self.sim.demographics):
            if key_env in self.sim.demographics.keys():
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
        return

    def init_post(self):
        """
        After sim is fully set up, define initial states for each agent
        """
        # By default, all new agents are unexposed. We'll move them to susceptible if needed.
        super().init_post()

        self.make_susceptible()  # Possibly age-based transitions

        # If there's an init_prev, set some agents to infected
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return

        susceptible_uids = (self.susceptible).uids
        initial_cases = self.pars.init_prev.filter(susceptible_uids)
        if len(initial_cases):
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.ti)
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0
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

    def init_results(self):
        """
        Add results to store
        """
        super().init_results()
        npts = self.t.npts  # changed from self.sim.npts
        self.results.define_results(
            ss.Result(name="prevalence",     module=self.name, shape=npts, dtype=float, scale=False, label="Prevalence"),
            ss.Result(name="new_infections", module=self.name, shape=npts, dtype=int,   scale=True,  label="New Infections"),
            ss.Result(name="cum_infections", module=self.name, shape=npts, dtype=int,   scale=True,  label="Cumulative Infections"),
            ss.Result(name="new_susceptible",module=self.name, shape=npts, dtype=int,   scale=True,  label="New Susceptible"),
            ss.Result(name="new_prepatent",  module=self.name, shape=npts, dtype=int,   scale=True,  label="New Prepatent"),
            ss.Result(name="new_acute",      module=self.name, shape=npts, dtype=int,   scale=True,  label="New Acute"),
            ss.Result(name="cum_acute",      module=self.name, shape=npts, dtype=int,   scale=True,  label="Cumulative Acute"),
            ss.Result(name="new_subclinical",module=self.name, shape=npts, dtype=int,   scale=True,  label="New Subclinical"),
            ss.Result(name="new_chronic",    module=self.name, shape=npts, dtype=int,   scale=True,  label="New Chronic"),
            ss.Result(name="new_recovered",  module=self.name, shape=npts, dtype=int,   scale=True,  label="New Recovered"),
            ss.Result(name="new_deaths",     module=self.name, shape=npts, dtype=int,   scale=True,  label="New Dead"),
            ss.Result(name="cum_deaths",     module=self.name, shape=npts, dtype=int,   scale=True,  label="Cumulative Dead"),
        )
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate function that returns mean and std for the prepatent
        distribution. Used by the lognorm_ex distribution.
        """
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        mean_fun = partial(self.pars.prep_dur_fun,
                           l1=pdpars["mean_dur"]["lo"],
                           l2=pdpars["mean_dur"]["me"],
                           l3=pdpars["mean_dur"]["hi"],
                           x_12=th1, x_23=th2)
        std_fun  = partial(self.pars.prep_dur_fun,
                           l1=pdpars["std_dur"]["lo"],
                           l2=pdpars["std_dur"]["me"],
                           l3=pdpars["std_dur"]["hi"],
                           x_12=th1, x_23=th2)
        return mean_fun, std_fun

    def make_susceptible(self):
        """
        Our model: all individuals start unexposed and either remain in that
        class or move into susceptible. Possibly age-based or user-defined logic.
        """
        never_exposed = (self.unexposed).uids
        became_sus = self.pars.p_unexp2sus.rvs(never_exposed)
        self.susceptible[never_exposed] = became_sus
        self.unexposed[never_exposed]   = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.ti
        return

    def update_death(self, uids):
        """ Reset states for dead agents """
        for st in [
            "susceptible", "infected", "prepatent", "acute", "subclinical",
            "chronic", "recovered",
        ]:
            self.statesdict[st][uids] = False
            self.statesdict[f"ti_{st}"][uids] = np.nan
        self.unexposed[uids] = False
        return

    def update_pre(self):
        """
        This method is called before new infections are determined (like
        "step_state" in the library). 
        """
        # Move newly unexposed -> susceptible as needed
        self.make_susceptible()

        # Disease flow transitions
        self.progress_to_diseased(self.ti)
        self.progress_to_chronic(self.ti)
        self.progress_to_recovered(self.ti)
        self.progress_to_susceptible(self.ti)
        self.progress_to_dead(self.ti)
        return

    def progress_to_prepatent(self, ti):
        new_prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[new_prep]    = True
        self.susceptible[new_prep]  = False
        self.unexposed[new_prep]    = False
        self.infected[new_prep]     = True
        self.infected_ever[new_prep] = True
        self.n_infections[new_prep] += 1.0
        self.infectiousness[new_prep] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        pre2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[pre2acu]       = True
        self.prepatent[pre2acu]   = False
        self.infectiousness[pre2acu] = self.pars.tai

        pre2sub = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[pre2sub]    = True
        self.prepatent[pre2sub]      = False
        self.infectiousness[pre2sub] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        # from acute
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro]    = True
        self.acute[acu2chro]      = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # from subclinical
        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro]    = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tsri

    def progress_to_dead(self, ti):
        # Agents who are scheduled to die at this step
        deceased = (self.ti_dead <= ti).uids
        if len(deceased):
            self.sim.people.request_death(deceased)
        return

    def progress_to_recovered(self, ti):
        # acute -> recovered
        a2r = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[a2r]      = True
        self.acute[a2r]          = False
        self.infected[a2r]       = False
        self.infectiousness[a2r] = 0.0

        # subclinical -> recovered
        sc2r = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sc2r]      = True
        self.subclinical[sc2r]    = False
        self.infected[sc2r]       = False
        self.infectiousness[sc2r] = 0.0

    def progress_to_susceptible(self, ti):
        # People who have finished recovering
        rec2sus = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2sus] = True
        self.recovered[rec2sus]   = False
        self.update_immunity(rec2sus)

    def set_prognoses(self, uids, source_uids=None):
        """
        For newly infected agents, set the times they'll transition between states.
        This includes prepatent->(acute/subclinical), subclinical->chronic, acute->chronic, etc.
        """
        p = self.pars
        ti = self.ti

        # Prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Which ones become acute vs subclinical
        a_scl = p.p_acute.filter(uids, both=True)
        a_u, s_u = a_scl  # acute_uids, subcl_uids
        self.ti_acute[a_u]       = ti + dur_pre[np.isin(uids, a_u)]
        self.ti_subclinical[s_u] = ti + dur_pre[np.isin(uids, s_u)]

        # Wait to treat acute
        dur_wait = self.get_wait_duration(a_u)
        self.ti_seek_trtmnt[a_u] = self.ti_acute[a_u] + dur_wait

        # Who will become chronic from acute/subclinical
        a_ch = self.will_become_chronic_carrier(a_u)
        s_ch = self.will_become_chronic_carrier(s_u)

        dur_a = self.get_acute_duration_by_age(a_ch)
        self.ti_chronic[a_ch] = self.ti_acute[a_ch] + dur_a
        dur_s = self.get_subclinical_duration_by_age(s_ch)
        self.ti_chronic[s_ch] = self.ti_subclinical[s_ch] + dur_s

        # Recovery from chronic
        chro_recs = a_ch[p.p_rec.rvs(a_ch)].concat(
                     s_ch[p.p_rec.rvs(s_ch)]
                    )
        dur_c = self.get_chronic_duration(chro_recs)
        self.ti_recovered[chro_recs] = self.ti_chronic[chro_recs] + dur_c

        # Agents who do NOT become chronic
        can_die_a = np.setdiff1d(a_u, a_ch)
        will_die = p.p_death.rvs(can_die_a)
        a_recovered = can_die_a[~will_die]

        # subcl -> recover if not going chronic
        s_recovered = np.setdiff1d(s_u, s_ch)

        # times of recovery
        dur_a2 = self.get_acute_duration_by_age(a_recovered)
        dur_s2 = self.get_subclinical_duration_by_age(s_recovered)
        self.ti_recovered[a_recovered] = self.ti_acute[a_recovered] + dur_a2
        self.ti_recovered[s_recovered] = self.ti_subclinical[s_recovered] + dur_s2

        # time of death
        dead_uids = can_die_a[will_die]
        if dead_uids.size:
            dur_d = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_d

        # Re-susceptibility
        rec_uids = a_recovered.concat(s_recovered).concat(chro_recs)
        dur_r = self.get_recovered_duration(rec_uids)
        self.ti_susceptible[rec_uids] = self.ti_recovered[rec_uids] + dur_r
        return

    def will_become_chronic_carrier(self, uids):
        return self.pars.d_chro.filter(uids)

    def make_new_cases(self):
        """ Multi-route update for new infections. """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """ Transmission via contact networks. """
        new_cases, sources, nets = [], [], []
        betamap = self._check_betas()
        dt = self.t.dt

        # Rel. transmissibility
        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            bvals = betamap[nkey]
            edges = net.edges
            p1p2b0 = [edges.p1, edges.p2, bvals[0]]
            for src, trg, _ in [p1p2b0]:
                # Probability of response
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

                # Probability of infection
                new_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_bool])
                sources.append(src[new_bool])
                nets.append(np.full(np.count_nonzero(new_bool), ss_int_, fill_value=i))

        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            nets = np.concatenate(nets)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources   = np.empty(0, dtype=int)
            nets      = np.empty(0, dtype=int)

        if len(new_cases):
            # Force high-dose prepatent for contact-based infection
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi * 1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, nets

    def make_new_cases_environmental(self):
        """ Transmission via environment if an environmental module is present. """
        if not self.pars.has_environment:
            return []
        ti = self.ti
        dt = self.t.dt
        people = self.sim.people
        living = people.alive.count()
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Expose susceptible agents to environment
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        suids = susc.uids

        # Each agent's n_exposures
        self.exposure_amount[suids] = (environment.pars.transmission.env2ppl_exposure_rate.rvs(len(suids)) / tyd.day2year) * dt
        self.n_exposures[suids] = self.exposure_amount[suids] / environment.pars.volume

        # cfu per exposure
        vol_ex = 1.0 / living
        self.cfu_dose_per_exposure[suids] = environment.sv.cfu_conc[ti - 1] * vol_ex * env_trans_pars.rel_trans

        # Probability of infection
        got_infected = trans_pars.env2ppl_p_inf(suids)
        new_cases = suids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding
        eff_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        total_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        curr_level = environment.sv.cfu_conc[ti] * environment.pars.volume + total_cfu * eff_shedding
        environment.sv.cfu_conc[ti] = curr_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environmental route
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp) ** module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from direct contact
        """
        return module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]

    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.t.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids)
        dur_prep = dur_prep * tyd.day2year
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.t.dt
        dur_acu = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu = dur_acu * tyd.day2year
        return sc.randround(dur_acu / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.t.dt
        dur_scl = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        dt = self.t.dt
        dur_wait = self.pars.dur_wait2treatment.rvs(uids)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        dt = self.t.dt
        dur_rec = self.pars.dur_rec_dist.rvs(uids)
        dur_rec = dur_rec * tyd.day2year
        return sc.randround(dur_rec / dt)

    def get_chronic_duration(self, uids):
        dt = self.t.dt
        dur_chro = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro = dur_chro * tyd.day2year
        return sc.randround(dur_chro / dt)

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        if uids is None:
            return []
        else:
            return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        if uids is None:
            return []
        else:
            return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        p = module.pars
        idx = tyu.digitize_ages_1yr(sim.people.age[uids])
        return p.p_cpg * p.p_gall[idx, sim.people.female[uids].astype(int)]

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        dt      = module.t.dt
        if len(uids) == 0:
            return np.array([], dtype=float)
        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - dt, sat_age, slope)
        if module.ti == 0:
            return p2
        else:
            return (p2 - p1) / (1.0 - p1 + 1e-12)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        if uids is None:
            return np.array([])
        p = module.pars
        th = p.inf_dur_th_age
        out = np.ones(len(uids))
        out[sim.people.age[uids] < th]  = p.inf_dur_mean_le
        out[sim.people.age[uids] >= th] = p.inf_dur_mean_geq
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        if uids is None:
            return np.array([])
        p = module.pars
        th = p.inf_dur_th_age
        out = np.zeros(len(uids))
        out[sim.people.age[uids] < th]  = p.inf_dur_std_le
        out[sim.people.age[uids] >= th] = p.inf_dur_std_geq
        return out

    def update_immunity(self, uids):
        # Simple approach: each new infection multiplies susceptibility by (1 - tppi)
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-response
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        val = 1.0 - (1.0 + cfu_dose*((2.0**(1.0/alpha) -1.0)/n50))**(-alpha)
        return val

    def update_results(self):
        super().update_results()
        res = self.results
        ti  = self.ti
        num_alive = self.sim.people.alive.count()
        # Basic results
        res["prevalence"][ti] = res["n_infected"][ti] / num_alive if num_alive > 0 else 0.0
        # Make sure we add initial infections at t=0
        offset_ic = self.n_initial_cases if (ti == 0 and self.n_initial_cases) else 0
        res["new_infections"][ti] = np.count_nonzero(self.ti_prepatent == ti) + offset_ic
        res["cum_infections"][ti] = np.sum(res["new_infections"][:ti+1])
        res["new_susceptible"][ti] = np.count_nonzero(self.ti_susceptible == ti)
        res["new_prepatent"][ti]   = np.count_nonzero(self.ti_prepatent == ti)
        res["new_acute"][ti]       = np.count_nonzero(self.ti_acute == ti)
        res["cum_acute"][ti]       = np.sum(res["new_acute"][:ti+1])
        res["new_subclinical"][ti] = np.count_nonzero(self.ti_subclinical == ti)
        res["new_chronic"][ti]     = np.count_nonzero(self.ti_chronic == ti)
        res["new_recovered"][ti]   = np.count_nonzero(self.ti_recovered == ti)
        res["new_deaths"][ti]      = np.count_nonzero(self.ti_dead == ti)
        res["cum_deaths"][ti]      = np.sum(res["new_deaths"][:ti+1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible. At specific ages (6 months, 3 years, 6 years),
    a fraction of the unexposed become susceptible.
    """
    p_sus = np.zeros(len(uids), dtype=float)

    # ages in years
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # detect who crosses age boundaries
    c_6m = _detect_age_anniversary(sim, _6m)
    c_3y = _detect_age_anniversary(sim, _3y)
    c_6y = _detect_age_anniversary(sim, _6y)

    p_sus[c_6m] = module.pars.p_unexp2sus_6m(uids[c_6m]).astype(float)
    p_sus[c_3y] = module.pars.p_unexp2sus_3y(uids[c_3y]).astype(float)
    p_sus[c_6y] = module.pars.p_unexp2sus_3y(uids[c_6y]).astype(float)

    return p_sus


def _detect_age_anniversary(sim, boundary):
    """
    Return a bool mask of agents who have just crossed a given boundary in age
    during this timestep.
    """
    dt = sim.t.dt
    curr_age = sim.people.age
    prev_age = curr_age - dt
    crossed = ((prev_age < boundary) & (curr_age >= boundary))
    return crossed


def _detect_birthday(sim):
    """
    Detect standard birthday boundary crossing. For dt<=1.
    """
    dt = sim.t.dt
    curr_age = sim.people.age
    prev_age = curr_age - dt
    # integer ages
    return ((curr_age.astype(int) - prev_age.astype(int)) == 1)


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Generates a function that maps a given age to a parameter value
    depending on the age-bin.
    """
    def age_stratified_parameter(age):
        idx = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[idx]
    return age_stratified_parameter

--------------------------------------------------------------------------------
# Refactored code ends here
--------------------------------------------------------------------------------

Notes on changes:
• Replaced sim.ti with self.ti and sim.dt with self.t.dt to match new starsim default.  
• Replaced self.sim.npts with self.t.npts in init_results().  
• Changed add_states(...) → define_states(...), matching updated starsim usage.  
• Used self.ti throughout for consistency in disease transitions and results updates.  
• Retained all model logic, data references, and code structure from the original.  
• The code now calls super().init_pre(sim) and super().init_post() at the appropriate times,  
  aligning with the updated starsim approach for module initialization.  

Continue to use the usual typhoidsim imports, calling function references as needed,  
and ensure that you have all relevant dataset files and starsim up to date for this  
model to run correctly.