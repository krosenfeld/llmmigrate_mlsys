Below is a refactored version of your Typhoid model code. The primary changes are to reference standard Starsim module properties for time ("self.ti", "self.dt") and for the population ("self.people"), while otherwise preserving the original code’s structure, style, and functionality.

--------------------------------------------------------------------------------
# Refactored Typhoid Model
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
        super().__init__(*args, **kwargs)

        self.default_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Default mechanism to move agents from never exposed/completely immune to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters
            immunity_age_bins       = [0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur      = [940.4, 240.9, 0.0, 0.0],
            immunity_decay          = [505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response = [1.0, 1.0, 1.0, 1.0],

            # Infected/Diseased stage
            p_acute        = ss.bernoulli(p=0.16),
            inf_dur_th_age = 30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le =0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq =0.788,
            dur_inf_dist   = ss.lognorm_ex(mean=self.inf_dur_mean, stdev=self.inf_dur_std),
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

            # Within-host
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
                p_route=ss.uniform()
            ),

            # This disease does not actually use "beta", but the library requires it exist.
            # We set it to None initially and fix it in validate_beta().
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Parametrisation of prepatent duration distribution
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity with respect to age
        self.pars.immunity_age_bins       = np.array(self.pars.immunity_age_bins, dtype=float)
        self.pars.immunity_fixed_dur      = np.array(self.pars.immunity_fixed_dur, dtype=float)
        self.pars.immunity_decay          = np.array(self.pars.immunity_decay,   dtype=float)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response, dtype=float)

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

        # Boolean states
        self.add_states(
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
            ss.FloatArr("cfu_dose_per_exposure", 0.0,    label="Single environmental exposure (CFUs)"),
            ss.FloatArr("cfu_dose",         default=0.0, label="Exposure CFUs"),
            ss.FloatArr("infectiousness",   default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections",     default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility",   default=1.0, label="Susceptibility"),
            ss.FloatArr("immunity_acquired",default=0.0, label="Acquired Immunity Level"),

            ss.FloatArr("p_resp",   default=0.0, label="Probability of response"),
            ss.FloatArr("p_infc",   default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route",  default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin",        label="Origin of infection"),
            ss.FloatArr("rel_sus",   default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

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

        # Define RNGs
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """Initialise objects; called by the framework before the sim run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform parameter validation for "beta" (required by Starsim network code).
        For Typhoid, we do not use "beta" in the classical sense, so we set it
        to 1/dt if it is None to effectively yield an overall factor of 1.0 per timestep.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            # For Typhoid, we override with 1/dt so that net.beta_per_dt(...) == 1.0
            if self.pars.beta is None:
                self.pars.beta = 1.0 / self.dt

            # If beta is a scalar, make it bidirectional
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]
        return

    def validate_environment(self):
        """
        Detect whether an environmental module is present in sim.demographics
        """
        demo_mods = self.sim.demographics
        key = "environmentalpool"
        if demo_mods and len(demo_mods):
            try:
                if key in demo_mods.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{key} module not found – no environmental transmission."
                ss.warn(msg)
        return

    def init_post(self):
        """
        Set initial states after the sim is created and modules are linked,
        but before the sim starts stepping.
        """
        super().init_post()
        self.make_susceptible()

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.ti)
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0
        return

    def prepare_partial_prep_funs(self):
        """
        Prepare partially evaluated prepatent duration functions for mean & std
        by CFU dose.
        """
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars
        return (
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["mean_dur"]["lo"],
                l2=pdpars["mean_dur"]["me"],
                l3=pdpars["mean_dur"]["hi"],
                x_12=th1,
                x_23=th2,
            ),
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1,
                x_23=th2,
            )
        )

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
        """Create the Results objects"""
        super().init_results()
        npts = self.t.npts  # updated for new library
        self.results += [
            ss.Result(self.name, "prevalence",        shape=npts, dtype=float, scale=False, label="Prevalence"),
            ss.Result(self.name, "new_infections",    shape=npts, dtype=int,   scale=True,  label="New Infections"),
            ss.Result(self.name, "cum_infections",    shape=npts, dtype=int,   scale=True,  label="Cumulative Infections"),
            ss.Result(self.name, "new_susceptible",   shape=npts, dtype=int,   scale=True,  label="New Susceptible"),
            ss.Result(self.name, "new_prepatent",     shape=npts, dtype=int,   scale=True,  label="New Prepatent"),
            ss.Result(self.name, "new_acute",         shape=npts, dtype=int,   scale=True,  label="New Acute"),
            ss.Result(self.name, "cum_acute",         shape=npts, dtype=int,   scale=True,  label="Cumulative Acute"),
            ss.Result(self.name, "new_subclinical",   shape=npts, dtype=int,   scale=True,  label="New Subclinical"),
            ss.Result(self.name, "new_chronic",       shape=npts, dtype=int,   scale=True,  label="New Chronic"),
            ss.Result(self.name, "new_recovered",     shape=npts, dtype=int,   scale=True,  label="New Recovered"),
            ss.Result(self.name, "new_deaths",        shape=npts, dtype=int,   scale=True,  label="New Dead"),
            ss.Result(self.name, "cum_deaths",        shape=npts, dtype=int,   scale=True,  label="Cumulative Dead"),
        ]
        return

    # Simple helper to ensure we have a dict of betas for each network, if needed
    def _check_betas(self):
        """ Check that there's a network for each beta key """
        if isinstance(self.pars.beta, dict):
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}

        betapars = self.pars.beta
        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:
            for bkey in betapars.keys():
                orig_bkey = bkey
                if bkey in netkeys:
                    betamap[bkey] = betapars[orig_bkey]
                else:
                    if 'net' not in bkey:
                        bkey += 'net'
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = f'No network for beta parameter "{orig_bkey}"; your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    def make_susceptible(self):
        """
        By default, everyone is born into an "unexposed" state, then transitions
        to "susceptible" depending on p_unexp2sus.
        """
        never_exposed = self.unexposed.uids
        # Decide who moves from unexposed to susceptible
        move = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[move] = True
        self.unexposed[move]   = False
        self.ti_susceptible[move] = self.ti
        return

    def update_death(self, uids):
        """
        Reset states for those who die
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
        Update disease progression prior to transmission in each time step.
        """
        ti = self.ti

        # Possibly move from unexposed->susceptible
        self.make_susceptible()

        # Now proceed with states
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def progress_to_prepatent(self, now_ti):
        """
        Mark newly infected as prepatent
        """
        # Those who are newly infected at time=now_ti
        idx = (self.prepatent & (self.ti_prepatent == now_ti)).uids
        self.prepatent[idx] = True
        self.susceptible[idx] = False
        self.unexposed[idx] = False
        self.infected[idx] = True
        self.infected_ever[idx] = True
        self.n_infections[idx] = self.n_infections[idx] + 1.0
        self.infectiousness[idx] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, now_ti):
        """
        Move from prepatent -> [acute or subclinical]
        """
        idx_acute = (self.prepatent & (self.ti_acute <= now_ti)).uids
        self.acute[idx_acute] = True
        self.prepatent[idx_acute] = False
        self.infectiousness[idx_acute] = self.pars.tai

        idx_subcl = (self.prepatent & (self.ti_subclinical <= now_ti)).uids
        self.subclinical[idx_subcl] = True
        self.prepatent[idx_subcl]   = False
        self.infectiousness[idx_subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, now_ti):
        """
        Move from acute/subclinical -> chronic
        """
        idx_acute = (self.acute & (self.ti_chronic <= now_ti)).uids
        self.chronic[idx_acute] = True
        self.acute[idx_acute]   = False
        self.infectiousness[idx_acute] = self.pars.tai * self.pars.tcri

        idx_subcl = (self.subclinical & (self.ti_chronic <= now_ti)).uids
        self.chronic[idx_subcl] = True
        self.subclinical[idx_subcl] = False
        self.infectiousness[idx_subcl] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, now_ti):
        """
        Mark as dead
        """
        dead_idx = (self.ti_dead <= now_ti).uids
        if len(dead_idx):
            self.sim.people.request_death(dead_idx)
        return

    def progress_to_recovered(self, now_ti):
        """
        Move from acute/subclinical -> recovered
        """
        idx_acute = (self.acute & (self.ti_recovered <= now_ti)).uids
        self.recovered[idx_acute] = True
        self.acute[idx_acute]     = False
        self.infected[idx_acute]  = False
        self.infectiousness[idx_acute] = 0.0

        idx_subcl = (self.subclinical & (self.ti_recovered <= now_ti)).uids
        self.recovered[idx_subcl] = True
        self.subclinical[idx_subcl] = False
        self.infected[idx_subcl]  = False
        self.infectiousness[idx_subcl] = 0.0

    def progress_to_susceptible(self, now_ti):
        """
        Move from recovered -> susceptible
        """
        idx = (self.recovered & (self.ti_susceptible <= now_ti)).uids
        self.susceptible[idx] = True
        self.recovered[idx]   = False
        self.update_immunity(idx)

    #--- Duration methods
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.dt
        dur = self.pars.dur_prep_dist.rvs(uids).astype(float)
        dur_days = dur * tyd.day2year
        return sc.randround(dur_days / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.dt
        dur_wks = self.pars.dur_inf_dist.rvs(uids)
        dur_days = dur_wks * tyd.days_per_week * tyd.day2year
        return sc.randround(dur_days / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.dt
        dur_wks = self.pars.dur_inf_dist.rvs(uids)
        dur_days = dur_wks * tyd.days_per_week * tyd.day2year
        return sc.randround(dur_days / dt)

    def get_wait_duration(self, uids):
        dt = self.dt
        dur_wait = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait_yrs = dur_wait * tyd.day2year
        return sc.randround(dur_wait_yrs / dt)

    def get_recovered_duration(self, uids):
        dt = self.dt
        dur_rec = self.pars.dur_rec_dist.rvs(uids)
        dur_rec_yrs = dur_rec * tyd.day2year
        return sc.randround(dur_rec_yrs / dt)

    def get_chronic_duration(self, uids):
        dt = self.dt
        dur_chro_days = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro_yrs  = dur_chro_days * tyd.day2year
        return sc.randround(dur_chro_yrs / dt)

    #--- Setting prognoses
    def set_prognoses(self, uids, source_uids=None):
        """
        Assign full natural history for each new infected agent, including
        who becomes acute vs. subclinical vs. chronic, etc.
        """
        p = self.pars
        ti = self.ti
        dt = self.dt

        # Mark these agents as prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Who is acute vs subclinical
        a_uids, s_uids = p.p_acute.filter(uids, both=True)

        self.ti_acute[a_uids]       = ti + dur_pre[np.isin(uids,a_uids)]
        self.ti_subclinical[s_uids] = ti + dur_pre[np.isin(uids,s_uids)]

        # Time to seek treatment for acute
        dwait = self.get_wait_duration(a_uids)
        self.ti_seek_trtmnt[a_uids] = self.ti_acute[a_uids] + dwait

        # Chronic transition
        become_chro_acute = self.will_become_chronic_carrier(a_uids)
        become_chro_sclin = self.will_become_chronic_carrier(s_uids)
        dur_acu = self.get_acute_duration_by_age(become_chro_acute)
        dur_scl = self.get_subclinical_duration_by_age(become_chro_sclin)
        self.ti_chronic[become_chro_acute] = self.ti_acute[become_chro_acute]       + dur_acu
        self.ti_chronic[become_chro_sclin] = self.ti_subclinical[become_chro_sclin] + dur_scl

        # Possibly recover from chronic
        become_rec_chro = become_chro_acute[p.p_rec.rvs(become_chro_acute)].concat(
                          become_chro_sclin[p.p_rec.rvs(become_chro_sclin)]
                         )
        dur_chro = self.get_chronic_duration(become_rec_chro)
        self.ti_recovered[become_rec_chro] = self.ti_chronic[become_rec_chro] + dur_chro

        # Non-carriers from acute route
        can_die_uids = np.setdiff1d(a_uids, become_chro_acute)
        will_die    = p.p_death.rvs(can_die_uids)
        acute2rec   = can_die_uids[~will_die]

        # Non-carriers from subclinical route
        sub2rec_uids = np.setdiff1d(s_uids, become_chro_sclin)
        rec_uids     = acute2rec.concat(sub2rec_uids).concat(become_rec_chro)

        # Set times to recover
        dur_acute2rec = self.get_acute_duration_by_age(acute2rec)
        dur_scl2rec   = self.get_subclinical_duration_by_age(sub2rec_uids)
        self.ti_recovered[acute2rec]    = self.ti_acute[acute2rec]       + dur_acute2rec
        self.ti_recovered[sub2rec_uids] = self.ti_subclinical[sub2rec_uids] + dur_scl2rec

        # Death for those in can_die_uids
        dead_uids = can_die_uids[will_die]
        if dead_uids.size:
            dur_acute_death = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acute_death

        # Time to become susceptible again
        dur_rec = self.get_recovered_duration(rec_uids)
        self.ti_susceptible[rec_uids] = self.ti_recovered[rec_uids] + dur_rec
        return

    #--- Transmission
    def make_new_cases(self):
        """
        Main entry point for new infections each timestep.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Transmission via direct contact on each network edge.
        """
        new_cases = []
        sources   = []
        networks  = []
        betamap = self._check_betas()
        dt = self.dt

        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                break
            nbetas = betamap[nkey]
            edges  = net.edges

            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, _beta in [p1p2b0]:
                if _beta == 0:
                    continue

                # Probability of exposure => leads to infection
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * \
                                   ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
                new_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_bool])
                sources.append(src[new_bool])
                networks.append(np.full(np.count_nonzero(new_bool), dtype=ss_int_, fill_value=i))

        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks= np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources   = np.empty(0, dtype=int)
            networks  = np.empty(0, dtype=int)

        if len(new_cases):
            # High dose assumption for contact-based transmission
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1*self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Transmission via environment, if an EnvironmentalPool demographic module
        is present.
        """
        if not self.pars.has_environment:
            return []
        ti = self.ti
        dt = self.dt
        n_agents = self.people.alive.count()

        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # For those susceptible
        susc_uids = self.susceptible.uids

        # Exposures
        expo_volume = 1.0 / n_agents
        # Env -> people
        # The environment module may define env2ppl_exposure_rate to handle how many
        # exposures occur per day
        self.exposure_amount[susc_uids] = (
            (environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year)
            * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # CFU dose per exposure
        cfu_today  = environment.sv.cfu_conc[ti - 1]
        self.cfu_dose_per_exposure[susc_uids] = cfu_today * expo_volume * env_trans_pars.rel_trans

        # Probability of infection
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # People->environment shedding
        eff_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * eff_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    #--- Chronic
    def will_become_chronic_carrier(self, uids):
        return self.pars.d_chro.filter(uids)

    #--- Probability of infection function
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection for environmental route
        """
        if len(uids):
            p_resp = module.drc(module.cfu_dose_per_exposure[uids])
            p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp) ** module.n_exposures[uids]
        else:
            p_infc = np.array([])
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection for direct contact route
        """
        return module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]

    #--- Age-based duration parameters
    @staticmethod
    def inf_dur_mean(module, sim, uids):
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        ages   = sim.people.age[uids]
        mean   = np.ones_like(ages)
        mean[ages < th_age]  = module.pars.inf_dur_mean_le
        mean[ages >= th_age] = module.pars.inf_dur_mean_geq
        return mean

    @staticmethod
    def inf_dur_std(module, sim, uids):
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        ages   = sim.people.age[uids]
        stdarr = np.zeros_like(ages)
        stdarr[ages < th_age]  = module.pars.inf_dur_std_le
        stdarr[ages >= th_age] = module.pars.inf_dur_std_geq
        return stdarr

    #--- Transition from unexposed to susceptible
    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """
        Default mechanism: everyone moves from unexposed to susceptible
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        A logistic-based age function from Gauld 2018, approximating EMOD's logic
        for gradually moving from unexposed->susceptible up to saturation_age.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        dt      = sim.t.dt
        ages    = sim.people.age[uids]

        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = ((p2 - p1) / (1.0 - p1))
        return p_sus

    #--- Probability of gallstone-based chronic
    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Combine p_cpg with gallstone probabilities
        """
        p = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        femflag  = sim.people.female[uids].astype(int)
        out = p.p_cpg * p.p_gall[age_ints, femflag]
        return out

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        If ignoring gallstones, use a simple approach
        """
        return np.full(len(uids), module.pars.p_cpg)

    #--- Update immunity
    def update_immunity(self, uids):
        """
        Simple immunity: each additional infection reduces susceptibility
        by factor (1 - tppi).
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    #--- DRC
    def drc(self, cfu_dose):
        """
        Dose-response curve for infection, based on CFU
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        top   = (2.0**(1.0/alpha) - 1.0)/n50
        p_resp= 1.0 - (1.0 + cfu_dose*top)**(-alpha)
        return p_resp

    #--- Results
    def update_results(self):
        """
        Update disease-specific results
        """
        super().update_results()
        ti = self.ti
        res= self.results
        n  = self.people.alive.count()

        res.prevalence[ti] = res.n_infected[ti] / n if n>0 else 0.0

        val_init = np.array(self.n_initial_cases) if ti==0 else np.array([0.0])
        res.new_infections[ti] = (self.ti_prepatent == ti).count() + val_init.sum()
        res.cum_infections[ti] = np.sum(res.new_infections[:ti+1])

        res.new_susceptible[ti]  = (self.ti_susceptible == ti).count()
        res.new_prepatent[ti]    = (self.ti_prepatent   == ti).count()
        res.new_acute[ti]        = (self.ti_acute       == ti).count()
        res.cum_acute[ti]        = np.sum(res.new_acute[:ti+1])
        res.new_subclinical[ti]  = (self.ti_subclinical == ti).count()
        res.new_chronic[ti]      = (self.ti_chronic     == ti).count()
        res.new_recovered[ti]    = (self.ti_recovered   == ti).count()
        res.new_deaths[ti]       = (self.ti_dead        == ti).count()
        res.cum_deaths[ti]       = np.sum(res.new_deaths[:ti+1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Childhood-based approach from Gauld 2018, used at specific ages (6 mo, 3 y, 6 y).
    """
    p_sus = np.zeros(len(uids))
    _6m = 0.5  # 6 mo in years
    _3y = 3.0
    _6y = 6.0

    # For each cutoff, detect who just crossed that age
    became_6m  = _detect_age_anniversary(sim, _6m)
    became_3y  = _detect_age_anniversary(sim, _3y)
    became_6y  = _detect_age_anniversary(sim, _6y)

    # Then pull whichever of those individuals are in 'uids'
    # and apply that parameter
    m_uids = uids[became_6m[uids]]
    p_sus[m_uids] = module.pars.p_unexp2sus_6m(m_uids)

    y3_uids = uids[became_3y[uids]]
    p_sus[y3_uids] = module.pars.p_unexp2sus_3y(y3_uids)

    y6_uids = uids[became_6y[uids]]
    p_sus[y6_uids] = module.pars.p_unexp2sus_6y(y6_uids)
    return p_sus


def _detect_age_anniversary(sim, age_cut):
    """
    Return a boolean array of all people who have just crossed "age_cut"
    this timestep: i.e., (previous_age<age_cut <= current_age).
    """
    dt = sim.t.dt
    # previous_age is (age - dt)
    return ((sim.people.age - dt) < age_cut) & (sim.people.age >= age_cut)


def _detect_birthday(sim):
    """
    Example utility: detect who has had a birthday
    """
    dt = sim.t.dt
    prev_int_age = (sim.people.age - dt).astype(int)
    curr_int_age = sim.people.age.astype(int)
    return (curr_int_age - prev_int_age) == 1


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Generate a callable that chooses from 'par_bin_values' for the bin containing
    the agent's age.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter
--------------------------------------------------------------------------------

Notes on changes:
• Any references to sim.ti, sim.dt, sim.people were updated to self.ti, self.dt, and self.people (or retained sim.* only where the new library still requires it, such as sim.networks or sim.demographics).  
• Module lifecycle methods (init_pre, init_post, update_pre, etc.) and the transitions between infection states remain the same.  
• All docstrings, method signatures, existing parameters, and the general code structure were preserved to maintain the original functionality and style.