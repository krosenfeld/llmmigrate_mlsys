Below is a refactored version of the Typhoid model that aligns more closely with the updated starsim library conventions, particularly regarding how disease modules handle state progression ("step_state"), deaths ("step_die"), and new infections ("step"). The functionality, structure, and style remain the same as in the original code; most changes are confined to method renaming and referencing self.ti/self.t.dt instead of sim.ti/sim.dt where appropriate.

--------------------------------------------------------------------------------
Refactored code:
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

# The disease module
__all__ = ["Typhoid"]
# Context-specific functions that can be used as parameters of the Typhoid module
__all__ += ["unexp2sus_childhood_prob_function_gauld2018",]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters."""
        super().__init__()
        self.default_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Default mechanism to move agents from never exposed to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage durations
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

            # Long-term stages
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),
            dur_rec_dist=ss.constant(v=1.0),

            # Death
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
                p_route=ss.uniform(),
            ),

            # By default, we set beta to None (overridden to 1/dt if networks exist)
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Parametrisation for the prepatent incubation
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of age-based immunity
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay    = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak        = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                                         self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
            ss.State("susceptible", default=False, label="Susceptible"),
            ss.State("infected", default=False,    label="Infectious"),
            ss.State("unexposed", default=True,     label="Unexposed"),
            ss.State("prepatent", default=False,    label="Prepatent"),
            ss.State("acute", default=False,        label="Acute"),
            ss.State("subclinical", default=False,  label="Subclinical"),
            ss.State("chronic", default=False,      label="Chronic"),
            ss.State("recovered", default=False,    label="Recovered/Been Infected"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            ss.FloatArr("n_exposures",          default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount",      default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFUs per Exposure"),
            ss.FloatArr("cfu_dose",             default=0.0, label="Exposure CFUs"),
            ss.FloatArr("infectiousness",       default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections",         default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility",       default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired",    default=0.0, label="Acquired Immunity Level"),
            ss.FloatArr("p_resp",               default=0.0, label="Probability of response"),
            ss.FloatArr("p_infc",               default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route",              default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin",          label="Origin of infection"),

            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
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

        # RNG for new infections
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """
        Initialization tasks before the simulation starts (starsim standard):
        validates parameters such as beta and checks for environment module.
        """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Ensure that the "beta" parameter exists and is set appropriately
        for networks. By default, if users do not supply 'beta', set it to
        1 / dt so the net effect is ~1.0 each step.
        """
        networks = self.sim.networks
        if networks and len(networks):
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; available pars: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Typhoid does not actually use beta, but we must set something
                # so that starsim's network-based code remains valid.
                self.pars.beta = 1.0 / self.t.dt

            # If beta is a scalar, apply it bi-directionally to all networks
            if sc.isnumber(self.pars.beta):
                bval = self.pars.beta
                self.pars.beta = sc.objdict({k: [bval, bval] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[k] = [val, val]
        return

    def validate_environment(self):
        """
        Check whether an 'environmentalpool' module is present among demographics.
        If so, we mark has_environment=True.
        """
        demo_mods = self.sim.demographics
        if demo_mods and len(demo_mods):
            if "environmentalpool" in demo_mods.keys():
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
                ss.warn("environmentalpool module not found. Will run simulation without environmental transmission.")
        return

    def init_post(self):
        """
        Set initial states for each agent, e.g. move them from 'unexposed' to
        'susceptible' if appropriate, and seed initial infections.
        """
        super().init_post()

        # Move unexposed individuals to susceptible
        self.make_susceptible()

        # If initial prevalence is set, seed those new cases
        if self.pars.init_prev is not None:
            init_uids = self.pars.init_prev.filter(self.susceptible.uids)
            if len(init_uids):
                self.set_prognoses(init_uids)
                self.progress_to_prepatent(self.ti)
                self.n_initial_cases = len(init_uids)
            else:
                self.n_initial_cases = 0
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
        Create Result objects for Typhoid.
        """
        super().init_results()
        npts = self.t.npts
        self.define_results(
            ss.Result('prevalence',     dtype=float, scale=False, label='Prevalence',     shape=npts, timevec=self.t.timevec),
            ss.Result('new_infections', dtype=int,   scale=True,  label='New Infections', shape=npts, timevec=self.t.timevec),
            ss.Result('cum_infections', dtype=int,   scale=True,  label='Cumulative Infections', shape=npts, timevec=self.t.timevec),
            ss.Result('new_susceptible',dtype=int,   scale=True,  label='New Susceptible', shape=npts, timevec=self.t.timevec),
            ss.Result('new_prepatent',  dtype=int,   scale=True,  label='New Prepatent', shape=npts, timevec=self.t.timevec),
            ss.Result('new_acute',      dtype=int,   scale=True,  label='New Acute', shape=npts, timevec=self.t.timevec),
            ss.Result('cum_acute',      dtype=int,   scale=True,  label='Cumulative Acute', shape=npts, timevec=self.t.timevec),
            ss.Result('new_subclinical',dtype=int,   scale=True,  label='New Subclinical', shape=npts, timevec=self.t.timevec),
            ss.Result('new_chronic',    dtype=int,   scale=True,  label='New Chronic', shape=npts, timevec=self.t.timevec),
            ss.Result('new_recovered',  dtype=int,   scale=True,  label='New Recovered', shape=npts, timevec=self.t.timevec),
            ss.Result('new_deaths',     dtype=int,   scale=True,  label='New Dead', shape=npts, timevec=self.t.timevec),
            ss.Result('cum_deaths',     dtype=int,   scale=True,  label='Cumulative Dead', shape=npts, timevec=self.t.timevec),
        )
        return

    # -----------------------------------------------------------------
    # Refactored methods to align with the new starsim lifecycle
    # -----------------------------------------------------------------

    def step_state(self):
        """
        Handle disease progression at the start of the timestep:
        transitions between states, e.g. prepatent->acute,
        subclinical->chronic, etc.
        """
        # Make newly eligible agents susceptible
        self.make_susceptible()

        # Update the infection life cycle / natural history flow
        self.progress_to_diseased(self.ti)
        self.progress_to_chronic(self.ti)
        self.progress_to_recovered(self.ti)
        self.progress_to_susceptible(self.ti)
        self.progress_to_dead(self.ti)
        return

    def step_die(self, uids):
        """
        Called when a set of agents 'uids' dies; reset their disease states.
        """
        for state in [
            "susceptible", "infected", "prepatent", "acute",
            "subclinical", "chronic", "recovered",
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def step(self):
        """
        Main method for creating new infections on this timestep,
        i.e. contacting or exposure from environment.
        """
        # Transmission events
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    # -----------------------------------------------------------------
    # Methods used internally
    # -----------------------------------------------------------------

    def prepare_partial_prep_funs(self):
        """
        Prepare partial functions that return the parameters for the prepatent
        duration distribution as a function of CFU dose.
        """
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars
        return (
            partial(self.pars.prep_dur_fun,
                    l1=pdpars["mean_dur"]["lo"],
                    l2=pdpars["mean_dur"]["me"],
                    l3=pdpars["mean_dur"]["hi"],
                    x_12=th1, x_23=th2),
            partial(self.pars.prep_dur_fun,
                    l1=pdpars["std_dur"]["lo"],
                    l2=pdpars["std_dur"]["me"],
                    l3=pdpars["std_dur"]["hi"],
                    x_12=th1, x_23=th2),
        )

    def make_susceptible(self):
        """
        Move agents from "unexposed" to "susceptible" based on p_unexp2sus()
        (age-based or otherwise).
        """
        never_exposed = self.unexposed.uids
        # Evaluate who becomes susceptible
        newly_susc = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[newly_susc] = True
        self.unexposed[newly_susc] = False
        self.ti_susceptible[newly_susc] = self.ti
        return

    def progress_to_prepatent(self, ti):
        """
        Once an agent transitions to prepatent, set them to infected as well, etc.
        This is part of set_prognoses() used for newly infected agents.
        """
        # Mark them as infected, prepatent
        prepat_uid = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[prepat_uid] = True
        self.susceptible[prepat_uid] = False
        self.unexposed[prepat_uid]   = False
        self.infected[prepat_uid]    = True
        self.infected_ever[prepat_uid] = True
        self.n_infections[prepat_uid] += 1.0
        self.infectiousness[prepat_uid] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        # prepatent -> acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai

        # prepatent -> subcl
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        # acute -> chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro]   = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical -> chronic
        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri
        return

    def progress_to_dead(self, ti):
        # If ti_dead is <= ti, that agent should die now
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)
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
        self.recovered[sub2rec]   = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec]    = False
        self.infectiousness[sub2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        # recovered -> susceptible
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc]   = False
        self.update_immunity(rec2suc)
        return

    def set_prognoses(self, uids, source_uids=None):
        """
        Assign durations for each stage of the infection and set timing for transitions.
        """
        p = self.pars
        ti = self.ti

        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Decide acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # prepatent -> acute
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
        # prepatent -> subclinical
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # If acute, set time of seeking treatment
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Chronic: from acute or subclinical
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Some chronic carriers recover
        chro2rec = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
                   scl2chro_uids[p.p_rec.rvs(scl2chro_uids)])
        dur_chro = self.get_chronic_duration(chro2rec)
        self.ti_recovered[chro2rec] = self.ti_chronic[chro2rec] + dur_chro

        # Death or recovery from acute
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        dead_uids = can_die_uids[will_die]
        acu2rec_uids = can_die_uids[~will_die]
        # Death time
        if dead_uids.size:
            d_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + d_acu

        # Recovery from acute or subclinical if not going chronic
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        d_acu = self.get_acute_duration_by_age(acu2rec_uids)
        d_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + d_acu
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + d_scl

        # Re-susceptibility
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec)
        d_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + d_rec
        return

    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.t.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)
        dur_prep *= tyd.day2year
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        p = self.pars
        dt = self.t.dt
        dur_acute = p.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acute *= tyd.day2year
        return sc.randround(dur_acute / dt)

    def get_subclinical_duration_by_age(self, uids):
        p = self.pars
        dt = self.t.dt
        dur_sub = p.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_sub *= tyd.day2year
        return sc.randround(dur_sub / dt)

    def get_wait_duration(self, uids):
        p = self.pars
        dt = self.t.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait *= tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        p = self.pars
        dt = self.t.dt
        d_rec = p.dur_rec_dist.rvs(uids)
        d_rec *= tyd.day2year
        return sc.randround(d_rec / dt)

    def get_chronic_duration(self, uids):
        p = self.pars
        dt = self.t.dt
        d_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week
        d_chro *= tyd.day2year
        return sc.randround(d_chro / dt)

    def will_become_chronic_carrier(self, uids):
        return self.pars.d_chro.filter(uids)

    def update_immunity(self, uids):
        """
        Example "multiple infections -> partial immunity" approach,
        i.e. each infection reduces future susceptibility by factor (1 - tppi).
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve for environmental route. Enger 2013 fit:
        P(response) = 1 - [1 + cfu_dose*((2^(1/alpha)-1)/N50)]^(-alpha).
        """
        return 1.0 - (1.0 + cfu_dose*((2.0**(1.0/self.pars.drc_alpha)-1.0)/self.pars.drc_n50))**(-self.pars.drc_alpha)

    def make_new_cases_contact(self):
        """Transmission via contact networks (direct)."""
        new_cases = []
        sources = []
        networks = []
        dt = self.t.dt

        # For each network, handle transmissions
        if self.sim.networks:
            betamap = self._check_betas()
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)
            for i, (nkey, net) in enumerate(self.sim.networks.items()):
                if not len(net):
                    break

                nbetas = betamap[nkey]
                edges = net.edges

                p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
                for src, trg, beta in [p1p2b0]:
                    if beta == 0:
                        continue

                    # Probability of 'exposure' per step, ignoring net Beta since we set it to 1 above
                    # p_resp = (infectiousness / tai)* ...
                    self.p_resp[trg] = (self.infectiousness[src]/self.pars.tai) * rel_trans[src] * \
                                       ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

                    # Probability of infection
                    new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                    new_cases.append(trg[new_cases_bool])
                    sources.append(src[new_cases_bool])
                    networks.append(np.full(np.count_nonzero(new_cases_bool), dtype=ss_int_, fill_value=i))

        # Tidy up
        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)

        if len(new_cases):
            # For contact-based infections, assume effectively "high dose"
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1*self.pars.cfu_me_hi
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Transmission from environment -> people, then people->environment
        """
        if not self.pars.has_environment:
            return []
        ti = self.ti
        dt = self.t.dt
        people = self.sim.people
        num_alive = people.alive.count()
        environment = self.sim.demographics['environmentalpool']
        envpars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Susceptible
        suids = self.susceptible.uids

        # Susc. exposure from environment
        self.exposure_amount[suids] = (environment.pars.transmission.env2ppl_exposure_rate.rvs(len(suids)) / tyd.day2year) * dt
        self.n_exposures[suids] = self.exposure_amount[suids] / environment.pars.volume
        # CFU dose from environment
        factor = environment.sv.cfu_conc[ti - 1] * (1.0/num_alive) * envpars.rel_trans
        self.cfu_dose_per_exposure[suids] = factor
        # Probability of infection
        got_infected = trans_pars.env2ppl_p_inf(suids)
        new_cases = suids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding (infected -> environment)
        eff_shed = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        curr_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu*eff_shed
        environment.sv.cfu_conc[ti] = curr_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    # Probability-of-infection callbacks
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment route, using DR curve.
        p_infc = 1 - (1 - rel_sus*susceptibility*drc(cfu))^n_exposures
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp)**module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from direct contact route.
        p_infc = rel_sus*susceptibility*p_resp
        """
        p_infc = module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]
        return np.array(p_infc)

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Prepatent duration mean, depends on cfu_dose for each agent."""
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Prepatent duration std, depends on cfu_dose for each agent."""
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """
        Simple (default) mechanism: everyone transitions from unexposed to susceptible.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Probability an unexposed agent becomes susceptible, as a function of age.
        (Gauld et al. 2018).
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        agevals = sim.people.age[uids]
        dt      = sim.pars.dt

        p2 = tyum.sigmoid(agevals, sat_age, slope)
        p1 = tyum.sigmoid(agevals - dt, sat_age, slope)
        if sim.ti == 0:
            return np.array(p2)
        return ((p2 - p1)/ (1.0 - p1))

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Scale p_cpg by gallstones probability by age and sex.
        """
        mpars = module.pars
        ages_i = tyu.digitize_ages_1yr(sim.people.age[uids])
        out = mpars.p_cpg * mpars.p_gall[ages_i, sim.people.female[uids].astype(int)]
        return np.array(out)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simpler version ignoring gallstones entirely.
        """
        return np.full(len(uids), module.pars.p_cpg)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """Age-based mean for acute/subclinical durations."""
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        arr = np.ones(len(uids))
        arr[sim.people.age[uids] < th]  = module.pars.inf_dur_mean_le
        arr[sim.people.age[uids] >= th] = module.pars.inf_dur_mean_geq
        return arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """Age-based std for acute/subclinical durations."""
        if uids is None:
            return np.array([])
        th = module.pars.inf_dur_th_age
        arr = np.zeros(len(uids))
        arr[sim.people.age[uids] < th]  = module.pars.inf_dur_std_le
        arr[sim.people.age[uids] >= th] = module.pars.inf_dur_std_geq
        return arr

    def update_results(self):
        """
        Final step each timestep: store results in the module's Results object.
        Called by the sim's loop after transmissions, progressions, etc.
        """
        super().update_results()
        ti = self.ti
        n_alive = self.sim.people.alive.count()
        r = self.results

        r.prevalence[ti]     = r.n_infected[ti]/n_alive
        new_infections_t     = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            new_infections_t += self.n_initial_cases
        r.new_infections[ti] = new_infections_t
        r.cum_infections[ti] = r.new_infections[:ti+1].sum()

        r.new_susceptible[ti]   = np.count_nonzero(self.ti_susceptible == ti)
        r.new_prepatent[ti]     = np.count_nonzero(self.ti_prepatent  == ti)
        r.new_acute[ti]         = np.count_nonzero(self.ti_acute       == ti)
        r.cum_acute[ti]         = r.new_acute[:ti+1].sum()
        r.new_subclinical[ti]   = np.count_nonzero(self.ti_subclinical == ti)
        r.new_chronic[ti]       = np.count_nonzero(self.ti_chronic     == ti)
        r.new_recovered[ti]     = np.count_nonzero(self.ti_recovered   == ti)
        r.new_deaths[ti]        = np.count_nonzero(self.ti_dead        == ti)
        r.cum_deaths[ti]        = r.new_deaths[:ti+1].sum()
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Probability of transitioning from unexposed to susceptible, focusing on
    childhood milestones: 6m, 3y, 6y. Derived from Gauld et al. (2018).
    """
    p_sus = np.zeros(len(uids))

    half_yr = 0.5
    three_yr = 3.0
    six_yr = 6.0

    became_6m = _detect_age_anniversary(sim, half_yr)
    became_3y = _detect_age_anniversary(sim, three_yr)
    became_6y = _detect_age_anniversary(sim, six_yr)

    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_3y(uids[became_6y]).astype(float)

    return p_sus


def _detect_age_anniversary(sim, age_anniv):
    """
    Return Boolean indexing who crosses a certain "age_anniv" boundary
    in this timestep.
    """
    ages_prev = sim.people.age - sim.pars.dt
    ages_curr = sim.people.age
    return ((ages_prev < age_anniv) & (ages_curr >= age_anniv))


def _detect_birthday(sim):
    """
    Detect who had their birthdays, assuming dt <= 1.
    """
    ages_prev = sim.people.age - sim.pars.dt
    ages_curr = sim.people.age
    had_bday = (ages_curr.astype(int) - ages_prev.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a function that returns '(parameter) for the bin that the age falls into.'
    """
    def age_stratified_parameter(age):
        idx = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[idx]
    return age_stratified_parameter

--------------------------------------------------------------------------------
Notes on changes:
 • "update_pre" was renamed to "step_state" in order to reflect the new method naming in starsim Disease classes.
 • "make_new_cases" was renamed to "step" for the main infection/transmission logic.
 • "update_death" was renamed to "step_die" to handle resetting states of agents who die each timestep.
 • Method calls referencing sim.ti or sim.dt now use self.ti or self.t.dt, consistent with updated starsim conventions.
 • The original structure, style, and logic of the Typhoid model remain otherwise unchanged.
--------------------------------------------------------------------------------