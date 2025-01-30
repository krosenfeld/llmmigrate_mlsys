"""
Typhoid model, refactored for compatibility with Starsim while preserving functionality
"""

import numpy as np
import sciris as sc
import starsim as ss

import typhoidsim
import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# Shorten the default int
ss_int_ = ss.dtypes.int

__all__ = [
    "Typhoid",
    "unexp2sus_childhood_prob_function_gauld2018",
]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease for a
    human agent, adapted to work within the Starsim framework.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """
        Initialize with parameters and states
        """
        super().__init__(*args, **kwargs)

        # Define default parameters
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        std=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # IMMUNITY
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],       # days
            immunity_decay=[505.27, 505.27, 505.27, 505.27],   # days
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infected/Diseased stages
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       std=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Chronic states
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness, immunity, and dose response
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            has_environment=None,

            # Transmission parameters
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,  # daily
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),  # placeholder for multi-route
            ),

            # Typhoid does not directly use "beta" for contact networks,
            # but Starsim requires it. Set it to None initially, validated later.
            beta=None,
        )

        # Update with any user overrides
        self.update_pars(pars, **kwargs)

        # Partial functions for prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Age-based immunity/waning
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

        # Define states (boolean or float)
        self.define_states(
            ss.BoolArr("susceptible",  default=False, label="Susceptible"),
            ss.BoolArr("infected",     default=False, label="Infectious"),
            ss.BoolArr("unexposed",    default=True,  label="Unexposed"),
            ss.BoolArr("prepatent",    default=False, label="Prepatent"),
            ss.BoolArr("acute",        default=False, label="Acute"),
            ss.BoolArr("subclinical",  default=False, label="Subclinical"),
            ss.BoolArr("chronic",      default=False, label="Chronic"),
            ss.BoolArr("recovered",    default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            ss.FloatArr("n_exposures",         default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount",     default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose Per Exposure"),
            ss.FloatArr("cfu_dose",            default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("infectiousness",      default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections",        default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility",      default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired",   default=0.0, label="Acquired Immunity"),
            ss.FloatArr("p_resp",             default=0.0, label="Probability of Response"),
            ss.FloatArr("p_infc",             default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route",            default=0.0, label="Prob Route Choice"),
            ss.FloatArr("infc_origin",        default=0.0, label="Origin of Infection"),

            ss.FloatArr("rel_sus",           default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans",         default=1.0, label="Relative Transmissibility"),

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

        # Additional random number distributions (if needed)
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = 0
        return

    def init_pre(self, sim):
        """Initialization run prior to the main loop"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """Typhoid doesn't directly use 'beta' for contact networks, but we must ensure each network references it."""
        networks = self.sim.networks
        if networks and len(networks):
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; found parameters: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            # If user left it as None, override with dt -> net effect is 1.0
            if self.pars.beta is None:
                self.pars.beta = 1.0 / self.sim.dt

            # If a scalar, apply to all networks
            if sc.isnumber(self.pars.beta):
                bval = self.pars.beta
                self.pars.beta = {k:[bval, bval] for k in networks.keys()}
            elif isinstance(self.pars.beta, dict):
                for k, bval in self.pars.beta.items():
                    if sc.isnumber(bval):
                        self.pars.beta[k] = [bval, bval]

    def validate_environment(self):
        """
        If an environmental module is present, note it
        """
        if self.sim.demographics and len(self.sim.demographics):
            if "environmentalpool" in self.sim.demographics.keys():
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
        return

    def init_post(self):
        """
        Assign initial states
        """
        super().init_post()
        self.make_susceptible()
        # If user sets init_prev, seed with new cases
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
        else:
            # Infect some subset of susceptible
            possible_uids = self.susceptible.uids
            initial_cases_uids = self.pars.init_prev.filter(possible_uids)
            self.set_prognoses(initial_cases_uids)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases_uids)
        return

    def prepare_partial_prep_funs(self):
        """
        Build partial functions to get the mean and std of the prepatent duration
        distribution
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
        std_fun = partial(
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
        """Return who is infected (including asymptomatic)"""
        return self.infected

    @property
    def asymptomatic(self):
        """Return who is prepatent, subclinical, or chronic"""
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        """Return who is in the acute stage"""
        return self.acute

    def init_results(self):
        """
        Initialize results
        """
        super().init_results()
        npts = self.sim.t.npts
        self.results += [
            ss.Result(self.name, "prevalence", npts, dtype=float, scale=False, label="Prevalence"),
            ss.Result(self.name, "new_infections", npts, dtype=int, scale=True, label="New Infections"),
            ss.Result(self.name, "cum_infections", npts, dtype=int, scale=True, label="Cumulative Infections"),
            ss.Result(self.name, "new_susceptible", npts, dtype=int, scale=True, label="New Susceptible"),
            ss.Result(self.name, "new_prepatent", npts, dtype=int, scale=True, label="New Prepatent"),
            ss.Result(self.name, "new_acute", npts, dtype=int, scale=True, label="New Acute"),
            ss.Result(self.name, "cum_acute", npts, dtype=int, scale=True, label="Cumulative Acute"),
            ss.Result(self.name, "new_subclinical", npts, dtype=int, scale=True, label="New Subclinical"),
            ss.Result(self.name, "new_chronic", npts, dtype=int, scale=True, label="New Chronic"),
            ss.Result(self.name, "new_recovered", npts, dtype=int, scale=True, label="New Recovered"),
            ss.Result(self.name, "new_deaths", npts, dtype=int, scale=True, label="New Dead"),
            ss.Result(self.name, "cum_deaths", npts, dtype=int, scale=True, label="Cumulative Dead"),
        ]
        return

    def _check_betas(self):
        """
        Utility to confirm we have a network for each beta key
        """
        if isinstance(self.pars.beta, dict):
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}
        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:
            for bkey in self.pars.beta.keys():
                orig_bkey = bkey[:]
                if bkey in netkeys:
                    betamap[bkey] = self.pars.beta[orig_bkey]
                else:
                    # Optionally add a 'net' suffix
                    if "net" not in bkey:
                        bkey += "net"
                    if bkey in netkeys:
                        betamap[bkey] = self.pars.beta[orig_bkey]
                    else:
                        msg = f'No matching network for beta parm "{bkey}"; must match one of {netkeys}'
                        raise ValueError(msg)
        return betamap

    # ------------------
    # STATE TRANSITIONS
    # ------------------

    def make_susceptible(self):
        """
        Transition from unexposed -> susceptible
        By default, everyone is born unexposed and transitions to susceptible
        at some point (possibly immediately) based on the function p_unexp2sus.
        """
        never_exposed = self.unexposed.uids
        to_susc = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[to_susc] = True
        self.unexposed[to_susc] = False
        self.ti_susceptible[to_susc] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Reset states for newly dead agents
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
        Update transitions within the disease's natural history
        Called at start of the time step
        """
        ti = self.sim.ti

        self.make_susceptible()

        # Iterate over typical flow
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def progress_to_prepatent(self, ti):
        """
        Susceptible -> prepatent
        """
        newprep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[newprep] = True
        self.susceptible[newprep] = False
        self.unexposed[newprep] = False
        self.infected[newprep] = True
        self.infected_ever[newprep] = True
        self.n_infections[newprep] += 1.0
        self.infectiousness[newprep] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        prepatent -> acute or subclinical
        """
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai

        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        """
        acute|subclinical -> chronic
        """
        edges = (self.ti_chronic <= ti).uids

        acu2chro = edges[self.acute[edges]]
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        sub2chro = edges[self.subclinical[edges]]
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        """
        Trigger deaths for scheduled dead agents
        """
        died = (self.ti_dead <= ti).uids
        if died.size:
            self.sim.people.request_death(died)
        return

    def progress_to_recovered(self, ti):
        """
        acute|subclinical -> recovered
        """
        rec_now = (self.ti_recovered <= ti).uids

        acu_now = rec_now[self.acute[rec_now]]
        if acu_now.size:
            self.recovered[acu_now] = True
            self.acute[acu_now] = False
            self.infected[acu_now] = False
            self.infectiousness[acu_now] = 0.0

        sub_now = rec_now[self.subclinical[rec_now]]
        if sub_now.size:
            self.recovered[sub_now] = True
            self.subclinical[sub_now] = False
            self.infected[sub_now] = False
            self.infectiousness[sub_now] = 0.0

    def progress_to_susceptible(self, ti):
        """
        recovered -> susceptible
        """
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc] = False
        self.update_immunity(rec2suc)
        return

    # ------------------
    # DURATIONS/HELPERS
    # ------------------

    def get_prepatent_duration_by_exposure(self, uids):
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # days
        dur_prep = dur_prep * tyd.day2year
        return sc.randround(dur_prep / self.sim.dt)

    def get_acute_duration_by_age(self, uids):
        dur_acu = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu = dur_acu * tyd.day2year
        return sc.randround(dur_acu / self.sim.dt)

    def get_subclinical_duration_by_age(self, uids):
        dur_scl = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / self.sim.dt)

    def get_wait_duration(self, uids):
        dur_wait = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / self.sim.dt)

    def get_recovered_duration(self, uids):
        dur_rec = self.pars.dur_rec_dist.rvs(uids)
        dur_rec = dur_rec * tyd.day2year
        return sc.randround(dur_rec / self.sim.dt)

    def get_chronic_duration(self, uids):
        dur_chro = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro = dur_chro * tyd.day2year
        return sc.randround(dur_chro / self.sim.dt)

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Return a mean prepatent duration parameter array, adjusting by cfu_dose
        as needed
        """
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Return a std dev prepatent duration parameter array
        """
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """
        Default unexposed->susceptible to 100%
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based parameterization following Gauld et al (2018).
        Agents gradually transition from unexposed to susceptible up to ~20yrs.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        ages = sim.people.age[uids]
        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - sim.dt, sat_age, slope)
        if sim.ti == 0:
            return p2
        return (p2 - p1) / (1.0 - p1)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of going chronic depends on gallstone probability
        """
        p = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        base = p.p_cpg
        gall = p.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return base * gall

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Simplified: use p_cpg directly
        """
        return np.full(len(uids), module.pars.p_cpg)

    def will_become_chronic_carrier(self, uids):
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define how an infected agent will progress through each disease stage,
        including durations, who recovers, who becomes chronic, who dies, etc.
        """
        p = self.pars
        ti = self.sim.ti

        # Set prepatent state
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Prepatent -> next stage
        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        # Who becomes acute vs subclinical
        acu_uids, scl_uids = p.p_acute.filter(uids, both=True)
        self.ti_acute[acu_uids] = ti + dur_pre[np.isin(uids, acu_uids)]
        self.ti_subclinical[scl_uids] = ti + dur_pre[np.isin(uids, scl_uids)]

        # Wait time for acute
        dur_wait = self.get_wait_duration(acu_uids)
        self.ti_seek_trtmnt[acu_uids] = self.ti_acute[acu_uids] + dur_wait

        # Chronic carriers
        acu2chro_uids = self.will_become_chronic_carrier(acu_uids)
        scl2chro_uids = self.will_become_chronic_carrier(scl_uids)
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Carriers who eventually recover
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)]
        chro2rec2 = scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        chro2rec_uids = chro2rec_uids.concat(chro2rec2)
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Death or recovery among non-carriers
        can_die_uids = acu_uids.remove(acu2chro_uids)
        will_die = p.p_death.filter(can_die_uids)
        acu2rec_uids = can_die_uids.remove(will_die)
        scl2rec_uids = scl_uids.remove(scl2chro_uids)
        all_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        # Times for those who die
        dead_uids = will_die
        if dead_uids.size:
            dur_acu_die = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu_die

        # Times for those who recover
        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl
        dur_rec = self.get_recovered_duration(all_recover_uids)
        self.ti_susceptible[all_recover_uids] = self.ti_recovered[all_recover_uids] + dur_rec

    # ------------------
    # INFECTION EVENTS
    # ------------------

    def make_new_cases(self):
        """
        Perform all new infections (multi-route)
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Transmission for contact-based route
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)
        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            # Each network has p1->p2 with a direction
            nbetas = betamap[nkey]
            edges = net.edges

            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # Probability of response/infection event
                # In Typhoid, we interpret this as a certain # of daily exposures
                # scaled by dt
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * \
                                   ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
                newcases_uids = trg[new_cases_bool]
                new_cases.append(newcases_uids)
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), ss_int_, i))

        if len(new_cases) and len(sources):
            newcases = ss.uids.cat(new_cases)
            newcases, inds = newcases.unique(return_index=True)
            srcs = ss.uids.cat(sources)[inds]
            netvals = np.concatenate(networks)[inds]
        else:
            newcases = np.array([], dtype=int)
            srcs = np.array([], dtype=int)
            netvals = np.array([], dtype=int)

        if len(newcases):
            # Adjust CFU dose so it definitely surpasses the threshold
            self.cfu_dose[newcases] = self.pars.cfu_me_hi * 1.1
            self.set_prognoses(newcases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[newcases] = tyd.TransmissionRoute.CONTACT.value

        return newcases, srcs, netvals

    def make_new_cases_environmental(self):
        """
        If an environment is present, do environment->people and people->environment
        """
        if not self.pars.has_environment:
            return []
        ti = self.sim.ti
        dt = self.sim.dt
        environment = self.sim.demographics["environmentalpool"]

        # Infect environment->people
        susc_uids = self.susceptible.asnew(self.susceptible * self.rel_sus).uids
        environment_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Number of exposures to the environment
        expo_amt = environment_pars.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year
        expo_amt *= dt
        self.exposure_amount[susc_uids] = expo_amt
        self.n_exposures[susc_uids] = expo_amt / environment.pars.volume

        # CFU dose per single exposure
        cfu_conc = environment.sv.cfu_conc[ti - 1]
        cfu_dose_exposure = cfu_conc * (1.0 / len(self.sim.people.alive)) * environment_pars.rel_trans
        self.cfu_dose_per_exposure[susc_uids] = cfu_dose_exposure

        # Probability of infection from environment
        got_infected = trans_pars.env2ppl_p_inf.filter(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # People->environment shedding
        # Shedding rate is per day -> scale by dt
        effective_shedding = environment_pars.shedding_rate / tyd.day2year * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    # ------------------
    # IMMUNITY & DRC
    # ------------------

    def update_immunity(self, uids):
        """
        Update immunity after repeated infections
        """
        self.susceptibility[uids] = ((1.0 - self.pars.tppi)**self.n_infections[uids])
        return

    def drc(self, cfu_dose):
        """
        Dose-response curve for environmental route
        P = 1 - (1 + cfu_dose * ((2^(1/alpha)-1)/N50))^(-alpha)
        """
        alpha = self.pars.drc_alpha
        mult = (2.0**(1.0 / alpha) - 1.0) / self.pars.drc_n50
        p_resp = 1.0 - (1.0 + cfu_dose * mult)**(-alpha)
        return p_resp

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environmental route
        """
        p_res = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_res)**module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from direct contact route
        """
        return module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-based mean for the distribution of acute/subclinical durations
        (lognormal_ex).
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        mean_arr = np.ones(len(uids))
        le_mask = sim.people.age[uids] < th_age
        ge_mask = sim.people.age[uids] >= th_age
        mean_arr[le_mask] = module.pars.inf_dur_mean_le
        mean_arr[ge_mask] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-based std for durations
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        std_arr = np.zeros(len(uids))
        le_mask = sim.people.age[uids] < th_age
        ge_mask = sim.people.age[uids] >= th_age
        std_arr[le_mask] = module.pars.inf_dur_std_le
        std_arr[ge_mask] = module.pars.inf_dur_std_geq
        return std_arr

    # ------------------
    # RESULTS
    # ------------------

    def update_results(self):
        """
        Final updates to results on this timestep
        """
        super().update_results()
        r = self.results
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)

        r.prevalence[ti] = r.n_infected[ti] / n_alive if n_alive else 0.0

        # Count number of newly infected
        newly_infected = (self.ti_prepatent == ti).sum() + (self.n_initial_cases if ti == 0 else 0)
        r.new_infections[ti] = newly_infected
        r.cum_infections[ti] = r.new_infections[:ti+1].sum()

        r.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        r.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        r.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        r.cum_acute[ti] = r.new_acute[:ti+1].sum()
        r.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        r.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        r.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        r.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        r.cum_deaths[ti] = r.new_deaths[:ti+1].sum()


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-based transitions from unexposed to susceptible, using three
    'milestone' ages: 6 months, 3 years, and 6 years, each with
    a calibrated probability of transitioning. From Gauld et al. (2018).
    """
    p_sus = np.zeros(len(uids))
    # Hard-coded milestone ages
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    # Identify who turned each milestone
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    # Use the relevant parameters at the relevant milestone
    # Just as an example, one might do:
    # p_6m -> module.pars.p_unexp2sus_6m
    # For brevity, the example is below:
    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)

    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Identify who aged past a certain threshold (e.g. 3.0 years)
    between last timestep and current
    """
    dt = sim.dt
    # Age at previous step
    prev_age = sim.people.age - dt
    curr_age = sim.people.age
    crossed = (prev_age < age_anniversary) & (curr_age >= age_anniversary)
    return crossed


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a function that, given an array of ages,
    returns the param value assigned to that age bin.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
