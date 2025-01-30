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
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent. Structure and style are based on the original Typhoid model, refactored
    to be compatible with the starsim library.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """
        Initialize with parameters. Note the usage of define_pars() to set defaults
        and update_pars() to process user arguments.
        """
        super().__init__(*args, **kwargs)

        # Define default parameters
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # 6 months
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # 3 years
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # 6 years

            # By default, move from unexposed to susceptible using this function:
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"), 
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(
                mean=self.prepatent_mean_dur_function,
                std=self.prepatent_std_dur_function
            ),

            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Parameters for immunity- and age-specific interventions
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
            dur_inf_dist=ss.lognorm_ex(
                mean=self.inf_dur_mean,
                std=self.inf_dur_std
            ),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),

            # Long-term stages
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),  # in weeks
            dur_rec_dist=ss.constant(v=1.0),

            # Death from acute
            p_death=ss.bernoulli(p=0.01),

            # Within-host infection parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment
            has_environment=None,

            # Transmission parameters
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform()  # stub for multiroute
            ),

            # For Typhoid, set beta=1/dt by default in validate_beta() so that
            # network transmissions can proceed in a standard way
            beta=None
        )

        # Process all user-supplied parameters
        self.update_pars(pars, **kwargs)

        # Set partial functions for prepatent mean and std
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity w.r.t. age
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins, dtype=float)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur, dtype=float)
        self.pars.immunity_decay = np.array(self.pars.immunity_decay, dtype=float)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response, dtype=float)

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
        self.define_states(
            # Infection life cycle
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infectious"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),
            ss.BoolArr("prepatent", default=False, label="Prepatent"),
            ss.BoolArr("acute", default=False, label="Acute"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # Immunity/infection-related variables
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure CFU Dose"),
            ss.FloatArr("infectiousness", default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Probabilities controlling infection outcome
            ss.FloatArr("p_resp", default=0.0, label="Probability of response to infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of infection"),

            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # Timing
            ss.FloatArr("ti_infected", label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Start of susceptible"),
            ss.FloatArr("ti_prepatent", label="Start of prepatent"),
            ss.FloatArr("ti_subclinical", label="Start of subclinical"),
            ss.FloatArr("ti_acute", label="Start of acute"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic", label="Start of chronic"),
            ss.FloatArr("ti_recovered", label="Time of recovery"),
            ss.FloatArr("ti_dead", label="Time of death"),
        )

        # Initialize RNG for transmissions
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """Initialize prior to running the simulation (validate, environment, etc.)."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        For networks, ensure that a valid beta is present. For Typhoid, we set beta=1/dt
        if none is provided, meaning the effective probability per step is 1.0.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:

            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; keys are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # For Typhoid, override with 1/dt so that beta_per_dt * dt = 1
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this to all networks symmetrically
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = {k: [β, β] for k in networks.keys()}
            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]
        return

    def validate_environment(self):
        """
        Check if there's an 'environmentalpool' demographic module. If present,
        we assume an environment is used for environmental transmission.
        """
        demographic_modules = self.sim.demographics
        key_env = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            try:
                if key_env in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{key_env} module not found; running without environmental route."
                ss.warn(msg)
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

    def init_post(self):
        """
        Set initial states; handle initial prevalence if required.
        """
        super().init_post()

        # People move from unexposed -> susceptible if applicable
        self.make_susceptible()

        # Add initial cases if init_prev is set
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Partial function wrappers for prepatent distribution (mean and std),
        each depends on CFU dose levels (lo, me, hi).
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        partial_mean = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["mean_dur"]["lo"],
            l2=pdpars["mean_dur"]["me"],
            l3=pdpars["mean_dur"]["hi"],
            x_12=th1,
            x_23=th2
        )
        partial_std = partial(
            self.pars.prep_dur_fun,
            l1=pdpars["std_dur"]["lo"],
            l2=pdpars["std_dur"]["me"],
            l3=pdpars["std_dur"]["hi"],
            x_12=th1,
            x_23=th2
        )
        return partial_mean, partial_std

    def init_results(self):
        """
        Create results objects for this module, including new_infections, new_acute, etc.
        """
        super().init_results()
        npts = self.sim.npts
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
        Helper function to confirm that each beta key matches a corresponding network.
        """
        # Convert beta keys to lowercase for consistency
        if isinstance(self.pars.beta, dict):
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}

        betapars = self.pars.beta
        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:
            for bkey in betapars.keys():
                orig_bkey = bkey[:]
                if bkey in netkeys:
                    betamap[bkey] = betapars[orig_bkey]
                else:
                    # fallback to adding 'net' suffix
                    if 'net' not in bkey:
                        bkey += 'net'
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = (f'No network for beta parameter "{bkey}". ' 
                                    f'Must match one of: {sc.newlinejoin(netkeys)}')
                        raise ValueError(errormsg)
        return betamap

    # ---------------------------
    # NATURAL HISTORY TRANSITIONS
    # ---------------------------

    def make_susceptible(self):
        """
        Move agents from unexposed -> susceptible using p_unexp2sus distribution.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Handle resets for dead agents, removing them from all disease states.
        """
        for state in [
            "susceptible", "infected","prepatent", "acute","subclinical",
            "chronic","recovered"
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Pre-transmission updates each step: move unexposed -> susceptible,
        and update disease state transitions (progression).
        """
        self.make_susceptible()
        self.progress_to_diseased(self.sim.ti)
        self.progress_to_chronic(self.sim.ti)
        self.progress_to_recovered(self.sim.ti)
        self.progress_to_susceptible(self.sim.ti)
        self.progress_to_dead(self.sim.ti)
        return

    def progress_to_prepatent(self, ti):
        """
        Mark new prepatent infections from susceptible individuals.
        """
        # If ti_prepatent == ti => they're newly prepatent
        # Called by set_prognoses()
        pass

    def progress_to_diseased(self, ti):
        """
        Agents in the prepatent state move to either acute or subclinical stage
        when their designated time is reached.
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
        Move acute / subclinical individuals to the chronic state at the designated time.
        """
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        """
        An acute agent can die from typhoid. Once ti_dead <= ti, request death.
        """
        dead_agents = (self.ti_dead <= ti).uids
        if len(dead_agents):
            self.sim.people.request_death(dead_agents)
        return

    def progress_to_recovered(self, ti):
        """
        After acute or subclinical stage, an agent can transition to recovered.
        """
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec] = False
        self.infectiousness[sub2rec] = 0.0

    def progress_to_susceptible(self, ti):
        """
        After a period in recovered, an agent can return to susceptible.
        """
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc] = False
        self.update_immunity(rec2suc)
        return

    # ---------------
    #  DURATIONS
    # ---------------
    def get_prepatent_duration_by_exposure(self, uids):
        """
        For each newly-infected agent, draw the prepatent duration from the
        lognormal distribution, scaled by dt. This returns integer timesteps.
        """
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep *= tyd.day2year
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_acu = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu *= tyd.day2year
        return sc.randround(dur_acu / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_scl = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl *= tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        """
        Time (in timesteps) an acute case waits before seeking treatment.
        """
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait *= tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        """
        Time in recovered state before returning to susceptible.
        """
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)
        dur_rec *= tyd.day2year
        return sc.randround(dur_rec / dt)

    def get_chronic_duration(self, uids):
        """
        Time in chronic state if recovering. For many sims, this is effectively indefinite.
        """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro *= tyd.day2year
        return sc.randround(dur_chro / dt)

    # ---------------
    #  PROGNOSIS
    # ---------------
    def set_prognoses(self, uids, source_uids=None):
        """
        For new infections, define the entire disease course: from prepatent
        to acute or subclinical, potential chronic carriage, or recovery, or death.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True
        self.infected[uids] = True
        self.infected_ever[uids] = True
        self.n_infections[uids] += 1.0
        self.infectiousness[uids] = p.tai * p.tpri

        # Prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Agents: who become acute, who become subclinical
        acu_uids, scl_uids = p.p_acute.filter(uids, both=True)

        # Mark times for acute or subclinical onset
        self.ti_acute[acu_uids] = ti + dur_pre[np.isin(uids, acu_uids)]
        self.ti_subclinical[scl_uids] = ti + dur_pre[np.isin(uids, scl_uids)]

        # Wait for treatment
        dur_wait = self.get_wait_duration(acu_uids)
        self.ti_seek_trtmnt[acu_uids] = self.ti_acute[acu_uids] + dur_wait

        # Chronic carriers
        acu2chro = self.will_become_chronic_carrier(acu_uids)
        scl2chro = self.will_become_chronic_carrier(scl_uids)
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + dur_scl

        # Carriers who eventually recover
        chro2rec_uids = acu2chro[p.p_rec.rvs(acu2chro)].concat(
            scl2chro[p.p_rec.rvs(scl2chro)]
        )
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Non-carriers -> recover or die
        can_die_uids = np.setdiff1d(acu_uids, acu2chro)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]
        scl2rec_uids = np.setdiff1d(scl_uids, scl2chro)

        # Times to transition out of acute/subclinical
        dur_a2r = self.get_acute_duration_by_age(acu2rec_uids)
        dur_s2r = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_a2r
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_s2r

        # Death times
        dead_uids = can_die_uids[will_die]
        if len(dead_uids):
            dur_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu

        # Return to susceptible
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    def will_become_chronic_carrier(self, uids):
        """Pick who transitions to chronic from acute/subclinical."""
        return self.pars.d_chro.filter(uids)

    def update_immunity(self, uids):
        """
        Update immunity after repeated infections. By default, each infection
        reduces future susceptibility by tppi**n_infections.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    # ---------------------------
    # TRANSMISSION
    # ---------------------------
    def make_new_cases(self):
        """Perform transmissions."""
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Transmission across contact networks. We use a common-random-number-safe
        approach for source->target edges.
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

            edges = net.edges
            nbetas = betamap[nkey]
            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]

            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # For typhoid, we effectively enforce beta_per_dt=1.0
                # We rely on the exposure2contact_rate for infection probability
                self.p_resp[trg] = (
                    (self.infectiousness[src] / self.pars.tai) *
                    rel_trans[src] *
                    ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
                )
                # Probability of infection for each target
                new_infection = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_infection])
                sources.append(src[new_infection])
                networks.append(
                    np.full(np.count_nonzero(new_infection), fill_value=i, dtype=ss_int_)
                )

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
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi * 1.1  # high-dose scenario for contact
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value
        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Transmission from an environmental pool to agents. Agents in infected
        stages also shed to the pool.
        """
        if not self.pars.has_environment:
            return []
        ti = self.sim.ti
        dt = self.sim.dt
        n_alive = np.count_nonzero(self.sim.people.alive)

        environment = self.sim.demographics['environmentalpool']
        env_trans = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Environment -> People
        susc_uids = self.susceptible.asnew(self.susceptible * self.rel_sus).uids
        self.exposure_amount[susc_uids] = (
            env_trans.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year
        ) * dt
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # cfu_dose_per_exposure for each susceptible agent
        exposure_volume = 1.0 / max(n_alive, 1)  # safety
        cfu_conc_previous = environment.sv.cfu_conc[ti - 1]
        self.cfu_dose_per_exposure[susc_uids] = (
            cfu_conc_previous * exposure_volume * env_trans.rel_trans
        )

        # Probability of infection
        new_infections_bool = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[new_infections_bool]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # People -> environment
        effective_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_cfu_level = environment.sv.cfu_conc[ti] * environment.pars.volume
        new_cfu_level = current_cfu_level + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = new_cfu_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    # ---------------
    # INFECTION PROB
    # ---------------
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection via the environmental route. By default,
        uses a dose-response curve plus multiple exposures if n_exposures>1.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection via contact route. 
        p_infc = rel_sus[target] * susceptibility[target] * p_resp[target].
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.array(p_infc)

    # ---------------
    # DURATION FUNCS
    # ---------------
    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returned mean (for lognorm_ex) depends on cfu_dose. 
        If not yet assigned, return empty.
        """
        if uids is None:
            return []
        else:
            return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returned std (for lognorm_ex) depends on cfu_dose.
        """
        if uids is None:
            return []
        else:
            return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Default function: everyone moves from unexposed -> susceptible.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based function for transitioning from unexposed -> susceptible,
        based on a logistic approach. 
        See Gauld et al. (2018).
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        dt = sim.dt

        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic carrier modulated by gallstone prevalence.
        """
        p = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        # female[uids] -> pick column 1 if True
        p_chro = p.p_cpg * p.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        If not using gallstone data, just return p_cpg for all.
        """
        p_chro = module.pars.p_cpg
        return np.full(len(uids), fill_value=p_chro, dtype=float)

    # ---------------
    # DOSE-RESPONSE
    # ---------------
    def drc(self, cfu_dose):
        """
        Dose response curve aligned with (Gauld, Enger et al.). 
        P(response) = 1 - (1 + cfu_dose * (2^(1/α)-1)/N50)^(-α)
        """
        alpha = self.pars.drc_alpha
        n50 = self.pars.drc_n50
        p_resp = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / alpha) - 1.0) / n50)) ** (-alpha)
        return p_resp

    # ---------------
    # RESULTS
    # ---------------
    def update_results(self):
        """
        Standard infection results plus custom states for Typhoid.
        """
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n = float(np.count_nonzero(self.sim.people.alive))

        res.prevalence[ti] = res.n_infected[ti] / n if n else 0.0
        init_val = self.n_initial_cases if ti == 0 else 0
        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + init_val
        res.cum_infections[ti] = np.sum(res['new_infections'][:ti + 1])

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = np.sum(res['new_acute'][:ti + 1])

        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = np.sum(res['new_deaths'][:ti + 1])
        return


# ---------------
# Additional function
# ---------------
def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    A child-specific approach for transitioning from unexposed -> susceptible.
    Uses discrete age thresholds 6m, 3y, 6y, each with a user-set probability.
    """
    p_sus = np.zeros(len(uids))
    _6m = 0.5
    _3y = 3.0
    _6y = 6.0

    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect who has just crossed a specific age threshold (e.g. 6 months).
    """
    prev_age = sim.people.age - sim.dt
    curr_age = sim.people.age
    reached = ((prev_age < age_anniversary) & (curr_age >= age_anniversary))
    return reached


def _detect_birthday(sim):
    """
    Detect who had a birthday. Example for future expansions.
    """
    prev_int_age = (sim.people.age - sim.dt)
    curr_int_age = sim.people.age
    return (curr_int_age.astype(int) - prev_int_age.astype(int)) == 1


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a function that, given an age, returns a parameter value based
    on which bin that age falls in.
    Example:
        age_strat = stratify_parameter_by_age([0,2,5,120],[0.5,0.1,0.0])
        age_strat(25) -> 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter