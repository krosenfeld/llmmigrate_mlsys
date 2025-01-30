Below is a refactored version of the Typhoid model code. The key changes are:  
1) Replacing “self.default_pars(…)” with “self.define_pars(…)”.  
2) Replacing “self.add_states(…)” with “self.define_states(…)”.  
3) Changing “super().__init__()” to “super().__init__(*args, **kwargs)” so that any user-supplied arguments are passed through to the Disease class.  

All other aspects (structure, logic, functionality, references to typhoidsim, etc.) remain as in the original.  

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

__all__ = ["Typhoid"]
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters."""
        super().__init__(*args, **kwargs)  # Pass arguments to the Disease class

        # Define default parameters.
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion of never exposed/completely immune population at 6 months that moves to susceptible state
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion of never exposed/completely immune population at 3 years that moves to susceptible state
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion of never exposed/completely immune population at 6 years that moves to susceptible state

            # Default mechanism to move agents from never exposed to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function, stdev=self.prepatent_std_dur_function),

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
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean, stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Long-term stages
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            dur_rec_dist=ss.constant(v=1.0),
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness parameters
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

            beta=None,
        )

        # Allow external overrides
        self.update_pars(pars, **kwargs)

        # Pre-compute partial prepatent duration functions
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Convert immunity parameters to arrays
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

        # Define the states
        self.define_states(
            # Infection life cycle states
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infectious"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),
            ss.BoolArr("prepatent", default=False, label="Prepatent"),
            ss.BoolArr("acute", default=False, label="Acute"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # Immunity-related states
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single environmental exposure amount (CFUs)"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),
            ss.FloatArr("infectiousness", default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            ss.FloatArr("p_resp", default=0.0, label="Probability of response"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", default=np.nan, label="Origin of infection"),

            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # Timing states
            ss.FloatArr("ti_infected", label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Start of susceptible"),
            ss.FloatArr("ti_prepatent", label="Start of prepatent stage"),
            ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
            ss.FloatArr("ti_acute", label="Start of acute stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic", label="Start of chronic stage"),
            ss.FloatArr("ti_recovered", label="Time of recovery"),
            ss.FloatArr("ti_dead", label="Time of death"),
        )

        # Random number generators
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """Initialize with sim info, before run."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter checks or adjustments for betas
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Typhoid doesn't use beta in the usual sense, so set it so networks
                # effectively produce no scaling
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this bi-directionally
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for net_key, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[net_key] = [β, β]
        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases
        if initial prevalence is provided.
        """
        super().init_post()

        # Move from unexposed to susceptible if needed
        self.make_susceptible()

        # Possibly seed initial cases
        self.n_initial_cases = 0
        if self.pars.init_prev is not None:
            susceptible_uids = (self.susceptible).uids
            initial_cases = self.pars.init_prev.filter(susceptible_uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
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
                x_12=th1, x_23=th2
            ),
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1, x_23=th2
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
        """ Utility: ensure there's a network for each beta key. """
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
                    if 'net' not in bkey:
                        bkey += 'net'
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = (
                            f'No network for beta parameter "{bkey}"; your beta should match network keys:\n'
                            f'{sc.newlinejoin(netkeys)}'
                        )
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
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

    # --- Stage transitions ---
    def make_susceptible(self):
        """All individuals start in 'unexposed' and may move to 'susceptible'."""
        never_exposed = (self.unexposed).uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """Reset states for agent(s) who died."""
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
        Updates the progression of disease before the new infections are
        calculated. Called on each timestep by the sim's main loop.
        """
        ti = self.sim.ti
        self.make_susceptible()
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def progress_to_prepatent(self, ti):
        newly_infected = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[newly_infected] = True
        self.susceptible[newly_infected] = False
        self.unexposed[newly_infected] = False
        self.infected[newly_infected] = True
        self.infected_ever[newly_infected] = True
        self.n_infections[newly_infected] += 1.0
        self.infectiousness[newly_infected] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai

        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_recovered(self, ti):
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
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc] = False
        self.update_immunity(rec2suc)

    def progress_to_dead(self, ti):
        dead_uids = (self.ti_dead <= ti).uids
        if len(dead_uids):
            self.sim.people.request_death(dead_uids)

    # --- Duration draws ---
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)
        dur_prep = dur_prep * tyd.day2year
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu = dur_acu * tyd.day2year
        return sc.randround(dur_acu / dt)

    def get_subclinical_duration_by_age(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)
        dur_rec = dur_rec * tyd.day2year
        return sc.randround(dur_rec / dt)

    def get_chronic_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro = dur_chro * tyd.day2year
        return sc.randround(dur_chro / dt)

    # --- Probability assignment ---
    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        if uids is None:
            mu = []
        else:
            mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
        return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        if uids is None:
            std = []
        else:
            std = module.partial_prep_dur_std(module.cfu_dose[uids])
        return np.array(std)

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        if sim.ti == 0:
            return p2
        else:
            return ((p2 - p1) / (1.0 - p1))

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        return np.array(module.pars.p_cpg)

    def will_become_chronic_carrier(self, uids):
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        )
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl

        dead_uids = can_die_uids[will_die]
        if dead_uids.size:
            dur_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu

        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    # --- Transmission ---
    def make_new_cases(self):
        self.make_new_cases_sequential()

    def make_new_cases_sequential(self):
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                break
            nbetas = betamap[nkey]
            edges = net.edges
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)
            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                self.p_resp[trg] = (
                    (self.infectiousness[src] / self.pars.tai)
                    * rel_trans[src]
                    * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
                )
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(
                    np.full(np.count_nonzero(new_cases_bool), dtype=ss_int_, fill_value=i)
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
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        exposure_volume = 1.0 / n_agents
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        self.exposure_amount[susc_uids] = (
            (environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        self.cfu_dose_per_exposure[susc_uids] = environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        effective_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (
            self.rel_trans[self.infected] * self.infectiousness[self.infected]
        ).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.array(p_infc)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        if uids is None:
            mean_arr = np.array([])
        else:
            th_age = module.pars.inf_dur_th_age
            mean_arr = np.ones(uids.size, dtype=float)
            younger = sim.people.age[uids] < th_age
            older = sim.people.age[uids] >= th_age
            mean_arr[younger] = module.pars.inf_dur_mean_le
            mean_arr[older] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        if uids is None:
            std_arr = np.array([])
        else:
            th_age = module.pars.inf_dur_th_age
            std_arr = np.zeros(uids.size, dtype=float)
            younger = sim.people.age[uids] < th_age
            older = sim.people.age[uids] >= th_age
            std_arr[younger] = module.pars.inf_dur_std_le
            std_arr[older] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0**(1.0/self.pars.drc_alpha) - 1.0)/self.pars.drc_n50))**(-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n = np.count_nonzero(self.sim.people.alive)

        res.prevalence[ti] = res.n_infected[ti] / n
        new_infections_now = (np.count_nonzero(self.ti_prepatent == ti) +
                              (self.n_initial_cases if ti == 0 else 0))
        res.new_infections[ti] = new_infections_now
        res.cum_infections[ti] = np.sum(res['new_infections'][:ti+1])

        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = np.sum(res['new_acute'][:ti+1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = np.sum(res['new_deaths'][:ti+1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-dependent transition from unexposed to susceptible for children
    at ages 6 months, 3 years, 6 years. Gauld et al 2018, Fig. 2B.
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
    p_sus[became_6y] = module.pars.p_unexp2sus_3y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    return (((sim.people.age - sim.dt) < age_anniversary) &
            (sim.people.age >= age_anniversary))


def _detect_birthday(sim):
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = ((current_int_age.astype(int) - prev_int_age.astype(int)) == 1)
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    For a given numeric array of ages, return the parameter value from par_bin_values
    corresponding to which bin in age_bin_edges the age falls.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter

--------------------------------------------------------------------------------

This version should now align with how starsim expects modules to define parameters (using self.define_pars) and states (using self.define_states). All other logic remains unchanged.