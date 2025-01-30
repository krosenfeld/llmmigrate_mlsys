Below is an updated version of the Typhoid model code refactored to use starsim v2.2.0. The core logic and overall structure remain the same, with only those changes needed for compatibility with the newer API (e.g., replacing BoolArr/FloatArr with State objects, bernoulli() with Bernoulli(), etc.). Please adapt any details as needed for your local environment or any further changes in the API.

--------------------------------------------------------------------------------
"""
Typhoid model refactored for starsim v2.2.0.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# In starsim v2.2.0, dtypes are typically built into Python or NumPy
ss_int_ = int  # For network keys, indexing, etc.

from functools import partial


__all__ = ["Typhoid"]
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]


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
            init_prev=ss.distributions.Bernoulli(prob=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.distributions.Bernoulli(prob=0.14),
            p_unexp2sus_3y=ss.distributions.Bernoulli(prob=0.29),
            p_unexp2sus_6y=ss.distributions.Bernoulli(prob=0.61),

            # Default mechanism to move agents from never exposed/invulnerable to susceptible
            p_unexp2sus=ss.distributions.Bernoulli(prob=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,  # Age after which 100% of people are susceptible
            unexp2sus_slope=1.0,            # Slope of the sigmoid function

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),  
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.distributions.LogNormalEx(
                mean=self.prepatent_mean_dur_function,
                stdev=self.prepatent_std_dur_function
            ),

            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infected/Diseased stage
            p_acute=ss.distributions.Bernoulli(prob=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.distributions.LogNormalEx(
                mean=self.inf_dur_mean,
                stdev=self.inf_dur_std
            ),
            dur_wait2treatment=ss.distributions.LogNormalEx(mean=2.33219066, stdev=0.5430),

            # Long-term stages
            p_cpg=0.15,
            d_chro=ss.distributions.Bernoulli(prob=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.distributions.Bernoulli(prob=0.0),
            dur_chro_dist=ss.distributions.Constant(102.0),
            dur_rec_dist=ss.distributions.Constant(1.0),

            # Death
            p_death=ss.distributions.Bernoulli(prob=0.01),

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

            # Transmission parameters
            transmission=ss.Pars(
                env2ppl_p_inf=ss.distributions.Bernoulli(prob=self.infection_prob_function_env),
                exposure2contact_rate=1.0,  
                ppl2ppl_p_inf=ss.distributions.Bernoulli(prob=self.infection_prob_function_contact),
                p_route=ss.distributions.Uniform()
            ),

            beta=None  # Typhoid doesn't use beta for infection, but must exist
        )
        self.update_pars(pars, **kwargs)

        # Parametrisation of prepatent duration distribution
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity waning parameters
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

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

        # Boolean and float states
        self.add_states(
            ss.State(name="susceptible",  dtype=bool,   default=False, label="Susceptible"),
            ss.State(name="infected",     dtype=bool,   default=False, label="Infectious"),
            ss.State(name="unexposed",    dtype=bool,   default=True,  label="Unexposed"),
            ss.State(name="prepatent",    dtype=bool,   default=False, label="Prepatent"),
            ss.State(name="acute",        dtype=bool,   default=False, label="Acute"),
            ss.State(name="subclinical",  dtype=bool,   default=False, label="Subclinical"),
            ss.State(name="chronic",      dtype=bool,   default=False, label="Chronic"),
            ss.State(name="recovered",    dtype=bool,   default=False, label="Recovered/Been Infected"),
            ss.State(name="infected_ever", dtype=bool,  default=False, label="Ever Infected"),

            ss.State(name="n_exposures",        dtype=float, default=0.0, label="Number of Exposures"),
            ss.State(name="exposure_amount",    dtype=float, default=0.0, label="Number of Exposures"),
            ss.State(name="cfu_dose_per_exposure", dtype=float, default=0.0, label="Single env exposure amount (CFUs)"),
            ss.State(name="cfu_dose",           dtype=float, default=0.0, label="Exposure amount (CFUs)"),
            ss.State(name="infectiousness",     dtype=float, default=0.0, label="Infectiousness"),
            ss.State(name="n_infections",       dtype=float, default=0.0, label="Number of Infections"),
            ss.State(name="susceptibility",     dtype=float, default=1.0, label="Susceptibility Level"),
            ss.State(name="immunity_acquired",  dtype=float, default=0.0, label="Acquired Immunity Level"),

            ss.State(name="p_resp",     dtype=float, default=0.0, label="Probability of response"),
            ss.State(name="p_infc",     dtype=float, default=0.0, label="Probability of Infection"),
            ss.State(name="p_route",    dtype=float, default=0.0, label="Probability Route Draw"),
            ss.State(name="infc_origin", dtype=float, label="Origin of infection"),

            ss.State(name="rel_sus",    dtype=float, default=1.0, label="Relative susceptibility"),
            ss.State(name="rel_trans",  dtype=float, default=1.0, label="Relative transmissibility"),

            ss.State(name="ti_infected",    dtype=float, default=np.nan, label="Time of infection"),
            ss.State(name="ti_susceptible", dtype=float, default=np.nan, label="Start of susceptible"),
            ss.State(name="ti_prepatent",   dtype=float, default=np.nan, label="Start of prepatent"),
            ss.State(name="ti_subclinical", dtype=float, default=np.nan, label="Start of subclinical"),
            ss.State(name="ti_acute",       dtype=float, default=np.nan, label="Start of acute"),
            ss.State(name="ti_seek_trtmnt", dtype=float, default=np.nan, label="Time to seek treatment"),
            ss.State(name="ti_chronic",     dtype=float, default=np.nan, label="Start of chronic"),
            ss.State(name="ti_recovered",   dtype=float, default=np.nan, label="Time of recovery"),
            ss.State(name="ti_dead",        dtype=float, default=np.nan, label="Time of death"),
        )

        # Define RNGs
        self.rng_target = ss.rng.Raw(name='target')
        self.rng_source = ss.rng.Raw(name='source')

        self.n_initial_cases = None

        return

    def init_pre(self, sim):
        """ Initialise objects and validate before simulation run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation for network-based beta values.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # For Typhoid, set beta so that net.beta_per_dt == 1
                self.pars.beta = 1./self.sim.dt

            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})

            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]
        return

    def init_post(self):
        """
        Set initial values for all agent states and seed new cases if init_prev is set.
        """
        # Everyone starts in unexposed, possibly reassign some to susceptible
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std) of
        the distribution of prepatent durations.
        """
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
        """
        Initialise Result objects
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
        """ Check that there's a matching network for each beta key. """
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
                        errormsg = f'No network for beta parameter "{bkey}"; keys:\n{sc.newlinejoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
        """
        Validate presence of environment module if needed.
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            try:
                if environmental_key in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{environmental_key} not found; no environmental transmission."
                ss.logger.warning(msg)
        return

    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible using the module's
        specified probability.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """Reset states for dead agents."""
        for state in [
            "susceptible", "infected", "prepatent", "acute",
            "subclinical", "chronic", "recovered"
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Update progression of the disease states prior to new cases being made.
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
        """Move susceptible to prepatent."""
        susc2prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[susc2prep] = True
        self.susceptible[susc2prep] = False
        self.unexposed[susc2prep] = False
        self.infected[susc2prep] = True
        self.infected_ever[susc2prep] = True
        self.n_infections[susc2prep] += 1.0
        self.infectiousness[susc2prep] = self.pars.tai * self.pars.tpri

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

    def progress_to_dead(self, ti):
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)
        return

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

    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep *= tyd.day2year
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu *= tyd.day2year
        return sc.randround(dur_acu / dt)

    def get_subclinical_duration_by_age(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl *= tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait *= tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)
        dur_rec *= tyd.day2year
        return sc.randround(dur_rec / dt)

    def get_chronic_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chro *= tyd.day2year
        return sc.randround(dur_chro / dt)

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        if uids is None:
            return []
        return np.array(module.partial_prep_dur_mean(module.cfu_dose[uids]))

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        if uids is None:
            return []
        return np.array(module.partial_prep_dur_std(module.cfu_dose[uids]))

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = ((p2 - p1) / (1.0 - p1))
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        mpars = module.pars
        return np.array(mpars.p_cpg)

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

    def make_new_cases(self):
        """
        Handle new infections from contact and environment.
        """
        self.make_new_cases_sequential()
        return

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
                    (self.infectiousness[src] / self.pars.tai) *
                    rel_trans[src] *
                    ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
                )

                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(
                    np.full(np.count_nonzero(new_cases_bool), fill_value=i, dtype=ss_int_)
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
        exposure_volume = 1.0 / n_agents if n_agents else 0.0
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        self.exposure_amount[susc_uids] = (
            environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size)
            / tyd.day2year
        ) * dt

        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] *
            exposure_volume *
            env_trans_pars.rel_trans
        )

        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        effective_shedding = (
            environment.pars.transmission.shedding_rate / tyd.day2year
        ) * dt
        shedded_cfu = (
            self.rel_trans[self.infected] * self.infectiousness[self.infected]
        ).sum()
        current_level = (
            environment.sv.cfu_conc[ti] * environment.pars.volume +
            shedded_cfu * effective_shedding
        )
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp) ** module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        return np.array(module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids])

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        mean_arr = np.ones(uids.size)
        mean_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_mean_le
        mean_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        std_arr = np.zeros(uids.size)
        std_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_std_le
        std_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        p_response = 1.0 - (
            1.0 + cfu_dose * (
                (2.0**(1.0/self.pars.drc_alpha) - 1.0) / self.pars.drc_n50
            )
        )**(-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res.n_infected[ti] / n if n else 0.0
        res.new_infections[ti] = (
            np.count_nonzero(self.ti_prepatent == ti) +
            (self.n_initial_cases if ti == 0 else 0)
        )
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
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible, focusing on key child age thresholds.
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
    """
    Detect who crossed a given age anniversary between the last and current timestep.
    """
    reached_anniv = (
        ((sim.people.age - sim.dt) < age_anniversary) &
        (sim.people.age >= age_anniversary)
    )
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect which individuals have had a birthday in the past timestep.
    """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = (current_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Return a function that, given an age (scalar or array), retrieves the
    parameter value assigned to that age bin.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
--------------------------------------------------------------------------------

This refactored code replaces the old ss.BoolArr() and ss.FloatArr() classes with ss.State objects (dtype=bool or dtype=float), changes ss.bernoulli() to ss.distributions.Bernoulli(), ss.lognorm_ex(...) to ss.distributions.LogNormalEx(...), ss.constant(...) to ss.distributions.Constant(...), and so forth. A few minor updates like ss.warn(msg) → ss.logger.warning(msg) are also included, but otherwise the code retains the same logic and flow as the original. Adjust any additional details as needed based on your local starsim v2.2.0 installation.