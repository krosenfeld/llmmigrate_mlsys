
"""
Typhoid model compatible with starsim v2.2.0.
"""

import numpy as np
import sciris as sc
import starsim as ss
from starsim import DiseaseModule
import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum
from functools import partial
from pydantic import BaseModel, Field
from typing import Optional, Callable, List, Dict

ss_int_ = ss.dtypes.int

# Context-specific functions that can be used as parameters of the Typhoid module
__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


class TransmissionRoute:
    CONTACT = 0
    ENVIRONMENT = 1


class TyphoidParams(BaseModel):
    # Initial conditions and transmissibility beta
    init_prev: Optional[ss.Distribution] = ss.bernoulli(p=0.005)

    # NATURAL HISTORY PARAMETERS
    p_unexp2sus_6m: ss.Distribution = ss.bernoulli(p=0.14)
    p_unexp2sus_3y: ss.Distribution = ss.bernoulli(p=0.29)
    p_unexp2sus_6y: ss.Distribution = ss.bernoulli(p=0.61)
    
    p_unexp2sus: ss.Distribution = ss.bernoulli(p=lambda module, sim, uids: module.unexp2sus_prob_gauld2018(module, sim, uids))
    unexp2sus_saturation_age: float = 20.0
    unexp2sus_slope: float = 1.0

    prep_dur_dpars: Dict = tyu.load_dataset("prepatent_dur_dist_pars")
    prep_dur_fun: Callable = tyum.double_sigmoid_tanh
    dur_prep_dist: ss.Distribution = ss.lognorm_ex(mean=lambda m, s, uids: m.prepatent_mean_dur_function(m, s, uids),
                                                    stdev=lambda m, s, uids: m.prepatent_std_dur_function(m, s, uids))

    cfu_lo_me: float = 5_050_000.0
    cfu_me_hi: float = 55_000_000.0

    immunity_age_bins: List[float] = Field(default_factory=lambda: [0.75, 2.0, 5.0, 15.0, 125.0])
    immunity_fixed_dur: List[float] = Field(default_factory=lambda: [940.4, 240.9, 0.0, 0.0])
    immunity_decay: List[float] = Field(default_factory=lambda: [505.27, 505.27, 505.27, 505.27])
    immunity_max_acq_response: List[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])

    p_acute: ss.Distribution = ss.bernoulli(p=0.16)
    inf_dur_th_age: float = 30.0
    inf_dur_mean_le: float = 1.172
    inf_dur_std_le: float = 0.483
    inf_dur_mean_geq: float = 1.172
    inf_dur_std_geq: float = 0.788
    dur_inf_dist: ss.Distribution = ss.lognorm_ex(mean_func=lambda m, s, uids: m.inf_dur_mean(m, s, uids),
                                                  stdev_func=lambda m, s, uids: m.inf_dur_std(m, s, uids))

    dur_wait2treatment: ss.Distribution = ss.lognorm_ex(mean=2.33219066, stdev=0.5430)

    # Long-term stages
    p_cpg: float = 0.15
    d_chro: ss.Distribution = ss.bernoulli(p=lambda m, s, uids: m.chronic_gall_prob_function(m, s, uids))
    p_gall: Dict = tyu.load_dataset("gallstone_probs")
    p_rec: ss.Distribution = ss.bernoulli(p=0.0)
    dur_chro_dist: ss.Distribution = ss.constant(v=102.0)

    # Recovered
    dur_rec_dist: ss.Distribution = ss.constant(v=1.0)

    # Death
    p_death: ss.Distribution = ss.bernoulli(p=0.01)

    # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
    tai: float = 40_000.0
    tpri: float = 0.5
    tsri: float = 1.0
    tcri: float = 0.241
    tppi: float = 0.98
    drc_alpha: float = 0.175
    drc_n50: float = 1.11e6

    # ENVIRONMENT PARAMETERS
    has_environment: Optional[bool] = None
    transmission: Dict = Field(default_factory=lambda: {
        "env2ppl_p_inf": lambda m, s, uids: m.infection_prob_function_env(m, s, uids),
        "exposure2contact_rate": 1.0,
        "ppl2ppl_p_inf": lambda m, s, uids: m.infection_prob_function_contact(m, s, uids),
        "p_route": ss.uniform()
    })

    beta: Optional[Dict[str, List[float]]] = None


class Typhoid(DiseaseModule):
    """
    Typhoid disease module compatible with starsim v2.2.0.
    """

    def __init__(self, pars: Optional[Dict] = None, **kwargs):
        """Initialize the Typhoid module with parameters."""
        super().__init__()
        self.pars = TyphoidParams(**pars) if pars else TyphoidParams()
        self.pars = self.pars.copy(update=kwargs)
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / tyd.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay / tyd.days_per_year)
        self.imm_peak = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

        # Initialize states
        self.add_states(
            ss.StateBool("susceptible", default=False, label="Susceptible"),
            ss.StateBool("infected", default=False, label="Infectious"),
            ss.StateBool("unexposed", default=True, label="Unexposed"),
            ss.StateBool("prepatent", default=False, label="Prepatent"),
            ss.StateBool("acute", default=False, label="Acute"),
            ss.StateBool("subclinical", default=False, label="Subclinical"),
            ss.StateBool("chronic", default=False, label="Chronic"),
            ss.StateBool("recovered", default=False, label="Recovered/Been Infected"),
            ss.StateBool("infected_ever", default=False, label="Ever Infected"),

            ss.StateFloat("n_exposures", default=0.0, label="Number of Exposures"),
            ss.StateFloat("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.StateFloat("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.StateFloat("cfu_dose", default=0.0, label="CFU Dose"),
            ss.StateFloat("infectiousness", default=0.0, label="Infectiousness"),
            ss.StateFloat("n_infections", default=0.0, label="Number of Infections"),
            ss.StateFloat("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.StateFloat("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            ss.StateFloat("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.StateFloat("p_infc", default=0.0, label="Probability of Infection"),
            ss.StateFloat("p_route", default=0.0, label="Probability Route Draw"),
            ss.StateFloat("infc_origin", default=0.0, label="Origin of Infection"),

            ss.StateFloat("rel_sus", default=1.0, label="Relative Susceptibility"),
            ss.StateFloat("rel_trans", default=1.0, label="Relative Transmissibility"),

            ss.StateFloat("ti_infected", default=np.nan, label="Time of Infection"),
            ss.StateFloat("ti_susceptible", default=np.nan, label="Start of Susceptible State"),
            ss.StateFloat("ti_prepatent", default=np.nan, label="Start of Prepatent Stage"),
            ss.StateFloat("ti_subclinical", default=np.nan, label="Start of Subclinical Stage"),
            ss.StateFloat("ti_acute", default=np.nan, label="Start of Acute Stage"),
            ss.StateFloat("ti_seek_trtmnt", default=np.nan, label="Time to Seek Treatment"),
            ss.StateFloat("ti_chronic", default=np.nan, label="Start of Chronic Stage"),
            ss.StateFloat("ti_recovered", default=np.nan, label="Time of Recovery"),
            ss.StateFloat("ti_dead", default=np.nan, label="Time of Death"),
        )

    def init_pre(self, sim: ss.Sim):
        """Initialize objects and validate parameters before simulation run."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """Validate and set the beta parameter for transmission."""
        networks = self.sim.networks
        if networks and 'beta' not in self.pars.dict():
            errormsg = f'Disease {self.name} is missing beta; pars are: {list(self.pars.dict().keys())}'
            raise ss.KeyNotFoundError(errormsg)

        if self.pars.beta is None:
            self.pars.beta = 1.0 / self.sim.dt

        if sc.isnumber(self.pars.beta):
            beta = self.pars.beta
            self.pars.beta = {k: [beta, beta] for k in networks.keys()}
        elif isinstance(self.pars.beta, dict):
            for k, beta_vals in self.pars.beta.items():
                if sc.isnumber(beta_vals):
                    self.pars.beta[k] = [beta_vals, beta_vals]
        return

    def validate_environment(self):
        """Validate the presence of the environmental module."""
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        self.pars.has_environment = False
        if demographic_modules and environmental_key in demographic_modules:
            self.pars.has_environment = True
        else:
            ss.warn(f"{environmental_key} module not found. Running simulation without environmental transmission.")
        return

    def init_post(self):
        """
        Set initial values for all agent states and seed new cases if initial prevalence is provided.
        """
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std)
        of the distribution of prepatent durations.
        """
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
                    x_12=th1, x_23=th2)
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
        """Initialize Result objects."""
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
        """Check that there's a network for each beta key and map betas accordingly."""
        if isinstance(self.pars.beta, dict):
            self.pars.beta = {k.lower(): v for k, v in self.pars.beta.items()}

        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:
            for bkey, beta_vals in self.pars.beta.items():
                if bkey in netkeys:
                    betamap[bkey] = beta_vals
                else:
                    if not bkey.endswith('net'):
                        bkey += 'net'
                    if bkey in netkeys:
                        betamap[bkey] = beta_vals
                    else:
                        errormsg = f'No network for beta parameter "{bkey}"; available networks: {sc.strjoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    def update_death(self, uids):
        """Reset states for dead agents."""
        for state in [
            "susceptible",
            "infected",
            "prepatent",
            "acute",
            "subclinical",
            "chronic",
            "recovered",
        ]:
            setattr(self, state, getattr(self, state).set_false(uids))
            setattr(self, f"ti_{state}", np.nan, where=getattr(self, f"ti_{state}").uids in uids)
        self.unexposed = self.unexposed.set_false(uids)
        return

    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        """
        ti = self.sim.ti  # current timestep
        self.make_susceptible()

        # Update disease progression
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    # Transition Methods
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on probability.
        """
        never_exposed_uids = self.unexposed.uids
        susceptibility_probs = self.pars.p_unexp2sus.filter(self.sim, never_exposed_uids)
        to_susceptible = self.bernoulli(susceptibility_probs, never_exposed_uids)
        self.susceptible = self.susceptible.set_true(never_exposed_uids[to_susceptible])
        self.unexposed = self.unexposed.set_false(never_exposed_uids[to_susceptible])
        self.ti_susceptible = self.sim.ti.assign(to_susceptible)
        return

    def progress_to_prepatent(self, ti):
        """Progress agents to the prepatent stage."""
        susc2prep = self.prepatent & (self.ti_prepatent == ti)
        self.prepatent = self.prepatent.set_true(susc2prep.uids)
        self.susceptible = self.susceptible.set_false(susc2prep.uids)
        self.unexposed = self.unexposed.set_false(susc2prep.uids)
        self.infected = self.infected.set_true(susc2prep.uids)
        self.infected_ever = self.infected_ever.set_true(susc2prep.uids)
        self.n_infections += 1.0
        self.infectiousness = self.infectiousness.assign(susc2prep.uids, self.pars.tai * self.pars.tpri)
        return

    def progress_to_diseased(self, ti):
        """Handle progression from prepatent to acute or subclinical."""
        prep2acute = (self.prepatent & (self.ti_acute <= ti))
        self.acute = self.acute.set_true(prep2acute.uids)
        self.prepatent = self.prepatent.set_false(prep2acute.uids)
        self.infectiousness = self.infectiousness.assign(prep2acute.uids, self.pars.tai)

        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti))
        self.subclinical = self.subclinical.set_true(prep2subcl.uids)
        self.prepatent = self.prepatent.set_false(prep2subcl.uids)
        self.infectiousness = self.infectiousness.assign(prep2subcl.uids, self.pars.tai * self.pars.tsri)
        return

    def progress_to_chronic(self, ti):
        """Handle progression from acute or subclinical to chronic."""
        acu2chro = (self.acute & (self.ti_chronic <= ti))
        self.chronic = self.chronic.set_true(acu2chro.uids)
        self.acute = self.acute.set_false(acu2chro.uids)
        self.infectiousness = self.infectiousness.assign(acu2chro.uids, self.pars.tai * self.pars.tcri)

        sub2chro = (self.subclinical & (self.ti_chronic <= ti))
        self.chronic = self.chronic.set_true(sub2chro.uids)
        self.subclinical = self.subclinical.set_false(sub2chro.uids)
        self.infectiousness = self.infectiousness.assign(sub2chro.uids, self.pars.tai * self.pars.tcri)
        return

    def progress_to_dead(self, ti):
        """Handle deaths."""
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)
        return

    def progress_to_recovered(self, ti):
        """Handle recovery from acute or subclinical stages."""
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered = self.recovered.set_true(acu2rec)
        self.acute = self.acute.set_false(acu2rec)
        self.infected = self.infected.set_false(acu2rec)
        self.infectiousness = self.infectiousness.assign(acu2rec, 0.0)

        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered = self.recovered.set_true(sub2rec)
        self.subclinical = self.subclinical.set_false(sub2rec)
        self.infected = self.infected.set_false(sub2rec)
        self.infectiousness = self.infectiousness.assign(sub2rec, 0.0)
        return

    def progress_to_susceptible(self, ti):
        """Transition recovered agents back to susceptible."""
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible = self.susceptible.set_true(rec2suc)
        self.recovered = self.recovered.set_false(rec2suc)
        self.update_immunity(rec2suc)
        return

    # Duration Methods
    def get_prepatent_duration_by_exposure(self, uids):
        """Get durations in number of timesteps for prepatent stage."""
        dur_prep_days = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep_years = dur_prep_days * tyd.day2year
        return sc.randround(dur_prep_years / self.sim.dt).astype(int)

    def get_acute_duration_by_age(self, uids):
        """Duration of the acute stage."""
        dur_acu_days = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu_years = dur_acu_days * tyd.day2year
        return sc.randround(dur_acu_years / self.sim.dt).astype(int)

    def get_subclinical_duration_by_age(self, uids):
        """Duration of the subclinical stage."""
        dur_scl_days = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl_years = dur_scl_days * tyd.day2year
        return sc.randround(dur_scl_years / self.sim.dt).astype(int)

    def get_wait_duration(self, uids):
        """Determine how many days a person in the acute stage would wait before seeking treatment."""
        dur_wait_days = self.pars.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait_years = dur_wait_days * tyd.day2year
        return sc.randround(dur_wait_years / self.sim.dt).astype(int)

    def get_recovered_duration(self, uids):
        """Determine duration of the recovered state."""
        dur_rec_days = self.pars.dur_rec_dist.rvs(uids)  # in days
        dur_rec_years = dur_rec_days * tyd.day2year
        return sc.randround(dur_rec_years / self.sim.dt).astype(int)

    def get_chronic_duration(self, uids):
        """Determine duration of the chronic stage."""
        dur_chro_days = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_chro_years = dur_chro_days * tyd.day2year
        return sc.randround(dur_chro_years / self.sim.dt).astype(int)

    # Functional Methods
    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Returns a mean duration parameter based on the cfu_dose."""
        if uids is None:
            return np.array([])
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Returns a standard deviation duration parameter based on the cfu_dose."""
        if uids is None:
            return np.array([])
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Estimate the age-dependent probability of transitioning from
        unexposed to susceptible. From Gauld et al 2018, Fig. 2B.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        ages = sim.people.age[uids]
        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = ((p2 - p1) / (1.0 - p1))
        return p_sus

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Scale p_cpg using probability of having gallstones based on age and sex.
        """
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        sex_indices = sim.people.female[uids].astype(int)
        p_chro = module.pars.p_cpg * module.pars.p_gall[age_ints, sex_indices]
        return p_chro

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Use p_cpg directly as p_chro without gallstone scaling.
        """
        p_chro = module.pars.p_cpg
        return np.full(len(uids), p_chro)

    def will_become_chronic_carrier(self, uids):
        """Determine who will become a chronic carrier."""
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the natural history for every agent that has been infected.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        self.ti_prepatent.assign(uids, ti)
        self.ti_infected.assign(uids, ti)
        self.prepatent.set_true(uids)

        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Determine acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        self.ti_acute.assign(acute_uids, ti + dur_pre[np.isin(uids, acute_uids)])
        self.ti_subclinical.assign(subcl_uids, ti + dur_pre[np.isin(uids, subcl_uids)])

        # Treatment seeking
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt.assign(acute_uids, self.ti_acute[acute_uids] + dur_wait)

        # Chronic progression
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic.assign(acu2chro_uids, self.ti_acute[acute_uids] + dur_acu)

        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic.assign(scl2chro_uids, self.ti_subclinical[scl2chro_uids] + dur_scl)

        # Recovery from chronic
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(scl2chro_uids[p.p_rec.rvs(scl2chro_uids)])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered.assign(chro2rec_uids, self.ti_chronic[chro2rec_uids] + dur_chro)

        # Death from acute
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        dead_uids = can_die_uids[will_die]
        acu2rec_uids = can_die_uids[~will_die]

        # Recovery from subclinical
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        # Set recovery times
        dur_acu_rec = self.get_acute_duration_by_age(acu2rec_uids)
        self.ti_recovered.assign(acu2rec_uids, self.ti_acute[acu2rec_uids] + dur_acu_rec)

        dur_scl_rec = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered.assign(scl2rec_uids, self.ti_subclinical[scl2rec_uids] + dur_scl_rec)

        if len(dead_uids):
            dur_acu_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead.assign(dead_uids, self.ti_acute[dead_uids] + dur_acu_dead)

        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible.assign(will_recover_uids, self.ti_recovered[will_recover_uids] + dur_rec)
        return

    # Transmission Methods
    def make_new_cases(self):
        """Handle transmission of pathogens and who becomes infected."""
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """Handle multiple transmission routes sequentially."""
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle contact-based transmission.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            betas = betamap.get(nkey, [0.0, 0.0])
            edges = net.edges

            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            for src, trg, beta in zip(edges.p1, edges.p2, betas):
                if beta == 0:
                    continue

                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * ((self.pars.transmission['exposure2contact_rate'] / tyd.day2year) * dt)

                new_cases_bool = self.pars.transmission['ppl2ppl_p_inf'](trg)

                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), dtype=ss_int_, fill_value=i))

        if new_cases and sources:
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources = np.empty(0, dtype=int)
            networks = np.empty(0, dtype=int)

        if len(new_cases):
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi * 1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.CONTACT
        

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle environmental transmission.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        exposure_volume = 1.0 / n_agents
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Exposure
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        self.exposure_amount[susc_uids] = (env_trans_pars['env2ppl_p_inf'].rvs(susc_uids.size) / tyd.day2year) * dt
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        self.cfu_dose_per_exposure[susc_uids] = environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars['rel_trans']

        # Infection
        got_infected = trans_pars['env2ppl_p_inf'](susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = TransmissionRoute.ENVIRONMENT

        # Shedding
        effective_shedding = (env_trans_pars['shedding_rate'] / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding

        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    # Infection Probability Functions
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Calculate the probability of infection for the environmental route.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return p_infc

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Calculate the probability of infection for the contact route.
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return p_infc

    # Additional Functional Methods
    def update_immunity(self, uids):
        """
        Update susceptibility based on acquired immunity.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve: Calculate probability of infection based on CFU dose.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)) ** (-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        """Update simulation results."""
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res.n_infected[ti] / n_alive if n_alive > 0 else 0.0
        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (self.n_initial_cases if ti == 0 else 0.0)
        res.cum_infections[ti] = np.sum(res.new_infections[:ti + 1])
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = np.sum(res.new_acute[:ti + 1])
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = np.sum(res.new_deaths[:ti + 1])
        return


# Supporting Functions
def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.

    Args:
        module: a starsim (disease) Module
        sim: the starsim Sim object (fully initialized)
        uids: the uids of the eligible people

    Returns:
        p_sus (array): array of probabilities for every agent in uids.
    """
    p_sus = np.zeros(len(uids))

    # Santiago de Chile case
    _6m = 0.5  # age in years
    _3y = 3.0
    _6y = 6.0

    # Detect if individuals have reached their age anniversaries
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(len(uids[became_6m]))
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(len(uids[became_3y]))
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(len(uids[became_6y]))

    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who crossed a specific age_anniversary.

    Args:
        sim: the starsim Sim object
        age_anniversary: age in years to check

    Returns:
        mask (bool array): Boolean array indicating who crossed the age_anniversary.
    """
    reached_anniv = ((sim.people.age - sim.dt) < age_anniversary) & (sim.people.age >= age_anniversary)
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect who had their birthdays.

    Returns:
        mask (bool array): Boolean array indicating who had a birthday.
    """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = (current_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Args:
        age_bin_edges (np.ndarray): The edges of the age bins. Should be in ascending order.
        par_bin_values (np.ndarray): The parameter values assigned to each age bin.

    Returns:
        age_bin_function (callable): A function that takes an age and returns the parameter value.
    """

    def age_stratified_parameter(age):
        bin_indices = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_indices]

    return age_stratified_parameter
