"""
Typhoid model adapted to starsim v2.2.0.
"""

import numpy as np
import sciris as sc

import starsim as ss
import starsim.distributions as ssd

import typhoidsim
import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

# Replace old "ss.dtypes.int" with a standard NumPy int (or another appropriate integer type)
ss_int_ = np.int64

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
        # Use new starsim.distributions classes where relevant
        self.default_pars(
            # INITIAL CONDITIONS AND TRANSMISSIBILITY
            init_prev=ssd.Bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed to susceptible
            p_unexp2sus_6m=ssd.Bernoulli(p=0.14),
            p_unexp2sus_3y=ssd.Bernoulli(p=0.29),
            p_unexp2sus_6y=ssd.Bernoulli(p=0.61),

            # Default mechanism for unexposed -> susceptible
            p_unexp2sus=ssd.Bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,     # Age after which 100% of people are susceptible
            unexp2sus_slope=1.0,              # Sigmoid slope parameter

            # Prepatent durations
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ssd.LognormalEx(
                mean=self.prepatent_mean_dur_function,
                stdev=self.prepatent_std_dur_function,
            ),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity/vaccination parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infection stages
            p_acute=ssd.Bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ssd.LognormalEx(mean=self.inf_dur_mean, stdev=self.inf_dur_std),
            dur_wait2treatment=ssd.LognormalEx(mean=2.33219066, stdev=0.5430),

            # Long-term (chronic)
            p_cpg=0.15,
            d_chro=ssd.Bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ssd.Bernoulli(p=0.0),
            dur_chro_dist=ssd.Constant(102.0),  # 102 weeks in days → ~2 years if the sim is multi-year
            dur_rec_dist=ssd.Constant(1.0),

            # Death
            p_death=ssd.Bernoulli(p=0.01),

            # IMMUNE SYSTEM
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # ENVIRONMENT
            has_environment=None,
            transmission=ss.Params(
                env2ppl_p_inf=ssd.Bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,  # per day
                ppl2ppl_p_inf=ssd.Bernoulli(p=self.infection_prob_function_contact),
                p_route=ssd.Uniform(),      # placeholder
            ),

            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Pre-compute partial functions for prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity and waning
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        # Create callables (uses a small helper function below)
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

        # Boolean and float states (use StateBool, StateFloat, etc. in starsim >= 2.0)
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
            ss.StateFloat("cfu_dose_per_exposure", default=0.0, label="Env CFUs per Exposure"),
            ss.StateFloat("cfu_dose", default=0.0, label="Exposure CFUs"),
            ss.StateFloat("infectiousness", default=0.0, label="Infectiousness"),
            ss.StateFloat("n_infections", default=0.0, label="Number of Infections"),
            ss.StateFloat("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.StateFloat("immunity_acquired", default=0.0, label="Acquired Immunity"),

            ss.StateFloat("p_resp", default=0.0, label="Probability of response"),
            ss.StateFloat("p_infc", default=0.0, label="Probability of Infection"),
            ss.StateFloat("p_route", default=0.0, label="Probability Route Draw"),
            ss.StateFloat("infc_origin", default=0.0, label="Origin of infection"),

            ss.StateFloat("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.StateFloat("rel_trans", default=1.0, label="Relative transmissibility"),

            # Time-of-event states
            ss.StateFloat("ti_infected", label="Time of infection"),
            ss.StateFloat("ti_susceptible", label="Start of susceptible state"),
            ss.StateFloat("ti_prepatent", label="Start of prepatent stage"),
            ss.StateFloat("ti_subclinical", label="Start of subclinical stage"),
            ss.StateFloat("ti_acute", label="Start of acute stage"),
            ss.StateFloat("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.StateFloat("ti_chronic", label="Start of chronic stage"),
            ss.StateFloat("ti_recovered", label="Time of recovery"),
            ss.StateFloat("ti_dead", label="Time of death"),
        )

        # Define random number generators (v2+ typically uses ss.random.raw)
        self.rng_target = ss.random.raw(name="target")
        self.rng_source = ss.random.raw(name="source")

        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """ Initialise objects and validate prior to simulation run """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """ Perform any parameter validation for inter-person contact networks """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if "beta" not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # For Typhoid, set beta to 1./dt so that net effect is ~1.0
                self.pars.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply this to all networks (bi-directionally)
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
        Set initial values for all agent states, and seed new cases if initial
        prevalence is provided.
        """
        # Move from unexposed -> susceptible where relevant
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std) of
        the distribution of prepatent durations, dependent on CFU dose.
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
            ),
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
        """Initialise results data series."""
        super().init_results()
        npts = self.sim.npts

        # In starsim v2.x, you might store these as TimeSeries or similar
        self.results += [
            ss.TimeSeries("prevalence", npts, dtype=float, scale=False, label="Prevalence"),
            ss.TimeSeries("new_infections", npts, dtype=ss_int_, scale=True, label="New Infections"),
            ss.TimeSeries("cum_infections", npts, dtype=ss_int_, scale=True, label="Cumulative Infections"),
            ss.TimeSeries("new_susceptible", npts, dtype=ss_int_, scale=True, label="New Susceptible"),
            ss.TimeSeries("new_prepatent", npts, dtype=ss_int_, scale=True, label="New Prepatent"),
            ss.TimeSeries("new_acute", npts, dtype=ss_int_, scale=True, label="New Acute"),
            ss.TimeSeries("cum_acute", npts, dtype=ss_int_, scale=True, label="Cumulative Acute"),
            ss.TimeSeries("new_subclinical", npts, dtype=ss_int_, scale=True, label="New Subclinical"),
            ss.TimeSeries("new_chronic", npts, dtype=ss_int_, scale=True, label="New Chronic"),
            ss.TimeSeries("new_recovered", npts, dtype=ss_int_, scale=True, label="New Recovered"),
            ss.TimeSeries("new_deaths", npts, dtype=ss_int_, scale=True, label="New Deaths"),
            ss.TimeSeries("cum_deaths", npts, dtype=ss_int_, scale=True, label="Cumulative Deaths"),
        ]
        return

    def _check_betas(self):
        """ Check that there's a network for each beta key """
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
                    # Attempt to match if 'net' is appended
                    if "net" not in bkey:
                        bkey += "net"
                    if bkey in netkeys:
                        betamap[bkey] = betapars[orig_bkey]
                    else:
                        errormsg = (
                            f'No network for beta parameter "{bkey}"; your beta should match '
                            f"network keys:\n{sc.newlinejoin(netkeys)}"
                        )
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
        """Validate presence of an environmental module if needed."""
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            try:
                if environmental_key in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                ss.logger.warn(
                    f"{environmental_key} module not found. "
                    "Running without environmental transmission."
                )
        return

    # Methods that handle transitions between key states
    def make_susceptible(self):
        """
        Move from 'unexposed' -> 'susceptible' based on p_unexp2sus,
        which can depend on age or other factors.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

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
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Update disease progression before new infections occur (i.e. handle
        transitions between states).
        """
        self.make_susceptible()  # unexp->sus based on age or other logic
        self.progress_to_diseased(self.sim.ti)
        self.progress_to_chronic(self.sim.ti)
        self.progress_to_recovered(self.sim.ti)
        self.progress_to_susceptible(self.sim.ti)
        self.progress_to_dead(self.sim.ti)
        return

    def progress_to_prepatent(self, ti):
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

    # Fetch durations
    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep *= tyd.day2year  # convert to years
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # days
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

    # Distribution parameter callables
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
        """Simple mechanism: everyone moves to susceptible."""
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """Age-based probability of unexposed → susceptible from Gauld et al. 2018."""
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """No gallstone modeling; direct p_cpg usage."""
        mpars = module.pars
        return np.array(mpars.p_cpg)

    def will_become_chronic_carrier(self, uids):
        """Determine who will become a chronic carrier."""
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the full natural history for each newly infected agent.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Mark new prepatent infections
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Prepatent duration for all new infections
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Decide who becomes acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Prepatent → acute
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]

        # Prepatent → subclinical
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # Time to seek treatment for acute
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Who becomes chronic from acute or subclinical?
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        # Set times for acute → chronic
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu

        # Set times for subclinical → chronic
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Who (among new carriers) eventually recovers?
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        )
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # From acute, who recovers vs who dies?
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # From subclinical, who recovers vs who becomes chronic we already assigned
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        # Time to non-chronic recovery
        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu

        dur_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl

        # Death
        dead_uids = can_die_uids[will_die]
        if dead_uids.size:
            dur_acu_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu_dead

        # Time to become susceptible again after recovered
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = (
            self.ti_recovered[will_recover_uids] + dur_rec
        )
        return

    # Transmission mechanics
    def make_new_cases(self):
        """Handle new infections via contact and environment (if any)."""
        self.make_new_cases_contact()
        self.make_new_cases_environmental()

    def make_new_cases_contact(self):
        """Contact-based transmission via network edges."""
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue  # no edges

            nbetas = betamap[nkey]
            edges = net.edges
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # Source→Target
            src, trg, beta_val = edges.p1, edges.p2, nbetas[0]
            if beta_val == 0:
                continue

            # Probability of “response” from contact
            self.p_resp[trg] = (
                (self.infectiousness[src] / self.pars.tai)
                * rel_trans[src]
                * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)
            )

            # Probability of infection, using ppl2ppl
            new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
            new_cases.append(trg[new_cases_bool])
            sources.append(src[new_cases_bool])
            networks.append(np.full(np.count_nonzero(new_cases_bool), ss_int_))

        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=ss_int_)
            sources = np.empty(0, dtype=ss_int_)
            networks = np.empty(0, dtype=ss_int_)

        if len(new_cases):
            # For contact infections, assume high-dose group
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Environmental route: susceptible individuals may receive a CFU dose from
        environment, then infected individuals shed back into environment.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        exposure_volume = 1.0 / max(n_agents, 1.0)
        environment = self.sim.demographics["environmentalpool"]
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        # Exposure from environment
        self.exposure_amount[susc_uids] = (
            environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size)
            / tyd.day2year
        ) * dt
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # CFU dose per exposure
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1]
            * exposure_volume
            * env_trans_pars.rel_trans
        )

        # Probability of infection
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding from infected to environment
        effective_shedding = (
            environment.pars.transmission.shedding_rate / tyd.day2year
        ) * dt
        shedded_cfu = (
            self.rel_trans[self.infected] * self.infectiousness[self.infected]
        ).sum()
        current_level = (
            environment.sv.cfu_conc[ti] * environment.pars.volume
            + shedded_cfu * effective_shedding
        )
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environmental route using a dose–response
        curve. Then combine across n_exposures.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** (
            module.n_exposures[uids]
        )
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """Simple contact-based probability: rel_sus * susceptibility * p_resp."""
        return np.array(module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids])

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """Age-dependent mean of infection duration."""
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        mean_arr = np.ones(uids.size)
        mean_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_mean_le
        mean_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """Age-dependent std of infection duration."""
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        std_arr = np.zeros(uids.size)
        std_arr[sim.people.age[uids] < th_age] = module.pars.inf_dur_std_le
        std_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        """Update susceptibility from acquired immunity after repeated infections."""
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose–response curve: P(response) = 1 - [1 + cfu_dose*(2^(1/α)-1)/N50]^(-α).
        """
        return 1.0 - (
            1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)
        ) ** (-self.pars.drc_alpha)

    def update_results(self):
        """Update the recorded results at each time step."""
        super().update_results()
        res = self.results
        ti = self.sim.ti
        alive_count = np.count_nonzero(self.sim.people.alive)

        # Standard naming consistent with self.results definitions
        res["prevalence"][ti] = res["n_infected"][ti] / alive_count if alive_count else 0
        init_infs = self.n_initial_cases if ti == 0 else 0
        res["new_infections"][ti] = np.count_nonzero(self.ti_prepatent == ti) + init_infs
        res["cum_infections"][ti] = np.sum(res["new_infections"][: ti + 1])
        res["new_susceptible"][ti] = np.count_nonzero(self.ti_susceptible == ti)
        res["new_prepatent"][ti] = np.count_nonzero(self.ti_prepatent == ti)
        res["new_acute"][ti] = np.count_nonzero(self.ti_acute == ti)
        res["cum_acute"][ti] = np.sum(res["new_acute"][: ti + 1])
        res["new_subclinical"][ti] = np.count_nonzero(self.ti_subclinical == ti)
        res["new_chronic"][ti] = np.count_nonzero(self.ti_chronic == ti)
        res["new_recovered"][ti] = np.count_nonzero(self.ti_recovered == ti)
        res["new_deaths"][ti] = np.count_nonzero(self.ti_dead == ti)
        res["cum_deaths"][ti] = np.sum(res["new_deaths"][: ti + 1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    As in the original: define discrete ages (6m, 3y, 6y) at which a proportion
    of unexposed children become susceptible.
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
    Detect people who just crossed a certain age (float) boundary during last step.
    """
    return ((sim.people.age - sim.dt) < age_anniversary) & (sim.people.age >= age_anniversary)


def _detect_birthday(sim):
    """
    Detect people who turned one year older this step. Only relevant if dt <= 1.
    """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    return (current_int_age.astype(int) - prev_int_age.astype(int)) == 1


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Return a callable that picks parameter values given an age, based on age bin.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter