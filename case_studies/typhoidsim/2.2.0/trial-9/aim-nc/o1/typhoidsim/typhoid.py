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


# The disease module
__all__ = ["Typhoid"]
# Context-specific functions that can be used as parameters of the Typhoid module
__all__ += ["unexp2sus_childhood_prob_function_gauld2018",]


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
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion of never exposed/completely immune population at 6 months that moves to susceptible state
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion of never exposed/completely immune population at 3 years that moves to susceptible state
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion of never exposed/completely immune population at 6 years that moves to susceptible state

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% of people are susceptible to exposure
            unexp2sus_slope=1.0,              # Slope of the sigmoid function (slope > -0.5), determines the proportion of people aged X who will be in the susceptible state

            # Prepatent stage, the parameters of the distribution of durations is CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters, in days. Stratified in 3 levels (low, medium and high)
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as s continous function
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' (for cfu_dose <= cfu_lo_me) or 'medium dose'  (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether  to use the 'medium dose' (for cfu_dose <= cfu_me_hi) or 'high dose' (cfu_dose > cfu_lo_me) mean & std duration parameters for prepatent duration distribution.

            # NOTE: still undecided whether these pars should be here, or as part of interventions/vaccination_with_waning
            immunity_age_bins = [0.75, 2.0, 5.0, 15.0, 125.0],                # Age at vaccination bins
            immunity_fixed_dur= [940.4, 240.9, 0.0, 0.0],           # Duration of fixed immunity in days, one value per age bin of interest
            immunity_decay    = [505.27, 505.27, 505.27, 505.27],   # Decay time constant, in days, one value per age bin of interest
            immunity_max_acq_response = [1.0, 1.0, 1.0, 1.0],       # Maximum protection at t=0 of receiving a vaccine

            # Infected/Diseased stage, (acute and sublinical)
            p_acute=ss.bernoulli(p=0.16),  # Prob of becoming acute
            # Age-dependent acute and subclincial duration distribution parameters
            inf_dur_th_age=30.0,     # Duration of clinically diagnosable cases (acute/subclinical) age threshold.
            # For people aged less than threshold
            inf_dur_mean_le=1.172,   # Acute/subclinical duration mean if age < age_threshold, in weeks.
            inf_dur_std_le=0.483,    # Acute/subclinical duration std  if age < age_threshold, in weeks.
            # For people aged threshold value and over
            inf_dur_mean_geq=1.172,  # Acute/subclinical duration mean if age >= age_threshold, in weeks.
            inf_dur_std_geq=0.788,   # Acute/subclinical duration std if age  >= age_threshold, in weeks.
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),     #  acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base prob of becoming chronic after subclinical or acute given gallstones.
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Prob of becoming chronic carrier from acute or clinical infection modulated by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Prob of recovering from chronic state. Default 0 means indefinite chronic state
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks. 102 weeks is ~2 years

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.

            # Death
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Typhoid acute infectiousness; ~ # CFU
            tpri=0.5,      # Typhoid relative (to acute) prepatent infectiousness
            tsri=1.0,      # Typhoid relative (to acute) subclinic infectiousness
            tcri=0.241,    # Typhoid relative (to acute) chronic infectiousness
            tppi=0.98,     # Decrease in susceptibility per infection (exponential decrease)
            drc_alpha=0.175,  # parameter in the Dose Response Curve
            drc_n50=1.11e6,   # parameter in the Dose Response Curve

            # ENVIRONMENT PARAMETERS
            has_environment=None,
            # Transmission parameters
            transmission=ss.Pars(
                # Behavioural interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                # Behavioural interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # Probability function updated for each agent
                # Multiroute transmission
                p_route=ss.uniform()  # Currently unused
            ),

            # Note: Typhoid does not use beta in the same sense as many other diseases,
            # but starSim's networks expect it. We will set it to dt later so that
            # the effective value is 1.0 per time step.
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Parametrization of prepatent duration distribution parameters (mean and std are functions of CFU dose)
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak        =  stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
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

            # Immunity-related variables
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Exposure CFUs"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure amount (CFUs)"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Probabilities
            ss.FloatArr("p_resp", default=0.0, label="Probability of response to infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of infection"),

            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),

            # Timing of events
            ss.FloatArr("ti_infected", label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Start of susceptible state"),
            ss.FloatArr("ti_prepatent", label="Start of prepatent stage"),
            ss.FloatArr("ti_subclinical", label="Start of subclinical stage"),
            ss.FloatArr("ti_acute", label="Start of acute stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic", label="Start of chronic stage"),
            ss.FloatArr("ti_recovered", label="Time of recovery"),
            ss.FloatArr("ti_dead", label="Time of death"),
        )

        # Define random number generators for new infections, etc.
        self.rng_target = ss.get_raw_rng('target')
        self.rng_source = ss.get_raw_rng('source')

        self.n_initial_cases = None
        return

    def initialize(self, sim):
        """
        Called by starSim before simulation run begins (replaces init_pre).
        """
        super().initialize(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def finalize_init(self):
        """
        Called by starSim after all modules' initialize() have been called
        (replaces init_post). Sets initial values for agent states, seeds new
        cases if initial prevalence is provided, etc.
        """
        # NOTE: Typhoid assumes that all individuals start in an "unexposed"
        # state and then may move to susceptible based on p_unexp2sus.
        self.make_susceptible()

        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)  # Trigger the prepatent stage
            self.n_initial_cases = len(initial_cases)
        return

    def validate_beta(self):
        """
        Validate that beta parameters match the networks, and set them up as needed.
        """
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:

            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; available pars: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Cancel out the effect by making beta_per_dt = 1.0
                self.pars.beta = 1./self.sim.dt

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
        Validate environment presence and log a warning if absent.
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
                ss.logger.warning(msg)
        return

    # Methods that handle transitions
    def make_susceptible(self):
        """
        People are born into an unexposed state and move to susceptible
        with probability p_unexp2sus. This can be age- or context-specific.
        """
        never_exposed = (self.unexposed).uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Reset states for dead agents.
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
        Called before infection is propagated: update disease progression,
        handle transitions between states.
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
        """
        Transition susceptible to prepatent; set up infected states.
        """
        susc2prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[susc2prep] = True
        self.susceptible[susc2prep] = False
        self.unexposed[susc2prep] = False
        self.infected[susc2prep] = True
        self.infected_ever[susc2prep] = True
        self.n_infections[susc2prep] += 1.0
        self.infectiousness[susc2prep] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        """
        Transition prepatent -> acute/subclinical.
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
        Transition acute/subclinical -> chronic.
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
        Trigger acute/subclinical deaths at ti_dead.
        """
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)

    def progress_to_recovered(self, ti):
        """
        Transition acute/subclinical -> recovered.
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
        Transition recovered to susceptible.
        """
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc] = False
        self.update_immunity(rec2suc)

    def get_prepatent_duration_by_exposure(self, uids):
        """
        Return durations in number of timesteps for the prepatent stage.
        """
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # days
        dur_prep *= tyd.day2year  # convert to years
        return sc.randround(dur_prep / dt)

    def get_acute_duration_by_age(self, uids):
        """
        Duration of the acute stage by age.
        """
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # days
        dur_acu *= tyd.day2year  # years
        return sc.randround(dur_acu / dt)

    def get_subclinical_duration_by_age(self, uids):
        """
        Duration of subclinical stage by age.
        """
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # days
        dur_scl *= tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        """
        How many days until acute-stage individuals seek treatment.
        """
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait *= tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        """
        Duration of the recovered state in timesteps.
        """
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)  # days
        dur_rec *= tyd.day2year  # years
        return sc.randround(dur_rec / dt)

    def get_chronic_duration(self, uids):
        """
        Duration of chronic state in timesteps.
        """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week  # days
        dur_chro *= tyd.day2year
        return sc.randround(dur_chro / dt)

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Return per-agent mean prepatent duration (lognormal parameter).
        """
        if uids is None:
            mu = []
        else:
            mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
        return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Return per-agent std dev prepatent duration (lognormal parameter).
        """
        if uids is None:
            std = []
        else:
            std = module.partial_prep_dur_std(module.cfu_dose[uids])
        return np.array(std)

    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """
        Default function that sets everyone to susceptible.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-dependent probability of transitioning from unexposed to susceptible
        following Gauld et al. (2018).
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        p2      = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1      = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1)/(1.0 - p1)
        return np.array(p_sus)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Scale chronic carrier probability by gallstone prevalence.
        """
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        If gallstone probabilities are not used, revert to a simple p_cpg value.
        """
        return np.array([module.pars.p_cpg]*len(uids))

    def will_become_chronic_carrier(self, uids):
        """
        Return subset of UIDs who become chronic carriers.
        """
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the durations/paths for each newly infected agent (acute/subclinical/chronic).
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Who becomes acute vs. subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Prepatent => acute or subclinical
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # Time to seek treatment
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Chronic carriers
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Agents who recover from chronic
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        )
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Death / recovery for acute non-chronic
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Subclinical who recover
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
        Main entry point for new infections. May encompass multiple routes.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()

    def make_new_cases_contact(self):
        """
        Direct contact route: map edges (source->target) to new infections.
        """
        new_cases = []
        sources = []
        networks_seen = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                break

            nbetas = betamap[nkey]
            edges = net.edges

            # Relative Transmissibility
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # direction: p1 -> p2
            src, trg, beta = edges.p1, edges.p2, nbetas[0]
            if beta == 0:
                continue

            # Probability of infection
            self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * (
                (self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt
            )
            new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)

            newly_infected = trg[new_cases_bool]
            new_cases.append(newly_infected)
            sources.append(src[new_cases_bool])
            networks_seen.append(np.full(np.count_nonzero(new_cases_bool), fill_value=i, dtype=int))

        # Merge new cases from all edges
        if len(new_cases) and len(sources):
            new_cases = ss.uids.concat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.concat(sources)[inds]
            networks_seen = np.concatenate(networks_seen)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources = np.empty(0, dtype=int)
            networks_seen = np.empty(0, dtype=int)

        # Set up infected states
        if len(new_cases):
            # In contact route, treat all as high-dose exposure
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks_seen

    def make_new_cases_environmental(self):
        """
        Environmental route: Individuals exposed to a shared environment.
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

        # Susceptible UIDs
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        # Expose them
        self.exposure_amount[susc_uids] = (
            (environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Probability of infection from environment
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding to environment
        effective_shedding = (
            (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        )
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = (
            environment.sv.cfu_conc[ti] * environment.pars.volume
            + shedded_cfu * effective_shedding
        )
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection for environmental route using dose-response curve.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection for direct/contact route.
        """
        return np.array(module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids])

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-dependent mean of acute/subclinical stage durations.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        mean_arr = np.ones(uids.size)
        mean_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_mean_le
        mean_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent std dev of acute/subclinical stage durations.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        std_arr = np.zeros(uids.size)
        std_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_std_le
        std_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        """
        Update susceptibility after repeated infections (tppi).
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-response curve for S. typhi.
        """
        numerator = cfu_dose * ((2.0**(1.0/self.pars.drc_alpha) - 1.0)/self.pars.drc_n50)
        p_response = 1.0 - (1.0 + numerator)**(-self.pars.drc_alpha)
        return p_response

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate the distribution parameters for prepatent durations
        given CFU dose thresholds.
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

    def _check_betas(self):
        """
        Ensure there's a matching network for each beta key.
        """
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
                        bkey_net = bkey + 'net'
                    else:
                        bkey_net = bkey
                    if bkey_net in netkeys:
                        betamap[bkey_net] = betapars[orig_bkey]
                    else:
                        errormsg = (
                            f'No network for beta parameter "{bkey}"; beta keys must match networks:\n'
                            f'{sc.newlinejoin(netkeys)}'
                        )
                        raise ValueError(errormsg)
        return betamap

    def init_results(self):
        """
        Set up Result objects to track disease stats.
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

    def update_results(self):
        """
        Called each timestep to record results into self.results.
        """
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res.n_infected[ti] / n if n else 0
        base_infections = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            base_infections += self.n_initial_cases
        res.new_infections[ti] = base_infections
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


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Use discrete age cutoffs (6 months, 3 years, 6 years) to transition
    from unexposed -> susceptible with specified probabilities.
    """
    p_sus = np.zeros(len(uids))
    _6m = 0.5  # in years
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
    Detect those who have just reached age_anniversary this timestep.
    """
    return (
        ((sim.people.age - sim.dt) < age_anniversary)
        & (sim.people.age >= age_anniversary)
    )


def _detect_birthday(sim):
    """
    Detect who had birthdays. Assumes the time step dt is ≤ 1.
    """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    return (current_int_age.astype(int) - prev_int_age.astype(int)) == 1


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Given arrays of edges and values, return a function that
    maps each age to the corresponding value.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter