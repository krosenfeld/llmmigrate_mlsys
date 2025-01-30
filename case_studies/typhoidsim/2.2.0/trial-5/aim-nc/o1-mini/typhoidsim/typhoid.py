
"""
Typhoid model compatible with starsim v2.2.0.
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
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function to represent the 3 levels of each prepatent duration distribution parameter as a continuous function
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU value to determine whether to use the 'low dose' or 'medium dose' parameters for prepatent duration distribution.
            cfu_me_hi=55_000_000.0,  # Threshold CFU value to determine whether to use the 'medium dose' or 'high dose' parameters for prepatent duration distribution.

            # IMMUNITY PARAMETERS
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],                # Age at vaccination bins
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],           # Duration of fixed immunity in days, one value per age bin
            immunity_decay=[505.27, 505.27, 505.27, 505.27],      # Decay time constant, in days, one value per age bin
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],       # Maximum protection at t=0 of receiving a vaccine

            # Infected/Diseased stage, (acute and subclinical)
            p_acute=ss.bernoulli(p=0.16),  # Prob of becoming acute
            # Age-dependent acute and subclinical duration distribution parameters
            inf_dur_th_age=30.0,     # Duration of clinically diagnosable cases (acute/subclinical) age threshold.
            inf_dur_mean_le=1.172,   # Acute/subclinical duration mean if age < age_threshold, in weeks.
            inf_dur_std_le=0.483,    # Acute/subclinical duration std if age < age_threshold, in weeks.
            inf_dur_mean_geq=1.172,  # Acute/subclinical duration mean if age >= age_threshold, in weeks.
            inf_dur_std_geq=0.788,   # Acute/subclinical duration std if age >= age_threshold, in weeks.
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),     # acute or subclinical duration, depends on age, expressed in weeks.
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # (Relative to acute onset) day of treatment-seeking for acute cases, in days.

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base prob of becoming chronic after subclinical or acute given gallstones. Same for female and male.
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Prob of becoming chronic carrier from acute or clinical infection modulated by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Prob of recovering from chronic state. Default 0 means everyone becomes a chronic carrier (duration of chronic state is infinite)
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks. 102 weeks is slightly over 2 years.

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.

            # Death
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Typhoid acute infectiousness
            tpri=0.5,      # Typhoid relative (to acute) prepatent infectiousness
            tsri=1.0,      # Typhoid relative (to acute) subclinic infectiousness
            tcri=0.241,    # Typhoid relative (to acute) chronic infectiousness
            tppi=0.98,     # Decrease in susceptibility per infection (exponential decrease)
            drc_alpha=0.175,  # Parameter in the Dose Response Curve to environmental exposure
            drc_n50=1.11e6,   # Parameter in the Dose Response Curve to environmental exposure

            # ENVIRONMENT PARAMETERS
            has_environment=None,
            # Transmission parameters
            transmission=ss.Pars(
                # Behavioural interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                # Behavioural interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # Probabilities updated for each agent based on interactions
                # Multiroute transmission
                p_route=ss.uniform()  # Placeholder for transmission route selection
            ),

             beta=None, # Placeholder for starsim's network beta parameter
        )
        self.update_pars(pars, **kwargs)

        # Parameterization of prepatent duration distribution parameters based on CFU dose
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay / typhoidsim.days_per_year)
        self.imm_peak = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
            # Infection life cycle states
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infectious"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),  # Naive and never exposed
            ss.BoolArr("prepatent", default=False, label="Prepatent"),  # Exposed state (incubation stage)
            ss.BoolArr("acute", default=False, label="急性"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # States that track immunity-related quantities or variables
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single Environmental Exposure Amount (CFUs)"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Track some probabilities; some are not used now but will become important in multi-route transmission
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),

            ss.FloatArr("rel_sus", default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative Transmissibility"),

            # States that track timing of events
            ss.FloatArr("ti_infected", label="Time of Infection"),
            ss.FloatArr("ti_susceptible", label="Start of Susceptible State"),
            ss.FloatArr("ti_prepatent", label="Start of Prepatent Stage"),
            ss.FloatArr("ti_subclinical", label="Start of Subclinical Stage"),
            ss.FloatArr("ti_acute", label="Start of Acute Stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.FloatArr("ti_chronic", label="Start of Chronic Stage"),
            ss.FloatArr("ti_recovered", label="Time of Recovery"),
            ss.FloatArr("ti_dead", label="Time of Death"),
        )

        # Define random number generators for making new cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

    def init_pre(self, sim):
        """Initialize objects and validate parameters before simulation run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation for beta.
        """
        networks = self.sim.networks
        if networks:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Typhoid does not use beta, set it to inverse of timestep to neutralize effect
                self.pars.beta = 1.0 / self.sim.dt

            # Apply beta to all networks
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]

    def init_post(self):
        """
        Set initial values for all agent states and seed new cases if initial
        prevalence is provided.
        """
        super().init_post()
        self.make_susceptible()

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0.0

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std) of
        the distribution of prepatent durations.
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
                x_23=th2
            ),
            partial(
                self.pars.prep_dur_fun,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1,
                x_23=th2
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
        Initialize Result objects.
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

    def _check_betas(self):
        """Check that there's a network for each beta key."""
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
                        errormsg = f'No network for beta parameter "{bkey}"; your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
        """
        Validate environment settings.
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules and environmental_key in demographic_modules:
            self.pars.has_environment = True
        else:
            self.pars.has_environment = False
            msg = f"{environmental_key} module not found. Running simulation without environmental transmission."
            ss.warn(msg)

    # Disease State Transitions
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on probability.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti  # Record when individuals became susceptible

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

    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        """
        ti = self.sim.ti  # Current timestep
        self.make_susceptible()

        # Handle disease state transitions
        self.progress_to_diseased(ti)   # Acute and subclinical transitions
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)

    # Disease Progression Methods
    def progress_to_prepatent(self, ti):
        susc2prep = self.prepatent & (self.ti_prepatent == ti)
        self.prepatent[susc2prep] = True
        self.susceptible[susc2prep] = False
        self.unexposed[susc2prep] = False
        self.infected[susc2prep] = True
        self.infected_ever[susc2prep] = True
        self.n_infections[susc2prep] += 1.0
        self.infectiousness[susc2prep] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        # Progress prepatent -> acute
        prep2acute = self.prepatent & (self.ti_acute <= ti)
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai

        # Progress prepatent -> subclinical
        prep2subcl = self.prepatent & (self.ti_subclinical <= ti)
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        # Progress acute -> chronic
        acu2chro = self.acute & (self.ti_chronic <= ti)
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # Progress subclinical -> chronic
        sub2chro = self.subclinical & (self.ti_chronic <= ti)
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        # Trigger deaths
        deaths = self.ti_dead <= ti
        if np.any(deaths):
            self.sim.people.request_death(deaths.uids)

    def progress_to_recovered(self, ti):
        # Handle acute recovery
        acu2rec = self.acute & (self.ti_recovered <= ti)
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        # Handle subclinical recovery
        sub2rec = self.subclinical & (self.ti_recovered <= ti)
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec] = False
        self.infectiousness[sub2rec] = 0.0

    def progress_to_susceptible(self, ti):
        # Transition recovered to susceptible
        rec2suc = self.recovered & (self.ti_susceptible <= ti)
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc] = False
        self.update_immunity(rec2suc.uids)

    # Duration Calculation Methods
    def get_prepatent_duration_by_exposure(self, uids):
        """Get durations in number of timesteps."""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep_years = dur_prep / tyum.days_per_year  # convert to years
        return sc.randround(dur_prep_years / dt).astype(int)  # convert to timesteps

    def get_acute_duration_by_age(self, uids):
        """Duration of the acute stage."""
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu_years = dur_acu / tyum.days_per_year  # convert to years
        return sc.randround(dur_acu_years / dt).astype(int)

    def get_subclinical_duration_by_age(self, uids):
        """Determine duration of the subclinical stage."""
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl_years = dur_scl / tyum.days_per_year  # convert to years
        return sc.randround(dur_scl_years / dt).astype(int)

    def get_wait_duration(self, uids):
        """Determine how many days a person in the acute stage would wait before seeking treatment."""
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait_years = dur_wait / tyum.days_per_year
        return sc.randround(dur_wait_years / dt).astype(int)

    def get_recovered_duration(self, uids):
        """Determine duration of the recovered state."""
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)  # duration in days
        dur_rec_years = dur_rec / tyum.days_per_year  # convert to years
        return sc.randround(dur_rec_years / dt).astype(int)

    def get_chronic_duration(self, uids):
        """
        Determine duration of chronic stage.
        """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week  # duration in days
        dur_chro_years = dur_chro / tyum.days_per_year  # convert to years
        return sc.randround(dur_chro_years / dt).astype(int)

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns a mean duration parameter for every agent based on the cfu_dose.
        Assumes the parameter will be used by a lognormal_ex distribution.
        """
        if uids is None:
            return np.array([])
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Returns a std duration parameter for every agent based on the cfu_dose.
        Assumes the parameter will be used by a lognormal_ex distribution.
        """
        if uids is None:
            return np.array([])
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """
        Default mechanism that defines the probability of moving from unexposed to susceptible.
        """
        return np.ones(len(uids))

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Estimate the age-dependent probability of transitioning from
        unexposed to susceptible based on Gauld et al 2018.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope = module.pars.unexp2sus_slope
        ages = sim.people.age[uids]
        p2 = tyum.sigmoid(ages, sat_age, slope)
        p1 = tyum.sigmoid(ages - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return np.clip(p_sus, 0, 1)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Scale p_cpg using probability of having gallstones by age and sex.
        """
        mpars = module.pars
        age_indices = tyu.digitize_ages_1yr(sim.people.age[uids])
        sex_indices = sim.people.female[uids].astype(int)
        p_chro = mpars.p_cpg * mpars.p_gall[age_indices, sex_indices]
        return p_chro

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        Use p_cpg directly as p_chro without considering gallstones.
        """
        return np.full(len(uids), module.pars.p_cpg)

    def will_become_chronic_carrier(self, uids):
        """Determine who will become a chronic carrier."""
        return self.pars.d_chro.rvs(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Define the natural history for every agent that has been infected.
        Set durations for each disease stage and transition times.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set initial states
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Set prepatent duration
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Determine acute and subclinical pathways
        acu_scl = p.p_acute.rvs(uids, size=len(uids))
        acute_uids = uids[acu_scl]
        subcl_uids = uids[~acu_scl]

        # Set transition times
        self.ti_acute[acute_uids] = ti + dur_pre
        self.ti_subclinical[subcl_uids] = ti + dur_pre

        # Set wait duration for acute cases
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Determine chronic carriers
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        # Set chronic transition times
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acute_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[subcl_uids] + dur_scl

        # Determine recovery for chronic carriers
        chro2rec_uids = np.concatenate([
            acu2chro_uids[p.p_rec.rvs(acu2chro_uids)],
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        ])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Deaths: From acute cases not becoming chronic
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        dead_uids = can_die_uids[will_die]
        if len(dead_uids):
            dur_acu_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu_dead

        acu2rec_uids = can_die_uids[~will_die]
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = np.concatenate([acu2rec_uids, scl2rec_uids, chro2rec_uids])

        # Set recovery times
        dur_rec_acu = self.get_acute_duration_by_age(acu2rec_uids)
        dur_rec_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_rec_acu
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_rec_scl

        # Set susceptible transition times
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec

    # Transmission Methods
    def make_new_cases(self):
        """
        Handle transmission of pathogens and determine who becomes infected.
        """
        self.make_new_cases_sequential()

    def make_new_cases_sequential(self):
        """
        Handle multiroute transmission sequentially.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()

    def make_new_cases_contact(self):
        """
        Handle transmission through contact networks.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not net.edges:
                continue

            nbetas = betamap[nkey]
            edges = net.edges

            rel_trans = self.rel_trans.asnew(self.infectious & self.rel_trans)

            p1, p2, beta = edges.p1, edges.p2, nbetas[0]

            if beta == 0:
                continue

            # Calculate response probability
            self.p_resp[self.ppl2ppl_targets] = (
                self.infectiousness[p1] / self.pars.tai
            ) * rel_trans[p1] * (self.pars.transmission.exposure2contact_rate / tyd.day2year * dt)

            # Determine infections
            new_infections_bool = self.pars.transmission.ppl2ppl_p_inf(self.ppl2ppl_targets)
            new_infections = self.ppl2ppl_targets[new_infections_bool]
            new_cases.append(new_infections)
            sources.append(p1[new_infections_bool])
            networks.append(np.full(new_infections_bool.sum(), i, dtype=ss_int_))

        if new_cases and sources:
            new_cases = np.concatenate(new_cases)
            sources = np.concatenate(sources)
            networks = np.concatenate(networks)
            unique_new_cases, indices = np.unique(new_cases, return_index=True)
            sources = sources[indices]
            networks = networks[indices]
        else:
            unique_new_cases = np.array([], dtype=int)
            sources = np.array([], dtype=int)
            networks = np.array([], dtype=int)

        if unique_new_cases.size:
            # Assign high dose for contact infections
            self.cfu_dose[unique_new_cases] = self.pars.cfu_me_hi * 1.1
            self.set_prognoses(unique_new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[unique_new_cases] = tyd.TransmissionRoute.CONTACT.value

        return unique_new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle transmission through the environment.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = self.sim.people.alive.sum()
        exposure_volume = 1.0 / n_agents
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Identify susceptible individuals
        susc = self.susceptible & (self.rel_sus > 0)
        susc_uids = susc.uids

        # Exposure: Increase cfu doses
        self.exposure_amount[susc_uids] = (
            (env_trans_pars.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate CFU dose per exposure
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Determine infections
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if new_cases.size:
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Infectious individuals shed into the environment
        effective_shedding = (env_trans_pars.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding

        # Update environmental concentration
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
        return np.clip(p_infc, 0, 1)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Calculate the probability of infection for the contact route.
        """
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.clip(p_infc, 0, 1)

    # Immunity Update
    def update_immunity(self, uids):
        """
        Update susceptibility based on acquired immunity following infection.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        # Potential place for waning immunity mechanisms
        return

    # Dose-Response Curve
    def drc(self, cfu_dose):
        """
        Dose-Response Curve to calculate probability of infection based on CFU dose.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)) ** (-self.pars.drc_alpha)
        return np.clip(p_response, 0, 1)

    # Results Update
    def update_results(self):
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n_alive = self.sim.people.alive.sum()
        res.prevalence[ti] = self.infected.sum() / n_alive if n_alive > 0 else 0.0
        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (self.n_initial_cases if ti == 0 else 0.0)
        res.cum_infections[ti] = res.new_infections[:ti+1].sum()
        res.new_susceptible[ti] = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        res.new_acute[ti] = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti] = res.new_acute[:ti+1].sum()
        res.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti] = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti] = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti] = res.new_deaths[:ti+1].sum()

def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible based on Gauld et al 2018.

    Args:
        module: starsim Disease Module
        sim: starsim Sim object
        uids: uids of eligible agents

    Returns:
        p_sus (np.ndarray): Probabilities for each agent in uids.
    """
    p_sus = np.zeros(len(uids))

    # Age thresholds in years
    age_thresholds = {
        '6m': 0.5,   # 6 months
        '3y': 3.0,   # 3 years
        '6y': 6.0    # 6 years
    }

    # Detect age anniversaries
    became_6m = _detect_age_anniversary(sim, age_thresholds['6m'])[uids]
    became_3y = _detect_age_anniversary(sim, age_thresholds['3y'])[uids]
    became_6y = _detect_age_anniversary(sim, age_thresholds['6y'])[uids]

    # Assign probabilities based on age milestones
    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(became_6m.sum()).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(became_3y.sum()).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(became_6y.sum()).astype(float)

    return np.clip(p_sus, 0, 1)

def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect agents who crossed a specific age_anniversary.

    Args:
        sim: starsim Sim object
        age_anniversary (float): Age threshold in years.

    Returns:
        np.ndarray: Boolean array indicating agents who reached the age threshold.
    """
    reached_anniv = ((sim.people.age - sim.dt) < age_anniversary) & (sim.people.age >= age_anniversary)
    return reached_anniv

def _detect_birthday(sim):
    """
    Detect agents who had their birthdays.

    Args:
        sim: starsim Sim object

    Returns:
        np.ndarray: Boolean array indicating agents who had a birthday.
    """
    prev_int_age = (sim.people.age - sim.dt).astype(int)
    current_int_age = sim.people.age.astype(int)
    had_bday = (current_int_age - prev_int_age) == 1
    return had_bday

def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Args:
        age_bin_edges (list or np.ndarray): The edges of the age bins.
        par_bin_values (list or np.ndarray): Parameter values for each age bin.

    Returns:
        callable: Function that maps age to parameter value.
    """
    age_bin_edges = np.array(age_bin_edges)
    par_bin_values = np.array(par_bin_values)

    def age_stratified_parameter(age):
        bin_indices = np.digitize(age, age_bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_indices]

    return age_stratified_parameter
