
"""
Typhoid model updated for StarSim v2.2.0.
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


class Typhoid(ss.modules.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__(*args, **kwargs)
        self.default_pars = ss.Pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.Distribution(type='bernoulli', p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.Distribution(type='bernoulli', p=0.14),  # Proportion at 6 months
            p_unexp2sus_3y=ss.Distribution(type='bernoulli', p=0.29),  # Proportion at 3 years
            p_unexp2sus_6y=ss.Distribution(type='bernoulli', p=0.61),  # Proportion at 6 years

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.Distribution(type='bernoulli', p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% are susceptible
            unexp2sus_slope=1.0,              # Slope of the sigmoid function

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent parameters
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function for prepatent duration
            dur_prep_dist=ss.Distribution(
                type='lognorm_ex',
                mean=self.prepatent_mean_dur_function,
                stdev=self.prepatent_std_dur_function
            ),

            cfu_lo_me=5_050_000.0,   # Low dose threshold
            cfu_me_hi=55_000_000.0,  # Medium dose threshold

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],                # Age bins for vaccination
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],                     # Fixed immunity duration in days
            immunity_decay=[505.27, 505.27, 505.27, 505.27],                # Decay time constant in days
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],                # Max protection from vaccine

            # Infected/Diseased stage
            p_acute=ss.Distribution(type='bernoulli', p=0.16),  # Probability of becoming acute
            inf_dur_th_age=30.0,     # Age threshold for duration
            inf_dur_mean_le=1.172,   # Mean duration if age < threshold (weeks)
            inf_dur_std_le=0.483,    # Std duration if age < threshold (weeks)
            inf_dur_mean_geq=1.172,  # Mean duration if age >= threshold (weeks)
            inf_dur_std_geq=0.788,   # Std duration if age >= threshold (weeks)
            dur_inf_dist=ss.Distribution(
                type='lognorm_ex',
                mean=self.inf_dur_mean,
                stdev=self.inf_dur_std
            ),
            dur_wait2treatment=ss.Distribution(
                type='lognorm_ex', mean=2.33219066, stdev=0.5430
            ),  # Days to treatment

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base prob of becoming chronic
            d_chro=ss.Distribution(
                type='bernoulli', p=self.chronic_gall_prob_function
            ),    # Prob of becoming chronic
            p_gall=tyu.load_dataset("gallstone_probs"),    # Gallstone probability
            p_rec=ss.Distribution(type='bernoulli', p=0.0),           # Recovery probability
            dur_chro_dist=ss.Distribution(type='constant', v=102.0),  # Chronic duration in weeks

            # Recovered
            dur_rec_dist=ss.Distribution(type='constant', v=1.0),  # Recovered duration in days

            # Death
            p_death=ss.Distribution(type='bernoulli', p=0.01),   # Death probability

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Acute infectiousness
            tpri=0.5,      # Prepatent infectiousness relative to acute
            tsri=1.0,      # Subclinical infectiousness relative to acute
            tcri=0.241,    # Chronic infectiousness relative to acute
            tppi=0.98,     # Decrease in susceptibility per infection
            drc_alpha=0.175,  # Dose Response Curve alpha
            drc_n50=1.11e6,   # Dose Response Curve N50

            # ENVIRONMENT PARAMETERS
            has_environment=None,

            # Transmission parameters
            transmission=ss.Pars(
                env2ppl_p_inf=ss.Distribution(
                    type='bernoulli', p=self.infection_prob_function_env
                ),
                exposure2contact_rate=1.0,  # Daily number of exposures
                ppl2ppl_p_inf=ss.Distribution(
                    type='bernoulli', p=self.infection_prob_function_contact
                ),
                p_route=ss.Distribution(type='uniform')  # Transmission route selection
            ),

            beta=None,  # Placeholder for beta
        )
        self.parameters.update(pars, **kwargs)

        # Precompute functions
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.parameters.immunity_age_bins = sc.promotetoarray(self.parameters.immunity_age_bins)
        self.parameters.immunity_fixed_dur = sc.promotetoarray(self.parameters.immunity_fixed_dur)
        self.parameters.immunity_decay = sc.promotetoarray(self.parameters.immunity_decay)
        self.parameters.immunity_max_acq_response = sc.promotetoarray(self.parameters.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.parameters.immunity_age_bins,
            self.parameters.immunity_fixed_dur / typhoidsim.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.parameters.immunity_age_bins,
            self.parameters.immunity_decay / typhoidsim.days_per_year
        )
        self.imm_peak = stratify_parameter_by_age(
            self.parameters.immunity_age_bins,
            self.parameters.immunity_max_acq_response
        )

        # Boolean and Float states
        self.states = {
            # Infection life cycle states
            "susceptible": ss.states.BoolArr(default=False, label="Susceptible"),
            "infected": ss.states.BoolArr(default=False, label="Infectious"),
            "unexposed": ss.states.BoolArr(default=True, label="Unexposed"),
            "prepatent": ss.states.BoolArr(default=False, label="Prepatent"),
            "acute": ss.states.BoolArr(default=False, label="Acute"),
            "subclinical": ss.states.BoolArr(default=False, label="Subclinical"),
            "chronic": ss.states.BoolArr(default=False, label="Chronic"),
            "recovered": ss.states.BoolArr(default=False, label="Recovered/Been Infected"),
            "infected_ever": ss.states.BoolArr(default=False, label="Ever Infected"),

            # Immunity-related states
            "n_exposures": ss.states.FloatArr(default=0.0, label="Number of Exposures"),
            "exposure_amount": ss.states.FloatArr(default=0.0, label="Exposure Amount"),
            "cfu_dose_per_exposure": ss.states.FloatArr(default=0.0, label="CFU Dose per Exposure"),
            "cfu_dose": ss.states.FloatArr(default=0.0, label="CFU Dose"),     
            "infectiousness": ss.states.FloatArr(default=0.0, label="Infectiousness"),
            "n_infections": ss.states.FloatArr(default=0.0, label="Number of Infections"),
            "susceptibility": ss.states.FloatArr(default=1.0, label="Susceptibility Level"),
            "immunity_acquired": ss.states.FloatArr(default=0.0, label="Acquired Immunity Level"),

            # Probabilities
            "p_resp": ss.states.FloatArr(default=0.0, label="Probability of Response"),
            "p_infc": ss.states.FloatArr(default=0.0, label="Probability of Infection"),
            "p_route": ss.states.FloatArr(default=0.0, label="Probability Route Draw"),
            "infc_origin": ss.states.FloatArr(label="Origin of Infection"),

            "rel_sus": ss.states.FloatArr(default=1.0, label="Relative Susceptibility"),
            "rel_trans": ss.states.FloatArr(default=1.0, label="Relative Transmissibility"),

            # Timing states
            "ti_infected": ss.states.FloatArr(label="Time of Infection"),
            "ti_susceptible": ss.states.FloatArr(label="Start of Susceptible State"),
            "ti_prepatent": ss.states.FloatArr(label="Start of Prepatent Stage"),
            "ti_subclinical": ss.states.FloatArr(label="Start of Subclinical Stage"),
            "ti_acute": ss.states.FloatArr(label="Start of Acute Stage"),
            "ti_seek_trtmnt": ss.states.FloatArr(label="Time to Seek Treatment"),
            "ti_chronic": ss.states.FloatArr(label="Start of Chronic Stage"),
            "ti_recovered": ss.states.FloatArr(label="Time of Recovery"),
            "ti_dead": ss.states.FloatArr(label="Time of Death"),
        }

        # Register states with the module
        for state in self.states.values():
            self.add_state(state)

        # Define random number generators for make_new_cases
        self.rng_target = ss.rng.Raw("target")
        self.rng_source = ss.rng.Raw("source")

        self.n_initial_cases = None

    def init_pre(self, sim):
        """ Initialize objects and validate parameters before simulation run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation
        """
        networks = self.sim.networks
        if networks and len(networks) > 0:

            if 'beta' not in self.parameters:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.parameters.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.parameters.beta is None:
                # Typhoid does not use beta, set to 1 per time step
                self.parameters.beta = 1.0 / self.sim.dt

            # If beta is a scalar, apply to all networks bi-directionally
            if sc.isnumber(self.parameters.beta):
                β = self.parameters.beta
                self.parameters.beta = {k: [β, β] for k in networks.keys()}

            # If beta is a dict, ensure bi-directionality
            elif isinstance(self.parameters.beta, dict):
                for k, β in self.parameters.beta.items():
                    if sc.isnumber(β):
                        self.parameters.beta[k] = [β, β]
        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if initial
        prevalence is provided.
        """
        # Move individuals from unexposed to susceptible based on probability
        self.make_susceptible()

        if self.parameters.init_prev is None:
            self.n_initial_cases = 0
            return

        # Seed initial cases based on initial prevalence
        initial_cases = self.parameters.init_prev.filter(
            self.states["susceptible"].uids
        )
        self.set_prognoses(initial_cases)
        self.progress_to_prepatent(self.sim.ti)  # Incubation period
        self.n_initial_cases = len(initial_cases)
        return

    def prepare_partial_prep_funs(self):
        """
        Prepare functions for prepatent duration parameters based on CFU dose.
        """
        from functools import partial

        th1 = self.parameters.cfu_lo_me
        th2 = self.parameters.cfu_me_hi
        pdpars = self.parameters.prep_dur_dpars

        return (
            partial(
                self.parameters.prep_dur_fun,
                l1=pdpars["mean_dur"]["lo"],
                l2=pdpars["mean_dur"]["me"],
                l3=pdpars["mean_dur"]["hi"],
                x_12=th1,
                x_23=th2,
            ),
            partial(
                self.parameters.prep_dur_fun,
                l1=pdpars["std_dur"]["lo"],
                l2=pdpars["std_dur"]["me"],
                l3=pdpars["std_dur"]["hi"],
                x_12=th1,
                x_23=th2,
            ),
        )

    @property
    def infectious(self):
        return self.states["infected"]

    @property
    def asymptomatic(self):
        return (
            self.states["prepatent"]
            | self.states["subclinical"]
            | self.states["chronic"]
        )

    @property
    def symptomatic(self):
        return self.states["acute"]

    def init_results(self):
        """
        Initialize Result objects for tracking simulation outputs.
        """
        super().init_results()
        npts = self.sim.npts
        self.results += [
            ss.Result(
                self.name, "prevalence", npts, dtype=float, scale=False, label="Prevalence"
            ),
            ss.Result(
                self.name, "new_infections", npts, dtype=int, scale=True, label="New Infections"
            ),
            ss.Result(
                self.name, "cum_infections", npts, dtype=int, scale=True, label="Cumulative Infections"
            ),
            ss.Result(
                self.name, "new_susceptible", npts, dtype=int, scale=True, label="New Susceptible"
            ),
            ss.Result(
                self.name, "new_prepatent", npts, dtype=int, scale=True, label="New Prepatent"
            ),
            ss.Result(
                self.name, "new_acute", npts, dtype=int, scale=True, label="New Acute"
            ),
            ss.Result(
                self.name, "cum_acute", npts, dtype=int, scale=True, label="Cumulative Acute"
            ),
            ss.Result(
                self.name, "new_subclinical", npts, dtype=int, scale=True, label="New Subclinical"
            ),
            ss.Result(
                self.name, "new_chronic", npts, dtype=int, scale=True, label="New Chronic"
            ),
            ss.Result(
                self.name, "new_recovered", npts, dtype=int, scale=True, label="New Recovered"
            ),
            ss.Result(
                self.name, "new_deaths", npts, dtype=int, scale=True, label="New Dead"
            ),
            ss.Result(
                self.name, "cum_deaths", npts, dtype=int, scale=True, label="Cumulative Dead"
            ),
        ]
        return

    def _check_betas(self):
        """ Check that there's a network for each beta key """
        if isinstance(self.parameters.beta, dict):
            self.parameters.beta = {k.lower(): v for k, v in self.parameters.beta.items()}

        betamap = sc.objdict()
        netkeys = list(self.sim.networks.keys())
        if netkeys:
            for bkey, β in self.parameters.beta.items():
                if bkey in netkeys:
                    betamap[bkey] = β
                else:
                    if not bkey.endswith('net'):
                        bkey += 'net'
                    if bkey in netkeys:
                        betamap[bkey] = β
                    else:
                        errormsg = (
                            f'No network for beta parameter "{bkey}"; '
                            f'your beta should match network keys:\n{sc.newlinejoin(netkeys)}'
                        )
                        raise ValueError(errormsg)
        return betamap

    def validate_environment(self):
        """
        Validate if the environment pool is present in demographics.
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules and environmental_key in demographic_modules:
            self.parameters.has_environment = True
        else:
            self.parameters.has_environment = False
            ss.warn(
                f"{environmental_key} module not found. Running without environmental transmission."
            )
        return

    # Methods specific to disease progression
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on probability.
        """
        never_exposed = self.states["unexposed"].uids
        p_sus = self.parameters.p_unexp2sus.rvs(never_exposed)
        sus_indices = np.where(p_sus)[0]
        sus_uids = never_exposed[sus_indices]

        self.states["susceptible"][sus_uids] = True
        self.states["unexposed"][sus_uids] = False
        self.states["ti_susceptible"][sus_uids] = self.sim.ti
        return

    def update_death(self, uids):
        """Reset states for dead agents"""
        for state in [
            "susceptible",
            "infected",
            "prepatent",
            "acute",
            "subclinical",
            "chronic",
            "recovered",
        ]:
            self.states[state][uids] = False
            self.states[f"ti_{state}"][uids] = np.nan
        self.states["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        Called before propagating infection via make_new_cases()
        """
        ti = self.sim.ti  # Current timestep

        # Move individuals to susceptible based on age and probability
        self.make_susceptible()

        # Progress disease states
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    # Transition methods
    def progress_to_prepatent(self, ti):
        susceptible_to_prep = self.states["prepatent"].uids[self.states["ti_prepatent"].uids == ti]
        self.states["prepatent"][susceptible_to_prep] = True
        self.states["susceptible"][susceptible_to_prep] = False
        self.states["unexposed"][susceptible_to_prep] = False
        self.states["infected"][susceptible_to_prep] = True
        self.states["infected_ever"][susceptible_to_prep] = True
        self.states["n_infections"][susceptible_to_prep] += 1.0
        self.states["infectiousness"][susceptible_to_prep] = self.parameters.tai * self.parameters.tpri

    def progress_to_diseased(self, ti):
        # Prepatent to acute
        prep_to_acute = (self.states["prepatent"] & (self.states["ti_acute"] <= ti)).uids
        self.states["acute"][prep_to_acute] = True
        self.states["prepatent"][prep_to_acute] = False
        self.states["infectiousness"][prep_to_acute] = self.parameters.tai

        # Prepatent to subclinical
        prep_to_sub = (self.states["prepatent"] & (self.states["ti_subclinical"] <= ti)).uids
        self.states["subclinical"][prep_to_sub] = True
        self.states["prepatent"][prep_to_sub] = False
        self.states["infectiousness"][prep_to_sub] = self.parameters.tai * self.parameters.tsri

    def progress_to_chronic(self, ti):
        # Acute to chronic
        acute_to_chronic = (self.states["acute"] & (self.states["ti_chronic"] <= ti)).uids
        self.states["chronic"][acute_to_chronic] = True
        self.states["acute"][acute_to_chronic] = False
        self.states["infectiousness"][acute_to_chronic] = self.parameters.tai * self.parameters.tcri

        # Subclinical to chronic
        sub_to_chronic = (self.states["subclinical"] & (self.states["ti_chronic"] <= ti)).uids
        self.states["chronic"][sub_to_chronic] = True
        self.states["subclinical"][sub_to_chronic] = False
        self.states["infectiousness"][sub_to_chronic] = self.parameters.tai * self.parameters.tcri

    def progress_to_dead(self, ti):
        # Identify deaths
        deaths = self.states["ti_dead"] <= ti
        dead_uids = self.states["ti_dead"].uids[deaths]
        if len(dead_uids):
            self.sim.people.request_death(dead_uids)
        return

    def progress_to_recovered(self, ti):
        # Acute to recovered
        acute_to_rec = (self.states["acute"] & (self.states["ti_recovered"] <= ti)).uids
        self.states["recovered"][acute_to_rec] = True
        self.states["acute"][acute_to_rec] = False
        self.states["infected"][acute_to_rec] = False
        self.states["infectiousness"][acute_to_rec] = 0.0

        # Subclinical to recovered
        sub_to_rec = (self.states["subclinical"] & (self.states["ti_recovered"] <= ti)).uids
        self.states["recovered"][sub_to_rec] = True
        self.states["subclinical"][sub_to_rec] = False
        self.states["infected"][sub_to_rec] = False
        self.states["infectiousness"][sub_to_rec] = 0.0

    def progress_to_susceptible(self, ti):
        # Recovered to susceptible
        rec_to_sus = (self.states["recovered"] & (self.states["ti_susceptible"] <= ti)).uids
        self.states["susceptible"][rec_to_sus] = True
        self.states["recovered"][rec_to_sus] = False
        self.update_immunity(rec_to_sus)

    # Duration methods
    def get_prepatent_duration_by_exposure(self, uids):
        """ Get durations in number of timesteps"""
        dt = self.sim.dt
        dur_prep = self.parameters.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep * tyd.day2year  # in years
        return sc.randround(dur_prep / dt).astype(int)  # in timesteps

    def get_acute_duration_by_age(self, uids):
        """ Duration of the acute stage """
        dur_acu = self.parameters.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu = dur_acu * tyd.day2year  # in years
        return sc.randround(dur_acu / self.sim.dt).astype(int)  # in timesteps

    def get_subclinical_duration_by_age(self, uids):
        """ Determine duration of the subclinical stage """
        dur_scl = self.parameters.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / self.sim.dt).astype(int)

    def get_wait_duration(self, uids):
        """ Days a person in the acute stage waits before seeking treatment """
        dur_wait = self.parameters.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / self.sim.dt).astype(int)

    def get_recovered_duration(self, uids):
        """ Duration in recovered state """
        dur_rec = self.parameters.dur_rec_dist.rvs(uids)  # in days
        dur_rec = dur_rec * tyd.day2year                  # in years
        return sc.randround(dur_rec / self.sim.dt).astype(int)  # in timesteps

    def get_chronic_duration(self, uids):
        """
        Duration of chronic stage
        """
        dur_chro = self.parameters.dur_chro_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_chro = dur_chro * tyd.day2year        # in years
        return sc.randround(dur_chro / self.sim.dt).astype(int)  # in timesteps

    # Prognosis setting
    def set_prognoses(self, uids, source_uids=None):
        """
        Define the natural history for each infected agent: durations and transitions.
        """
        p = self.parameters
        ti = self.sim.ti
        dt = self.sim.dt

        # Initialize states
        self.states["ti_prepatent"][uids] = ti
        self.states["ti_infected"][uids] = ti
        self.states["prepatent"][uids] = True

        # Set prepatent duration
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Determine acute and subclinical transitions
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Set prepatent duration for acute cases
        self.states["ti_acute"][acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]

        # Set prepatent duration for subclinical cases
        self.states["ti_subclinical"][subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # Set treatment waiting time for acute cases
        dur_wait = self.get_wait_duration(acute_uids)
        self.states["ti_seek_trtmnt"][acute_uids] = self.states["ti_acute"][acute_uids] + dur_wait

        # Determine chronic carriers from acute and subclinical
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        # Set chronic durations
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.states["ti_chronic"][acu2chro_uids] = self.states["ti_acute"][acu2chro_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.states["ti_chronic"][scl2chro_uids] = self.states["ti_subclinical"][scl2chro_uids] + dur_scl

        # Determine recovery from chronic carriers
        chro2rec_uids = np.concatenate([
            acu2chro_uids[p.p_rec.rvs(acu2chro_uids)],
            scl2chro_uids[p.p_rec.rvs(scl2chro_uids)]
        ])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.states["ti_recovered"][chro2rec_uids] = self.states["ti_chronic"][chro2rec_uids] + dur_chro

        # Determine deaths from acute cases not becoming chronic
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        dead_uids = can_die_uids[will_die]
        acu2rec_uids = can_die_uids[~will_die]

        # Determine recovery for non-carriers
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = np.concatenate([
            acu2rec_uids,
            scl2rec_uids,
            chro2rec_uids
        ])

        # Set recovered durations
        dur_acu_rec = self.get_acute_duration_by_age(acu2rec_uids)
        dur_scl_rec = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.states["ti_recovered"][acu2rec_uids] = self.states["ti_acute"][acu2rec_uids] + dur_acu_rec
        self.states["ti_recovered"][scl2rec_uids] = self.states["ti_subclinical"][scl2rec_uids] + dur_scl_rec

        # Handle deaths
        if len(dead_uids):
            dur_dead = self.get_acute_duration_by_age(dead_uids)
            self.states["ti_dead"][dead_uids] = self.states["ti_acute"][dead_uids] + dur_dead

        # Set susceptible times for recoveries
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.states["ti_susceptible"][will_recover_uids] = self.states["ti_recovered"][will_recover_uids] + dur_rec

        return

    # Transmission-related methods
    def make_new_cases(self):
        """
        Handle transmission of pathogens and who becomes infected,
        includes all transmission routes.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Handle multi-route transmission sequentially.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle new cases through contact transmission route.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap.get(nkey, [0, 0])
            edges = net.edges

            # Relative Transmissibility
            rel_trans = self.states["rel_trans"].asnew(self.states["infectious"] * self.states["rel_trans"])

            for src, trg, beta in zip(edges.p1, edges.p2, nbetas):
                if beta == 0:
                    continue

                # Calculate response probability
                self.states["p_resp"][trg] = (
                    self.states["infectiousness"][src] / self.parameters.tai
                ) * rel_trans[src] * (
                    self.parameters.transmission.exposure2contact_rate / tyd.day2year * dt
                )

                # Determine new infections
                p_infc = self.states["rel_sus"][trg] * self.states["susceptibility"][trg] * self.states["p_resp"][trg]
                new_cases_bool = self.parameters.transmission.ppl2ppl_p_inf.filter(trg, p=p_infc)

                # Collect new cases
                new_cases.extend(trg[new_cases_bool])
                sources.extend(src[new_cases_bool])
                networks.extend([i] * np.sum(new_cases_bool))

        # Process new cases
        if new_cases:
            new_cases = ss.uids.cat(new_cases).unique()
            self.cfu_dose[new_cases] = self.parameters.cfu_me_hi * 1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.states["infc_origin"][new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle new cases through environmental transmission route.
        """
        if not self.parameters.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        exposure_volume = 1.0 / n_agents
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.parameters.transmission
        trans_pars = self.parameters.transmission

        # Identify susceptible individuals
        susc = self.states["susceptible"].asnew(self.states["susceptible"] * self.states["rel_sus"])
        susc_uids = susc.uids

        # Exposure: Increase CFU doses
        self.states["exposure_amount"][susc_uids] = (
            env_trans_pars.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year * dt
        )
        self.states["n_exposures"][susc_uids] = self.states["exposure_amount"][susc_uids] / environment.parameters.volume

        # Calculate CFU dose per exposure
        self.states["cfu_dose_per_exposure"][susc_uids] = (
            environment.states["cfu_conc"][ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Determine infections
        p_infc = self.infection_prob_function_env(self, self.sim, susc_uids)
        got_infected = trans_pars.env2ppl_p_inf.filter(susc_uids, p=p_infc)
        new_cases = susc_uids[got_infected]

        if len(new_cases):
            self.states["cfu_dose"][new_cases] = self.states["cfu_dose_per_exposure"][new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.states["infc_origin"][new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Infectious individuals shed into the environment
        if environment:
            effective_shedding = (
                env_trans_pars.shedding_rate / tyd.day2year * dt
            )
            shedded_cfu = (
                self.states["rel_trans"][self.infectious.uids] * self.states["infectiousness"][self.infectious.uids]
            ).sum()
            current_level = environment.states["cfu_conc"][ti] * environment.parameters.volume + shedded_cfu * effective_shedding

            # Update environment CFU concentration
            environment.states["cfu_conc"][ti] = current_level / environment.parameters.volume
            environment.states["cfu_conc_buffer"][(ti + 1) % environment.buffer_isteps] = environment.states["cfu_conc"][ti]

        return new_cases

    # Probability functions
    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Calculate the probability of infection for environmental route.
        """
        p_resp = module.drc(module.states["cfu_dose_per_exposure"][uids])
        p_infc = 1.0 - (1.0 - module.states["rel_sus"][uids] * module.states["susceptibility"][uids] * p_resp) ** module.states["n_exposures"][uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Calculate the probability of infection for contact route.
        """
        p_infc = module.states["rel_sus"][uids] * module.states["susceptibility"][uids] * module.states["p_resp"][uids]
        return np.array(p_infc)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-dependent mean duration of acute or subclinical stage.
        """
        th_age = module.parameters.inf_dur_th_age
        mean_arr = np.where(
            sim.people.age[uids] < th_age,
            module.parameters.inf_dur_mean_le,
            module.parameters.inf_dur_mean_geq
        )
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent standard deviation of acute or subclinical stage durations.
        """
        th_age = module.parameters.inf_dur_th_age
        std_arr = np.where(
            sim.people.age[uids] < th_age,
            module.parameters.inf_dur_std_le,
            module.parameters.inf_dur_std_geq
        )
        return std_arr

    def update_immunity(self, uids):
        """
        Update susceptibility based on acquired immunity.
        """
        self.states["susceptibility"][uids] = (1.0 - self.parameters.tppi) ** self.states["n_infections"][uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve: Probability of infection based on CFU dose.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / self.parameters.drc_alpha) - 1.0) / self.parameters.drc_n50)) ** (-self.parameters.drc_alpha)
        return p_response

    def update_results(self):
        super().update_results()
        res = self.results
        ti = self.sim.ti
        alive = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res["n_infected"].value[:ti+1].sum() / alive if alive > 0 else 0
        res.new_infections[ti] = np.count_nonzero(self.states["ti_prepatent"].uids == ti) + (self.n_initial_cases if ti == 0 else 0)
        res.cum_infections[ti] = res["new_infections"].value[:ti+1].sum()
        res.new_susceptible[ti] = np.count_nonzero(self.states["ti_susceptible"].uids == ti)
        res.new_prepatent[ti] = np.count_nonzero(self.states["ti_prepatent"].uids == ti)
        res.new_acute[ti] = np.count_nonzero(self.states["ti_acute"].uids == ti)
        res.cum_acute[ti] = res["new_acute"].value[:ti+1].sum()
        res.new_subclinical[ti] = np.count_nonzero(self.states["ti_subclinical"].uids == ti)
        res.new_chronic[ti] = np.count_nonzero(self.states["ti_chronic"].uids == ti)
        res.new_recovered[ti] = np.count_nonzero(self.states["ti_recovered"].uids == ti)
        res.new_deaths[ti] = np.count_nonzero(self.states["ti_dead"].uids == ti)
        res.cum_deaths[ti] = res["new_deaths"].value[:ti+1].sum()
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-dependent probability of transitioning from unexposed to susceptible
    based on Gauld et al. 2018.
    """
    p_sus = np.zeros(len(uids))

    # Age milestones in years
    _6m = 0.5  # 6 months
    _3y = 3.0  # 3 years
    _6y = 6.0  # 6 years

    # Detect age anniversaries
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    p_sus[became_6m] = module.parameters.p_unexp2sus_6m.filter(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.parameters.p_unexp2sus_3y.filter(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.parameters.p_unexp2sus_6y.filter(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect agents who have just crossed a specific age_anniversary.
    """
    reached_anniv = (
        (sim.people.age - sim.dt < age_anniversary)
        & (sim.people.age >= age_anniversary)
    )
    return reached_anniv


def _detect_birthday(sim):
    """
    Detect agents who have had their birthdays.
    Assumes dt <= 1 year.
    """
    prev_int_age = (sim.people.age - sim.dt).astype(int)
    current_int_age = sim.people.age.astype(int)
    had_bday = (current_int_age - prev_int_age) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Create a function that returns parameter values based on age bins.

    Args:
        age_bin_edges (list or np.ndarray): Edges of the age bins.
        par_bin_values (list or np.ndarray): Parameter values per age bin.

    Returns:
        Callable that maps age to parameter value.
    """
    age_bin_edges = np.array(age_bin_edges)
    par_bin_values = np.array(par_bin_values)

    def age_stratified_parameter(age):
        bin_indices = np.digitize(age, age_bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_indices]

    return np.vectorize(age_stratified_parameter)
