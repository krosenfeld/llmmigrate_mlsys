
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
__all__ += ["unexp2sus_childhood_prob_function_gauld2018"]

class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        self.default_pars(
            init_prev=ss.bernoulli(p=0.005),  # Initial conditions and transmissibility beta

            # NATURAL HISTORY PARAMETERS
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion of never exposed population at 6 months that moves to susceptible state
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion of never exposed population at 3 years that moves to susceptible state
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion of never exposed population at 6 years that moves to susceptible state

            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),  # Default mechanism to move agents from never exposed to susceptible
            unexp2sus_saturation_age=20.0,    # Age after which 100% of people are susceptible to exposure
            unexp2sus_slope=1.0,              # Slope of the sigmoid function

            # Prepatent stage parameters
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters, in days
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

            # Infected/Diseased stage parameters
            p_acute=ss.bernoulli(p=0.16),  # Probability of becoming acute
            inf_dur_th_age=30.0,           # Duration of clinically diagnosable cases
            inf_dur_mean_le=1.172,         # Acute/subclinical duration mean if age < threshold
            inf_dur_std_le=0.483,          # Acute/subclinical duration std if age < threshold
            inf_dur_mean_geq=1.172,        # Acute/subclinical duration mean if age >= threshold
            inf_dur_std_geq=0.788,         # Acute/subclinical duration std if age >= threshold
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                        stdev=self.inf_dur_std),

            # Long-term stages
            p_cpg=0.15,    # Base prob of becoming chronic after subclinical or acute
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Prob of becoming chronic carrier
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Prob of recovering from chronic state
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks

            # Recovered stage parameters
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.

            # Death parameters
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute
        )
        self.update_pars(pars, **kwargs)

        # Parametrization of prepatent duration distribution parameters
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / tyu.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay / tyu.days_per_year)
        self.imm_peak = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infectious"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),
            ss.BoolArr("prepatent", default=False, label="Prepatent"),
            ss.BoolArr("acute", default=False, label="Acute"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single Environmental Exposure Amount (CFUs)"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("infectiousness", default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),
            ss.FloatArr("rel_sus", default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative Transmissibility"),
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

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

    def init_pre(self, sim):
        """ Initialise objects and valid before simulation run"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """ Perform any parameter validation """
        networks = self.sim.networks
        if networks and len(networks) > 0:
            if 'beta' not in self.pars:
                raise sc.KeyNotFoundError(f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}')

            if self.pars.beta is None:
                # NOTE: Typhoid does not have/ does not use beta, but starsim's networks
                # expect this parameter to exist. To cancel out the effect we set
                # beta to be the time step.
                self.pars.beta = 1. / self.sim.dt

            if sc.isnumber(self.pars.beta):
                self.pars.beta = {k: [self.pars.beta, self.pars.beta] for k in networks.keys()}

            elif isinstance(self.pars.beta, dict):
                for k, β in self.pars.beta.items():
                    if sc.isnumber(β):
                        self.pars.beta[k] = [β, β]
        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if initial prevalence is provided.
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
        """ Partially evaluate functions that return parameters for the distribution of prepatent durations. """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        return (partial(self.pars.prep_dur_fun,
                        l1=pdpars["mean_dur"]["lo"],
                        l2=pdpars["mean_dur"]["me"],
                        l3=pdpars["mean_dur"]["hi"],
                        x_12=th1, x_23=th2),
                partial(self.pars.prep_dur_fun,
                        l1=pdpars["std_dur"]["lo"],
                        l2=pdpars["std_dur"]["me"],
                        l3=pdpars["std_dur"]["hi"],
                        x_12=th1, x_23=th2))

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
        """ Initialise Result objects """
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

    def validate_environment(self):
        """ Validate environment """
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

    # Methods that are specific to a single stage of infection
    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on defined probabilities.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti  # Save the timing people became susceptible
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
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    # Update progression of disease, handle transitions
    def update_pre(self):
        """
        Update the progression of the disease -- handles disease state transitions.
        """
        ti = self.sim.ti  # current timestep
        self.make_susceptible()
        self.progress_to_diseased(ti)   # Both acute and subclinical
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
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
        # Progress prepatent -> acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai

        # Progress prepatent -> subclinical
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

    def progress_to_chronic(self, ti):
        # Progress acute -> chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # Progress subclinical -> chronic
        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        # Trigger deaths
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)
        return

    def progress_to_recovered(self, ti):
        # Handle acute pathway
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        # Handle subclinical pathway
        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec] = False
        self.infectiousness[sub2rec] = 0.0

    def progress_to_susceptible(self, ti):
        # Make agents susceptible again
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc] = False
        self.update_immunity(rec2suc)

    # Methods that handle durations/duration pars that are dependent on other variables/states
    def get_prepatent_duration_by_exposure(self, uids):
        """ Get durations in number of timesteps"""
        dt = self.sim.dt
        dur_prep = self.pars.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep * tyd.day2year  # in years
        return sc.randround(dur_prep / dt)  # in number of timesteps

    def get_acute_duration_by_age(self, uids):
        """ Duration of the acute stage """
        p = self.pars
        dt = self.sim.dt
        dur_acu = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_acu = dur_acu * tyd.day2year  # in years
        return sc.randround(dur_acu / dt)  # in number of timesteps

    def get_subclinical_duration_by_age(self, uids):
        """ Determine duration of the subclinical stage """
        p = self.pars
        dt = self.sim.dt
        dur_scl = p.dur_inf_dist.rvs(uids) * tyd.days_per_week  # in days
        dur_scl = dur_scl * tyd.day2year
        return sc.randround(dur_scl / dt)

    def get_wait_duration(self, uids):
        """ Determine how many days a person in the acute stage would wait before seeking treatment """
        p = self.pars
        dt = self.sim.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait * tyd.day2year
        return sc.randround(dur_wait / dt)

    def get_recovered_duration(self, uids):
        p = self.pars
        dt = self.sim.dt
        dur_rec = p.dur_rec_dist.rvs(uids)  # duration in days
        dur_rec = dur_rec * tyd.day2year  # duration in years
        return sc.randround(dur_rec / dt)  # duration in integer number of timesteps

    def get_chronic_duration(self, uids):
        """ Determine duration of chronic stage """
        p = self.pars
        dt = self.sim.dt
        dur_chro = p.dur_chro_dist.rvs(uids) * tyd.days_per_week  # duration in days
        dur_chro = dur_chro * tyd.day2year  # duration in years
        return sc.randround(dur_chro / dt)  # duration in integer number of timesteps

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Returns a mean duration parameter for every agent based on the cfu_dose,
        they have been exposed to.
        """
        if uids is None:
            mu = []
        else:
            mu = module.partial_prep_dur_mean(module.cfu_dose[uids])
        return np.array(mu)

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """ Returns a stdev duration parameter for every agent based on the cfu_dose, they have been exposed to. """
        if uids is None:
            std = []
        else:
            std = module.partial_prep_dur_std(module.cfu_dose[uids])
        return np.array(std)

    @staticmethod
    def unexp2sus_prob_function(module, sim, uids):
        """ Simple mechanism that defines the probability of moving from the unexposed state to the susceptible state. """
        p_sus = np.ones(len(uids))
        return p_sus

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """ Estimate the age-dependent probability of transitioning from unexposed to susceptible. """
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
        """ Assumes gallstone probabilities and prevalence are defined. """
        mpars = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mpars.p_cpg * mpars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """ Uses directly p_cpg as p_chro. """
        mpars = module.pars
        p_chro = mpars.p_cpg
        return np.array(p_chro)

    def will_become_chronic_carrier(self, uids):
        """ Determine who will become a chronic carrier """
        return self.pars.d_chro.filter(uids)

    def set_prognoses(self, uids, source_uids=None):
        """
        Here we define the natural history for every agent that has been infected.
        Specifically, we define *how long* each agent will stay in each stage of the disease.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set value of states associated with being infected
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Set duration of prepatent state
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Acute and Subclinical stages: Determine who will become acute or subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Set prepatent duration of acute cases
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # Treatment seeking behavior
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Chronic stage: Determine who becomes a chronic carrier
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Determine which carriers will recover and when
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(scl2chro_uids[p.p_rec.rvs(scl2chro_uids)])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Death: Trigger deaths
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Recovery: Handle subclinical cases that recover
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)

        # Set recovery times
        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        dur_scl = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_scl

        # Check if any agents died
        dead_uids = can_die_uids[will_die]
        if dead_uids.size:
            dur_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu

        # Process recovery of non-carriers
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    def make_new_cases(self):
        """
        Handle transmission of pathogens and who becomes infected,
        includes all transmission routes. This method is called by the Sim object.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """ Function exists to allow for testing different mechanisms that handle multiroute transmission. """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle contact transmission to determine who becomes infected.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self.validate_beta()
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap[nkey]
            edges = net.edges
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # Transmission of infection
                self.p_resp[trg] = (self.infectiousness[src] / self.pars.tai) * rel_trans[src] * ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt)

                # Determine who gets infected
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), dtype=ss_int_, fill_value=i))

        # Finalize new cases
        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = ss.uids()
            sources = ss.uids()
            networks = np.empty(0, dtype=ss_int_)

        if len(new_cases):
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle transmission from the environment.
        """
        if not self.pars.has_environment:
            return []
        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        exposure_volume = 1.0 / n_agents  # CFUs in the environment

        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        susc_uids = self.susceptible.uids

        # Increase cfu doses in susceptible people by exposing them to the environment
        self.exposure_amount[susc_uids] = ((environment.pars.transmission.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year) * dt)
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        self.cfu_dose_per_exposure[susc_uids] = environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans

        # Determine who got infected from environmental exposure
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Infectious individuals shed contagion into the contagion pool
        effective_shedding = ((environment.pars.transmission.shedding_rate / tyd.day2year) * dt)
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding

        # Update CFU level in the environment
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """ Calculate the probability of infection for the environmental route """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids] * module.susceptibility[uids] * p_resp) ** module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        p_infc = module.rel_sus[uids] * module.susceptibility[uids] * module.p_resp[uids]
        return np.array(p_infc)

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """ Age-dependent mean of the distribution of durations of the acute or subclinical stage. """
        if uids is None:
            mean_arr = np.array([])
        else:
            th_age = module.pars.inf_dur_th_age
            mean_arr = np.ones(1 if isinstance(uids, int) else uids.size)
            mean_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_mean_le
            mean_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return mean_arr

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """ Age-dependent standard deviation of the distribution of durations of the acute or subclinical stage. """
        if uids is None:
            std_arr = np.array([])
        else:
            th_age = module.pars.inf_dur_th_age
            std_arr = np.zeros(1 if isinstance(uids, int) else uids.size)
            std_arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_std_le
            std_arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return std_arr

    def update_immunity(self, uids):
        """ Update susceptibility due to acquired immunity following infection. """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """ The probability of infection due to environmental exposure is mediated by the dose-response curve (drc). """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0**(1.0/self.pars.drc_alpha) - 1.0)/self.pars.drc_n50))**(-self.pars.drc_alpha)
        return p_response

    def update_results(self):
        """ Update the results at the end of each timestep """
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n = np.count_nonzero(self.sim.people.alive)
        res.prevalence[ti] = res.n_infected[ti] / n
        res.new_infections[ti] = np.count_nonzero(self.ti_prepatent == ti) + (self.n_initial_cases if ti == 0 else 0)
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


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from unexposed to susceptible.
    """
    p_sus = np.zeros(len(uids))
    _6m = 0.5  # age in years
    _3y = 3.0  # age in years
    _6y = 6.0  # age in years

    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)
    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """ Detect people who crossed a specific age anniversary. """
    reached_anniv = (((sim.people.age - sim.dt) < age_anniversary) & (sim.people.age >= age_anniversary))
    return reached_anniv


def _detect_birthday(sim):
    """ Detect who had their birthdays. Assumes the time step dt is less than or equal to 1. """
    prev_int_age = sim.people.age - sim.dt
    current_int_age = sim.people.age
    had_bday = (current_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
