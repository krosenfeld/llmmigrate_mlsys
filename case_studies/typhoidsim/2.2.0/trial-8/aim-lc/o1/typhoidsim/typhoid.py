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
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """
        Initialize with parameters.
        In the new starsim library, we define parameters via self.define_pars()
        and then call self.update_pars() to finalize them.
        """
        super().__init__(*args, **kwargs)  # Initialize the parent Disease class

        # Define default parameters
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Default mechanism to move agents from never-exposed/invulnerable to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage, the parameters of the distribution of durations is CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        std=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity/waning
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infected/diseased stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       std=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),

            # Chronic
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),  # in weeks

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environmental parameters
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),
            ),

            beta=None,  # star-sim networks require a beta param; set to 1/dt if None
        )
        self.update_pars(pars, **kwargs)

        # Parameterization of prepatent duration distribution parameters
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters w.r.t. age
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

        # Define boolean states
        self.add_states(
            # Infection life cycle states
            ss.State("susceptible", default=False, label="Susceptible"),
            ss.State("infected", default=False, label="Infectious"),
            ss.State("unexposed", default=True, label="Unexposed"),
            ss.State("prepatent", default=False, label="Prepatent"),
            ss.State("acute", default=False, label="Acute"),
            ss.State("subclinical", default=False, label="Subclinical"),
            ss.State("chronic", default=False, label="Chronic"),
            ss.State("recovered", default=False, label="Recovered"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            # Immunity-related states
            ss.FloatArr("n_exposures", 0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", 0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", 0.0, label="CFU dose per exposure"),
            ss.FloatArr("cfu_dose", 0.0, label="CFU dose"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", 1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", 0.0, label="Acquired Immunity Level"),

            ss.FloatArr("p_resp", 0.0, label="Probability of response"),
            ss.FloatArr("p_infc", 0.0, label="Probability of infection"),
            ss.FloatArr("p_route", 0.0, label="Probability route draw"),
            ss.FloatArr("infc_origin", label="Origin of infection"),

            ss.FloatArr("rel_sus", 1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", 1.0, label="Relative transmissibility"),

            # Times
            ss.FloatArr("ti_infected", label="Time of infection" ),
            ss.FloatArr("ti_susceptible", label="Start of susceptible"),
            ss.FloatArr("ti_prepatent", label="Start of prepatent"),
            ss.FloatArr("ti_subclinical", label="Start of subclinical"),
            ss.FloatArr("ti_acute", label="Start of acute"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to seek treatment"),
            ss.FloatArr("ti_chronic", label="Start of chronic"),
            ss.FloatArr("ti_recovered", label="Time of recovery"),
            ss.FloatArr("ti_dead", label="Time of death"),
        )

        # Define RNGs for transmissions
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')
        self.n_initial_cases = None
        return

    def init_pre(self, sim):
        """
        Called by the sim before the run starts, after parameter validation.
        """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Perform any parameter validation, ensuring the disease has a beta entry
        that matches star-sim networks.
        """
        networks = self.sim.networks
        if networks and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; available pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)
            if self.pars.beta is None:
                # Typhoid does not typically use beta, but star-sim networks require it.
                # We'll set to 1/dt so the net effect is 1.0 per step.
                self.pars.beta = 1.0 / self.sim.dt
            # If beta is a scalar, apply it to all networks
            if sc.isnumber(self.pars.beta):
                β = self.pars.beta
                self.pars.beta = sc.objdict({k: [β, β] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k, val in self.pars.beta.items():
                    if sc.isnumber(val):
                        self.pars.beta[k] = [val, val]
        return

    def validate_environment(self):
        """ Check if an environmental module is present. """
        demographic_modules = self.sim.demographics
        env_key = "environmentalpool"
        if demographic_modules and len(demographic_modules) > 0:
            try:
                if env_key in demographic_modules.keys():
                    self.pars.has_environment = True
            except sc.KeyNotFoundError:
                self.pars.has_environment = False
                msg = f"{env_key} module not found. No environmental transmission used."
                ss.warn(msg)
        return

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if
        initial prevalence is desired.
        """
        super().init_post()

        # Transition from unexposed to susceptible
        self.make_susceptible()

        # If an initial prevalence is set, seed infections
        if self.pars.init_prev is None:
            self.n_initial_cases = 0
            return
        else:
            initial_candidates = (self.susceptible).uids
            initial_cases = self.pars.init_prev.filter(initial_candidates)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)
            self.n_initial_cases = len(initial_cases)
        return

    def init_results(self):
        """Initialize result arrays."""
        super().init_results()
        npts = self.sim.t.npts  # Number of time points
        self.define_results(
            ss.Result('prevalence',     dtype=float, scale=False, label="Prevalence",     shape=npts),
            ss.Result('new_infections', dtype=int,   scale=True,  label="New Infections", shape=npts),
            ss.Result('cum_infections', dtype=int,   scale=True,  label="Cumulative Infections", shape=npts),
            ss.Result('new_susceptible',dtype=int,   scale=True,  label="New Susceptible", shape=npts),
            ss.Result('new_prepatent',  dtype=int,   scale=True,  label="New Prepatent", shape=npts),
            ss.Result('new_acute',      dtype=int,   scale=True,  label="New Acute", shape=npts),
            ss.Result('cum_acute',      dtype=int,   scale=True,  label="Cumulative Acute", shape=npts),
            ss.Result('new_subclinical',dtype=int,   scale=True,  label="New Subclinical", shape=npts),
            ss.Result('new_chronic',    dtype=int,   scale=True,  label="New Chronic", shape=npts),
            ss.Result('new_recovered',  dtype=int,   scale=True,  label="New Recovered", shape=npts),
            ss.Result('new_deaths',     dtype=int,   scale=True,  label="New Dead", shape=npts),
            ss.Result('cum_deaths',     dtype=int,   scale=True,  label="Cumulative Dead", shape=npts),
        )
        return

    def finalize(self):
        """
        Finalize the module.
        In the new star-sim framework, this is optional. We'll just call super().
        """
        super().finalize()
        return

    def step_state(self):
        """
        Step the disease states: i.e. handle transitions prior to new infections.
        Previously called update_pre().
        """
        ti = self.sim.ti
        self.make_susceptible()
        self.progress_to_diseased(ti)
        self.progress_to_chronic(ti)
        self.progress_to_recovered(ti)
        self.progress_to_susceptible(ti)
        self.progress_to_dead(ti)
        return

    def step_die(self, uids):
        """
        Handle state cleanup upon death.
        Previously called update_death().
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

    def step(self):
        """
        Main function to handle new infections/transmission on each timestep.
        Previously called make_new_cases().
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def update_results(self):
        """
        Update results each timestep.
        """
        super().update_results()
        res = self.results
        ti = self.ti
        n_alive = np.count_nonzero(self.sim.people.alive)
        if n_alive == 0:
            return

        res.prevalence[ti] = res.n_infected[ti] / n_alive
        init_cases_now = self.n_initial_cases if (ti == 0) else 0
        new_prepatent_this_t = np.count_nonzero(self.ti_prepatent == ti)
        new_infections_this_t = (new_prepatent_this_t + init_cases_now)
        res.new_infections[ti] = new_infections_this_t
        res.cum_infections[ti] = np.sum(res.new_infections[:ti+1])

        res.new_susceptible[ti]   = np.count_nonzero(self.ti_susceptible == ti)
        res.new_prepatent[ti]     = new_prepatent_this_t
        res.new_acute[ti]         = np.count_nonzero(self.ti_acute == ti)
        res.cum_acute[ti]         = np.sum(res.new_acute[:ti+1])
        res.new_subclinical[ti]   = np.count_nonzero(self.ti_subclinical == ti)
        res.new_chronic[ti]       = np.count_nonzero(self.ti_chronic == ti)
        res.new_recovered[ti]     = np.count_nonzero(self.ti_recovered == ti)
        res.new_deaths[ti]        = np.count_nonzero(self.ti_dead == ti)
        res.cum_deaths[ti]        = np.sum(res.new_deaths[:ti+1])
        return

    # ------- State transitions during initialization or infection -----------
    def make_susceptible(self):
        """
        Our model assumes all individuals are born into an unexposed (completely
        immune) state and move to the susceptible class based on some probability.
        """
        never_exposed = (self.unexposed).uids
        # p_unexp2sus is typically an ss.bernoulli(...) distribution or function
        newly_sus = self.pars.p_unexp2sus.filter(never_exposed)
        self.susceptible[newly_sus] = True
        self.unexposed[newly_sus] = False
        self.ti_susceptible[newly_sus] = self.sim.ti
        return

    def progress_to_prepatent(self, ti):
        """
        People just infected: susceptible -> prepatent
        """
        prep_now = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[prep_now] = True
        self.susceptible[prep_now] = False
        self.unexposed[prep_now] = False
        self.infected[prep_now] = True
        self.infected_ever[prep_now] = True
        self.n_infections[prep_now] += 1.0
        self.infectiousness[prep_now] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        Prepatent -> acute or subclinical
        """
        # Prepatent -> acute
        prep2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acu] = True
        self.prepatent[prep2acu] = False
        self.infectiousness[prep2acu] = self.pars.tai

        # Prepatent -> subclinical
        prep2sub = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2sub] = True
        self.prepatent[prep2sub] = False
        self.infectiousness[prep2sub] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        Move from acute/subclinical -> chronic
        """
        edges = self.ti_chronic <= ti

        # acute -> chronic
        acu2chro = (self.acute & edges).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical -> chronic
        scl2chro = (self.subclinical & edges).uids
        self.chronic[scl2chro] = True
        self.subclinical[scl2chro] = False
        self.infectiousness[scl2chro] = self.pars.tai * self.pars.tcri
        return

    def progress_to_recovered(self, ti):
        """
        Move from acute/subclinical -> recovered
        """
        edges = self.ti_recovered <= ti
        # acute -> recovered
        acu2rec = (self.acute & edges).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        # subclinical -> recovered
        scl2rec = (self.subclinical & edges).uids
        self.recovered[scl2rec] = True
        self.subclinical[scl2rec] = False
        self.infected[scl2rec] = False
        self.infectiousness[scl2rec] = 0.0
        return

    def progress_to_susceptible(self, ti):
        """
        Move from recovered -> susceptible
        """
        edges = self.ti_susceptible <= ti
        rec2susc = (self.recovered & edges).uids
        self.susceptible[rec2susc] = True
        self.recovered[rec2susc] = False
        self.update_immunity(rec2susc)
        return

    def progress_to_dead(self, ti):
        """
        Trigger disease-specific or direct disease-caused death
        so that the sim can finalize the death for these agents
        """
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)
        return

    # ------- Transmission logic ---------------------------------------------
    @property
    def infectious(self):
        """ Return a boolean array for who is infectious. """
        return self.infected

    @property
    def asymptomatic(self):
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        return self.acute

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std)
        of the distribution of prepatent durations, depending on CFU dose.
        """
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars
        mean_fun = partial(self.pars.prep_dur_fun,
                           l1=pdpars["mean_dur"]["lo"],
                           l2=pdpars["mean_dur"]["me"],
                           l3=pdpars["mean_dur"]["hi"],
                           x_12=th1, x_23=th2)
        std_fun  = partial(self.pars.prep_dur_fun,
                           l1=pdpars["std_dur"]["lo"],
                           l2=pdpars["std_dur"]["me"],
                           l3=pdpars["std_dur"]["hi"],
                           x_12=th1, x_23=th2)
        return mean_fun, std_fun

    # ------- Probability/duration methods  ----------------------------------
    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Return the mean of the lognormal_ex distribution for the
        prepatent stage, depending on CFU dose.
        """
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Return the std for the lognormal_ex distribution for the
        prepatent stage, depending on CFU dose.
        """
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """
        Age-dependent mean for the distribution of durations of the
        acute or subclinical stage, used in a lognorm_ex distribution.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        means = np.ones(len(uids), dtype=float)
        younger = sim.people.age[uids] < th_age
        older   = sim.people.age[uids] >= th_age
        means[younger] = module.pars.inf_dur_mean_le
        means[older]   = module.pars.inf_dur_mean_geq
        return means

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """
        Age-dependent std for the distribution of durations of the
        acute or subclinical stage, used in a lognorm_ex distribution.
        """
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        stdevs = np.ones(len(uids), dtype=float)
        younger = sim.people.age[uids] < th_age
        older   = sim.people.age[uids] >= th_age
        stdevs[younger] = module.pars.inf_dur_std_le
        stdevs[older]   = module.pars.inf_dur_std_geq
        return stdevs

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Estimate an age-dependent probability of transitioning from
        unexposed to susceptible, from Gauld et al 2018, Fig. 2B.
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
        p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
        if sim.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1) / (1.0 - p1)
        return np.clip(p_sus, 0.0, 1.0)

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic carrier, modulated by gallstone prevalence.
        """
        p = module.pars
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = p.p_cpg * p.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return np.array(p_chro)

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """If no gallstone data, a simpler version returning p_cpg directly."""
        return np.full(len(uids), module.pars.p_cpg, dtype=float)

    # -------------- Transmission route specifics ------------------------
    def make_new_cases_contact(self):
        """
        Contact-based route. In star-sim, the net probability is influenced by
        the network edges' beta and the individual's transmissibility factor.
        """
        new_cases = []
        sources = []
        networks = []
        dt = self.sim.dt

        # Validate or create betamap
        # We had an older function _check_betas, but now we rely on validate_beta() or so.
        if not self.sim.networks:
            return

        betamap = self.pars.beta
        rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue
            # For each network, we typically have betamap[nkey] = [β0, β1]
            nbetas = betamap[nkey]
            edges = net.edges

            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            # Only do one direction for simplicity: p1->p2
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # Probability of response from source -> target
                # Here we skip the direct star-sim "beta_per_dt" approach and
                # do a simplified approach from older code
                self.p_resp[trg] = ((self.infectiousness[src] / self.pars.tai) *
                                    rel_trans[src] *
                                    ((self.pars.transmission.exposure2contact_rate / tyd.day2year) * dt))

                # Probability of infection = rel_sus[trg] * susceptibility[trg] * p_resp[trg]
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)
                if np.any(new_cases_bool):
                    new_cases.append(trg[new_cases_bool])
                    sources.append(src[new_cases_bool])
                    networks.append(
                        np.full(np.count_nonzero(new_cases_bool), fill_value=i, dtype=ss_int_)
                    )

        # Tidy up
        if len(new_cases) and len(sources):
            new_cases_cat = ss.uids.cat(new_cases)
            new_cases_cat, inds = new_cases_cat.unique(return_index=True)
            sources_cat = ss.uids.cat(sources)[inds]
            networks_cat = np.concatenate(networks)[inds]
        else:
            new_cases_cat = np.empty(0, dtype=int)
            sources_cat = np.empty(0, dtype=int)
            networks_cat = np.empty(0, dtype=int)

        if len(new_cases_cat):
            # Mark them as new infections
            self.cfu_dose[new_cases_cat] = self.pars.cfu_me_hi * 1.1  # High dose
            self.set_prognoses(new_cases_cat)
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases_cat] = tyd.TransmissionRoute.CONTACT.value

        return new_cases_cat, sources_cat, networks_cat

    def make_new_cases_environmental(self):
        """
        Environmental route. People become exposed based on environment level
        of CFUs. Then infected people shed CFUs back to environment.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_alive = np.count_nonzero(self.sim.people.alive)
        if n_alive == 0:
            return []

        # Pull out the environmental module
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine who is susceptible
        susc_uids = (self.susceptible * self.rel_sus).uids
        if len(susc_uids):
            # Exposure from environment
            self.exposure_amount[susc_uids] = (environment.pars.transmission.env2ppl_exposure_rate.rvs(len(susc_uids)) / tyd.day2year) * dt
            self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

            # cfu dose per exposure
            volume_share = 1.0 / n_alive
            self.cfu_dose_per_exposure[susc_uids] = environment.sv.cfu_conc[ti - 1] * volume_share * env_trans_pars.rel_trans

            # Probability of infection
            new_inf_bool = trans_pars.env2ppl_p_inf(susc_uids)
            new_cases = susc_uids[new_inf_bool]
            if len(new_cases):
                self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
                self.set_prognoses(new_cases)
                self.progress_to_prepatent(ti)
                self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value
        else:
            new_cases = []

        # Shedding from infected to environment
        # People that are infected:
        effective_shedding = (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        cfu_current = environment.sv.cfu_conc[ti] * environment.pars.volume
        cfu_new = cfu_current + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = cfu_new / environment.pars.volume

        # small ring buffer
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases

    # ----------------------------------------------------------------------
    def set_prognoses(self, uids, source_uids=None):
        """
        Called when individuals become newly infected. Sets up dynamic
        durations for each stage (prepatent, acute, subclinical, chronic, etc.),
        as well as times for transitions from each stage to the next.
        """
        p = self.pars
        ti = self.sim.ti

        # Mark them as newly infected
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids] = ti
        self.prepatent[uids] = True

        # Durations: prepatent
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Determine who becomes acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Prepatent transitions
        self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
        self.ti_subclinical[subcl_uids] = ti + dur_pre[np.isin(uids, subcl_uids)]

        # When do acute people seek treatment
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Chronic: from acute
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        dur_acu = self.get_acute_duration_by_age(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_acu

        # Chronic: from subclinical
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)
        dur_scl = self.get_subclinical_duration_by_age(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_scl

        # Those who eventually recover from chronic
        chro2rec_uids = acu2chro_uids[p.p_rec.rvs(acu2chro_uids)].concat(
                        scl2chro_uids[p.p_rec.rvs(scl2chro_uids)])
        dur_chro = self.get_chronic_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_chro

        # Death or recovered from acute
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]
        # acute-> recovered
        dur_acu = self.get_acute_duration_by_age(acu2rec_uids)
        self.ti_recovered[acu2rec_uids] = self.ti_acute[acu2rec_uids] + dur_acu

        # subclinical-> recovered
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        dur_sub = self.get_subclinical_duration_by_age(scl2rec_uids)
        self.ti_recovered[scl2rec_uids] = self.ti_subclinical[scl2rec_uids] + dur_sub

        # Mark time of death for those who do not recover
        dead_uids = can_die_uids[will_die]
        if len(dead_uids):
            dur_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu

        # Recovered -> susceptible
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec
        return

    def get_prepatent_duration_by_exposure(self, uids):
        dt = self.sim.dt
        dur_prep_days = self.pars.dur_prep_dist.rvs(uids)
        dur_prep_years = dur_prep_days * tyd.day2year
        return sc.randround(dur_prep_years / dt)

    def get_acute_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_acu_weeks = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_acu_years = dur_acu_weeks * tyd.day2year
        return sc.randround(dur_acu_years / dt)

    def get_subclinical_duration_by_age(self, uids):
        dt = self.sim.dt
        dur_scl_weeks = self.pars.dur_inf_dist.rvs(uids) * tyd.days_per_week
        dur_scl_years = dur_scl_weeks * tyd.day2year
        return sc.randround(dur_scl_years / dt)

    def get_wait_duration(self, uids):
        dt = self.sim.dt
        dur_wait_days = self.pars.dur_wait2treatment.rvs(uids)
        dur_wait_years = dur_wait_days * tyd.day2year
        return sc.randround(dur_wait_years / dt)

    def get_recovered_duration(self, uids):
        dt = self.sim.dt
        dur_rec_days = self.pars.dur_rec_dist.rvs(uids)
        dur_rec_years = dur_rec_days * tyd.day2year
        return sc.randround(dur_rec_years / dt)

    def get_chronic_duration(self, uids):
        dt = self.sim.dt
        dur_chr_weeks = self.pars.dur_chro_dist.rvs(uids) * tyd.days_per_week
        dur_chr_years = dur_chr_weeks * tyd.day2year
        return sc.randround(dur_chr_years / dt)

    def will_become_chronic_carrier(self, uids):
        """ Return subset that become chronic carriers. """
        return self.pars.d_chro.filter(uids)

    def update_immunity(self, uids):
        """
        Susceptibility due to acquired immunity:
        The more infections, the lower it becomes (1 - tppi)^n_infections.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve for environmental route.
        p_response = 1.0 - (1.0 + cfu_dose * ((2^(1/alpha) - 1)/N50))^(-alpha)
        """
        alpha = self.pars.drc_alpha
        n50 = self.pars.drc_n50
        term = (1.0 + cfu_dose * ((2.0 ** (1.0 / alpha) - 1.0) / n50))
        p_response = 1.0 - np.power(term, -alpha)
        return p_response

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment. Use module.drc() to get p_resp,
        then combine with susceptibility, etc.
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - np.power(1.0 - (module.rel_sus[uids] * module.susceptibility[uids] * p_resp),
                                module.n_exposures[uids])
        return np.clip(p_infc, 0.0, 1.0)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact route.
        """
        p_infc = (module.rel_sus[uids] *
                  module.susceptibility[uids] *
                  module.p_resp[uids])
        return np.clip(p_infc, 0.0, 1.0)


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-based transitions from unexposed to susceptible at 6 months, 3 years, 6 years.
    """
    p_sus = np.zeros(len(uids))

    # Hard-coded ages
    half_yr = 0.5
    thr_yr  = 3.0
    six_yr  = 6.0

    # Detect who crosses these ages
    became_6m = _detect_age_anniversary(sim, half_yr)
    became_3y = _detect_age_anniversary(sim, thr_yr)
    became_6y = _detect_age_anniversary(sim, six_yr)

    # Fill in probabilities
    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Return a boolean array for who crossed a specific age boundary in the last timestep.
    """
    prev_age = sim.people.age - sim.dt
    curr_age = sim.people.age
    crossed = ((prev_age < age_anniversary) & (curr_age >= age_anniversary))
    return crossed


def _detect_birthday(sim):
    """
    Return a boolean array indicating who just had a birthday,
    i.e. advanced from e.g. 5.99->6.0 years.
    """
    prev_int_age = (sim.people.age - sim.dt).astype(int)
    curr_int_age = sim.people.age.astype(int)
    had_bday = (curr_int_age - prev_int_age) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin.

    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        fn = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        val = fn(25)
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]
    return age_stratified_parameter
