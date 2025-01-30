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

__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Disease):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent. Refactored to maintain compatibility with updated Starsim library.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""

        # Initialize as an ss.Disease
        super().__init__()
        self.default_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion of never exposed/completely immune pop at 6 months that moves to susceptible
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion at 3 years
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion at 6 years

            # Default mechanism to move agents from never-exposed to susceptible
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters
            immunity_age_bins = [0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur= [940.4, 240.9, 0.0, 0.0],
            immunity_decay    = [505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response = [1.0, 1.0, 1.0, 1.0],

            # Infected/diseased stage
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,    # Duration threshold
            inf_dur_mean_le=1.172,  # < threshold
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172, # >= threshold
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean, stdev=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Long-term
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death
            p_death=ss.bernoulli(p=0.01),

            # Within-host
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environment
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform() # Stub, not currently used
            ),

            beta=None, # Typhoid does not use beta for typical SIR-style networks; set to 1/dt to neutralize
        )
        self.update_pars(pars, **kwargs)

        # Parametrize the prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Immunity by age
        self.pars.immunity_age_bins       = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur      = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay          = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak        = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Define boolean states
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
            # Immunity tracking
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="Single exposure CFUs"),
            ss.FloatArr("cfu_dose", default=0.0, label="Exposure CFUs"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity"),
            ss.FloatArr("p_resp", default=0.0, label="Prob response to infection"),
            ss.FloatArr("p_infc", default=0.0, label="Prob infection outcome"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of infection"),
            ss.FloatArr("rel_sus", default=1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative transmissibility"),
            # Timing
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

        # Define random number generators for new cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None
        return


    def init_pre(self, sim):
        """Run before the sim is initialized"""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return


    def validate_beta(self):
        """Set beta=1/dt if not otherwise specified, or confirm it is set properly."""
        networks = self.sim.networks
        if networks is not None and len(networks) > 0:
            if 'beta' not in self.pars:
                errormsg = f'Disease {self.name} is missing beta; pars are: {sc.strjoin(self.pars.keys())}'
                raise sc.KeyNotFoundError(errormsg)

            if self.pars.beta is None:
                # Neutralize effect
                self.pars.beta = 1./self.sim.t.dt

            # Convert to a dict of [beta0,beta1]
            if sc.isnumber(self.pars.beta):
                val = self.pars.beta
                self.pars.beta = sc.objdict({k:[val,val] for k in networks.keys()})
            elif isinstance(self.pars.beta, dict):
                for k,b in self.pars.beta.items():
                    if sc.isnumber(b):
                        self.pars.beta[k] = [b,b]
        return


    def init_post(self):
        """
        Called after sim is fully initialized; set up initial states
        """
        # Everyone starts unexposed; set up states for susceptible
        self.make_susceptible()

        # If init_prev is provided, seed new cases
        if self.pars.init_prev is None:
            self.n_initial_cases = 0.0
            return

        if self.pars.init_prev is not None:
            init_cases = self.pars.init_prev.filter((self.susceptible).uids)
            self.set_prognoses(init_cases)
            self.progress_to_prepatent(self.ti)  # Incubation period
            self.n_initial_cases = len(init_cases)
        return


    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean, std)
        of the distribution of prepatent durations
        """
        from functools import partial
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        meanfun = partial(self.pars.prep_dur_fun,
                          l1=pdpars["mean_dur"]["lo"],
                          l2=pdpars["mean_dur"]["me"],
                          l3=pdpars["mean_dur"]["hi"],
                          x_12=th1, x_23=th2)
        stdfun  = partial(self.pars.prep_dur_fun,
                          l1=pdpars["std_dur"]["lo"],
                          l2=pdpars["std_dur"]["me"],
                          l3=pdpars["std_dur"]["hi"],
                          x_12=th1, x_23=th2)
        return meanfun, stdfun


    @property
    def infectious(self):
        """Return boolean array for who is in an infectious state"""
        return self.infected


    @property
    def asymptomatic(self):
        """Return boolean array for asymptomatic states"""
        return self.prepatent | self.subclinical | self.chronic


    @property
    def symptomatic(self):
        """Return boolean array for symptomatic states"""
        return self.acute


    def init_results(self):
        """Initialize all result objects, using the define_results approach"""
        super().init_results()
        self.define_results(
            ss.Result('prevalence',     shape=self.t.npts, timevec=self.t.timevec, dtype=float, scale=False, label='Prevalence'),
            ss.Result('new_infections', shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Infections'),
            ss.Result('cum_infections', shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='Cumulative Infections'),
            ss.Result('new_susceptible',shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Susceptible'),
            ss.Result('new_prepatent', shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Prepatent'),
            ss.Result('new_acute',     shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Acute'),
            ss.Result('cum_acute',     shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='Cumulative Acute'),
            ss.Result('new_subclinical', shape=self.t.npts, timevec=self.t.timevec, dtype=int, scale=True,  label='New Subclinical'),
            ss.Result('new_chronic',   shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Chronic'),
            ss.Result('new_recovered', shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Recovered'),
            ss.Result('new_deaths',    shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='New Dead'),
            ss.Result('cum_deaths',    shape=self.t.npts, timevec=self.t.timevec, dtype=int,   scale=True,  label='Cumulative Dead'),
        )
        return


    def validate_environment(self):
        """Check that if environment module is present, we set has_environment = True"""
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


    def make_susceptible(self):
        """
        Our model: everyone is born in an unexposed (fully immune) state;
        they transition to susceptible at certain ages, by a probability function.
        """
        never_exposed = (self.unexposed).uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed]   = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.ti
        return


    def update_death(self, uids):
        """Reset states for dead agents"""
        for state in [
            "susceptible", "infected", "prepatent", "acute",
            "subclinical", "chronic", "recovered",
        ]:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return


    def update_pre(self):
        """
        Update disease progression; called automatically by the sim each step
        prior to new transmissions
        """
        self.make_susceptible()
        # The main infection life cycle
        self.progress_to_diseased(self.ti)
        self.progress_to_chronic(self.ti)
        self.progress_to_recovered(self.ti)
        self.progress_to_susceptible(self.ti)
        self.progress_to_dead(self.ti)
        return


    def progress_to_prepatent(self, ti):
        """Mark those who become prepatent (incubation)"""
        # In code that calls set_prognoses(), we set self.prepatent[uids]=True
        # Then we finalize it here if needed
        pass # no additional logic needed here beyond what's in set_prognoses()


    def progress_to_diseased(self, ti):
        """Prepatent -> acute or subclinical"""
        prep2acu = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acu]      = True
        self.prepatent[prep2acu]  = False
        self.infectiousness[prep2acu] = self.pars.tai

        prep2sub = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2sub]     = True
        self.prepatent[prep2sub]       = False
        self.infectiousness[prep2sub]  = self.pars.tai * self.pars.tsri
        return


    def progress_to_chronic(self, ti):
        """Acute or subclinical -> chronic"""
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro]   = True
        self.acute[acu2chro]     = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro]       = True
        self.subclinical[sub2chro]   = False
        self.infectiousness[sub2chro]= self.pars.tai * self.pars.tcri
        return


    def progress_to_recovered(self, ti):
        """Acute or subclinical -> recovered"""
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec]      = True
        self.acute[acu2rec]          = False
        self.infected[acu2rec]       = False
        self.infectiousness[acu2rec] = 0.0

        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec]      = True
        self.subclinical[sub2rec]    = False
        self.infected[sub2rec]       = False
        self.infectiousness[sub2rec] = 0.0
        return


    def progress_to_susceptible(self, ti):
        """Recovered -> susceptible again"""
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        self.susceptible[rec2suc] = True
        self.recovered[rec2suc]   = False
        self.update_immunity(rec2suc)
        return


    def progress_to_dead(self, ti):
        """If time for death arrives, request agent removal"""
        dead = (self.ti_dead <= ti).uids
        if len(dead):
            self.sim.people.request_death(dead)
        return


    def make_new_cases(self):
        """Transmission for this time-step (main entrypoint)"""
        # In principle, multiple routes
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return


    def make_new_cases_contact(self):
        """
        Transmission from contact-based route, e.g. from networks.
        Adapted to match new Starsim library changes.
        """
        new_cases = []
        sources   = []
        networks  = []
        betamap = self._check_betas()
        dt = self.t.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                break

            bvals = betamap[nkey]
            edges = net.edges

            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)
            p1p2b0 = [edges.p1, edges.p2, bvals[0]]

            for src, trg, _beta in [p1p2b0]:
                if _beta == 0:
                    continue

                # In Typhoid, conceptually beta = 1 per dt, so we do the rest ourselves
                self.p_resp[trg] = (self.infectiousness[src]/self.pars.tai)*rel_trans[src]*((self.pars.transmission.exposure2contact_rate/typhoidsim.day2year)*dt)
                new_cases_bool   = self.pars.transmission.ppl2ppl_p_inf(trg)
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), dtype=ss_int_, fill_value=i))

        # Tidy up
        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks= np.concatenate(networks)[inds]
        else:
            new_cases = np.empty(0, dtype=int)
            sources   = np.empty(0, dtype=int)
            networks  = np.empty(0, dtype=int)

        if len(new_cases):
            # For contact route, we treat all infected as high-dose
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1*self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks


    def make_new_cases_environmental(self):
        """Transmission from environment-based route"""
        if not self.pars.has_environment:
            return []

        ti = self.ti
        dt = self.t.dt
        n_agents = np.count_nonzero(self.sim.people.alive)
        if not n_agents:
            return []

        environment  = self.sim.demographics['environmentalpool']
        envpars      = environment.pars.transmission
        trans_pars   = self.pars.transmission

        # Susceptible
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids
        if not len(susc_uids):
            return []

        # Exposure from environment
        self.exposure_amount[susc_uids] = (environment.pars.transmission.env2ppl_exposure_rate.rvs(len(susc_uids))/typhoidsim.day2year)*dt
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids]/environment.pars.volume

        cfu_conc_prev = environment.sv.cfu_conc[ti - 1] if (ti - 1) >= 0 else environment.sv.cfu_conc[0]
        shed_scale = (envpars.rel_trans if hasattr(envpars, 'rel_trans') else 1.0)
        # CFU dose per exposure
        vol_factor = 1.0/n_agents
        self.cfu_dose_per_exposure[susc_uids] = cfu_conc_prev*vol_factor* shed_scale

        # Probability of infection
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Infectious -> environment
        # People who are infected or in certain states
        shedded_cfu = (self.rel_trans[self.infected]*self.infectiousness[self.infected]).sum()
        eff_shedding = (environment.pars.transmission.shedding_rate/typhoidsim.day2year)*dt
        cur_level = environment.sv.cfu_conc[ti]*environment.pars.volume + shedded_cfu*eff_shedding
        environment.sv.cfu_conc[ti] = cur_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti+1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        return new_cases


    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """Probability of infection from environment route"""
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - module.rel_sus[uids]*module.susceptibility[uids]*p_resp)**module.n_exposures[uids]
        return np.array(p_infc)


    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """Probability of infection from contact route"""
        p_infc = module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]
        return np.array(p_infc)


    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """Age-dependent mean of distribution of acute/subclinical durations (weeks -> days)."""
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        arr = np.ones(uids.size)
        arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_mean_le
        arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_mean_geq
        return arr


    @staticmethod
    def inf_dur_std(module, sim, uids):
        """Age-dependent std of distribution of acute/subclinical durations."""
        if uids is None:
            return np.array([])
        th_age = module.pars.inf_dur_th_age
        arr = np.zeros(uids.size)
        arr[sim.people.age[uids] < th_age]  = module.pars.inf_dur_std_le
        arr[sim.people.age[uids] >= th_age] = module.pars.inf_dur_std_geq
        return arr


    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """Return mean for prepatent duration distribution, depends on cfu_dose"""
        if uids is None:
            return []
        return np.array(module.partial_prep_dur_mean(module.cfu_dose[uids]))


    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """Return std for prepatent duration distribution, depends on cfu_dose"""
        if uids is None:
            return []
        return np.array(module.partial_prep_dur_std(module.cfu_dose[uids]))


    @staticmethod
    def unexp2susc_prob_function(module, sim, uids):
        """Default: all unexposed become susceptible."""
        return np.ones(len(uids))


    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Age-based probability, from Gauld 2018. People become susceptible as a
        function of age in a sigmoidal manner
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        dt      = sim.t.dt
        current_age = sim.people.age[uids]
        p2 = tyum.sigmoid(current_age,        sat_age, slope)
        p1 = tyum.sigmoid(current_age - dt, sat_age, slope)

        if sim.t.ti == 0:
            p_sus = p2
        else:
            p_sus = (p2 - p1)/(1.0 - p1)
        return np.array(p_sus)


    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """Chronic probability is scaled by gallstones prevalence."""
        mp = module.pars
        age_bins = tyu.digitize_ages_1yr(sim.people.age[uids])
        p_chro = mp.p_cpg*mp.p_gall[age_bins, sim.people.female[uids].astype(int)]
        return np.array(p_chro)


    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """Simpler version if gallstones not used"""
        mp = module.pars
        p_chro = mp.p_cpg
        return np.array(p_chro)


    def will_become_chronic_carrier(self, uids):
        """Apply d_chro distribution to see who becomes chronic"""
        return self.pars.d_chro.filter(uids)


    def set_prognoses(self, uids, source_uids=None):
        """
        Define the disease course for newly infected agents.
        """
        p  = self.pars
        ti = self.ti
        dt = self.t.dt

        # Mark infection states
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True
        self.infected[uids]     = True
        self.infected_ever[uids]= True
        self.n_infections[uids] = self.n_infections[uids]+1.0
        self.infectiousness[uids] = p.tai*p.tpri

        # Durations (in timesteps)
        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        # Decide who is acute vs subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acu_uids, scl_uids = acu_scl

        # Set time to acute and subclinical
        self.ti_acute[acu_uids] = ti + dur_pre[np.isin(uids, acu_uids)]
        self.ti_subclinical[scl_uids] = ti + dur_pre[np.isin(uids, scl_uids)]

        # If acute: set wait times for seeking treatment
        dur_wait = self.get_wait_duration(acu_uids)
        self.ti_seek_trtmnt[acu_uids] = self.ti_acute[acu_uids] + dur_wait

        # Chronic
        acu2chro = self.will_become_chronic_carrier(acu_uids)
        scl2chro = self.will_become_chronic_carrier(scl_uids)
        dur_acu   = self.get_acute_duration_by_age(acu2chro)
        dur_scl   = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + dur_scl

        # Some carriers might eventually recover
        chro2rec  = acu2chro[p.p_rec.rvs(acu2chro)].concat(
                     scl2chro[p.p_rec.rvs(scl2chro)])
        dur_chro    = self.get_chronic_duration(chro2rec)
        self.ti_recovered[chro2rec] = self.ti_chronic[chro2rec]+dur_chro

        # Death or recovery for those who do not become carriers
        can_die = np.setdiff1d(acu_uids, acu2chro)
        will_die= p.p_death.rvs(can_die)
        dead    = can_die[will_die]
        acu2rec = can_die[~will_die]
        scl2rec = np.setdiff1d(scl_uids, scl2chro)
        rec_uids= acu2rec.concat(scl2rec).concat(chro2rec)

        # set times for dead
        if dead.size:
            dur_dead = self.get_acute_duration_by_age(dead)
            self.ti_dead[dead] = self.ti_acute[dead]+dur_dead

        # times for recovered
        dur_a = self.get_acute_duration_by_age(acu2rec)
        dur_s = self.get_subclinical_duration_by_age(scl2rec)
        self.ti_recovered[acu2rec] = self.ti_acute[acu2rec]+dur_a
        self.ti_recovered[scl2rec] = self.ti_subclinical[scl2rec]+dur_s

        # set time to become susceptible again
        dur_rec = self.get_recovered_duration(rec_uids)
        self.ti_susceptible[rec_uids] = self.ti_recovered[rec_uids]+dur_rec
        return


    def get_prepatent_duration_by_exposure(self, uids):
        """Number of timesteps for the prepatent stage"""
        p = self.pars
        dt = self.t.dt
        dur_prep = p.dur_prep_dist.rvs(uids).astype(float)
        dur_prep = dur_prep*typhoidsim.day2year
        return sc.randround(dur_prep/dt)


    def get_acute_duration_by_age(self, uids):
        """Timesteps for acute stage"""
        p = self.pars
        dt= self.t.dt
        dur_acu = p.dur_inf_dist.rvs(uids)*tyd.days_per_week
        dur_acu = dur_acu*typhoidsim.day2year
        return sc.randround(dur_acu/dt)


    def get_subclinical_duration_by_age(self, uids):
        """Timesteps for subclinical stage"""
        p = self.pars
        dt= self.t.dt
        dur_scl = p.dur_inf_dist.rvs(uids)*tyd.days_per_week
        dur_scl = dur_scl*typhoidsim.day2year
        return sc.randround(dur_scl/dt)


    def get_wait_duration(self, uids):
        """Timesteps for time to treatment among acute cases"""
        p = self.pars
        dt= self.t.dt
        dur_wait = p.dur_wait2treatment.rvs(uids).astype(float)
        dur_wait = dur_wait*typhoidsim.day2year
        return sc.randround(dur_wait/dt)


    def get_recovered_duration(self, uids):
        """Timesteps for recovered state before returning to susceptible"""
        p = self.pars
        dt= self.t.dt
        dur_rec = p.dur_rec_dist.rvs(uids)
        dur_rec = dur_rec*typhoidsim.day2year
        return sc.randround(dur_rec/dt)


    def get_chronic_duration(self, uids):
        """Timesteps for chronic stage"""
        p = self.pars
        dt= self.t.dt
        dur_chro = p.dur_chro_dist.rvs(uids)*tyd.days_per_week
        dur_chro = dur_chro*typhoidsim.day2year
        return sc.randround(dur_chro/dt)


    def update_immunity(self, uids):
        """
        Adjust susceptibility after recovery from infection
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return


    def drc(self, cfu_dose):
        """
        Dose-response curve for environmental exposures
        p_resp = 1 - (1 + cfu_dose*((2^(1/alpha)-1)/N50))^(-alpha)
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        inner = 1.0 + cfu_dose*((2.0**(1.0/alpha)-1.0)/n50)
        p_resp= 1.0 - inner**(-alpha)
        return p_resp


    def update_results(self):
        """Compute results for this step"""
        super().update_results()
        ti = self.ti
        n_alive = np.count_nonzero(self.sim.people.alive)
        if not n_alive:
            return

        self.results.prevalence[ti] = self.results.n_infected[ti]/n_alive
        # new infections includes ones set at t=0
        new_inf = np.count_nonzero(self.ti_prepatent == ti)
        if ti == 0 and self.n_initial_cases:
            new_inf += self.n_initial_cases
        self.results.new_infections[ti] = new_inf

        self.results.cum_infections[ti] = np.sum(self.results.new_infections[:ti+1])
        self.results.new_susceptible[ti]= np.count_nonzero(self.ti_susceptible == ti)
        self.results.new_prepatent[ti] = np.count_nonzero(self.ti_prepatent == ti)
        self.results.new_acute[ti]     = np.count_nonzero(self.ti_acute == ti)
        self.results.cum_acute[ti]     = np.sum(self.results.new_acute[:ti+1])
        self.results.new_subclinical[ti] = np.count_nonzero(self.ti_subclinical == ti)
        self.results.new_chronic[ti]   = np.count_nonzero(self.ti_chronic == ti)
        self.results.new_recovered[ti] = np.count_nonzero(self.ti_recovered == ti)
        self.results.new_deaths[ti]    = np.count_nonzero(self.ti_dead == ti)
        self.results.cum_deaths[ti]    = np.sum(self.results.new_deaths[:ti+1])
        return


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Example alternative: move from unexposed to susceptible at ages 6 mo, 3 y, 6 y
    using probabilities from Gauld 2018.
    """
    p_sus = np.zeros(len(uids))

    _6m  = 0.5
    _3y  = 3.0
    _6y  = 6.0

    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_3y(uids[became_6y]).astype(float)
    return p_sus


def _detect_age_anniversary(sim, age_anniv):
    """
    Detect who crosses a certain fractional age boundary between the last step
    and this step.
    """
    dt = sim.t.dt
    prev_age    = sim.people.age - dt
    current_age = sim.people.age
    reached_anniv = (prev_age < age_anniv) & (current_age >= age_anniv)
    return reached_anniv


def _detect_birthday(sim):
    """
    Example function to detect birthdays if dt<=1
    """
    dt = sim.t.dt
    prev_age = sim.people.age - dt
    curr_age = sim.people.age
    had_bday = (curr_age.astype(int) - prev_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Return a function that takes an age and returns a param value,
    chosen from par_bin_values according to which bin the age is in.
    """
    def age_stratified_parameter(age):
        idx = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[idx]
    return age_stratified_parameter
