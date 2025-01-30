
"""
Typhoid Disease Module for Starsim

This module defines the Typhoid disease model, incorporating the natural history
of the disease, transmission dynamics, and immunity within the Starsim framework.
It extends the `ss.Infection` class to leverage Starsim's built-in functionalities
for infectious diseases.

Author: [Your Name]
Date: [Date]
"""

import numpy as np
import sciris as sc
import starsim as ss

ss_int_ = ss.dtypes.int

__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Infection):
    """
    Typhoid Disease Module
    
    This module models the natural history and transmission dynamics of Typhoid
    within a population. It includes stages such as prepatent, acute, subclinical,
    chronic, recovered, and death. Transmission can occur via contact networks and
    the environment.
    
    Args:
        pars (dict or ss.Pars): A dictionary or `ss.Pars` object containing parameter values.
        *args: Additional positional arguments.
        **kwargs: Additional keyword arguments.
    """
    
    def __init__(self, pars=None, *args, **kwargs):
        """Initialize the Typhoid module with parameters."""
        super().__init__(*args, **kwargs)
        
        # Define default parameters
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),
            
            # NATURAL HISTORY PARAMETERS
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Probability moving from unexposed to susceptible at 6 months
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Probability moving from unexposed to susceptible at 3 years
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Probability moving from unexposed to susceptible at 6 years
            
            # Probability function for moving from unexposed to susceptible
            p_unexp2sus=ss.bernoulli(p=unexp2sus_childhood_prob_function_gauld2018),
            
            # Age parameters for susceptibility transition
            unexp2sus_saturation_age=20.0,    # Age after which 100% are susceptible
            unexp2sus_slope=1.0,              # Slope of the sigmoid function for susceptibility
            
            # Infection duration parameters
            inf_dur_th_age=30.0,               # Age threshold for infection duration parameters
            inf_dur_mean_le=1.172,             # Mean duration (weeks) for age < threshold
            inf_dur_std_le=0.483,              # Std duration (weeks) for age < threshold
            inf_dur_mean_geq=1.172,            # Mean duration (weeks) for age >= threshold
            inf_dur_std_geq=0.788,             # Std duration (weeks) for age >= threshold
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean_dur_function,
                                       stdev=self.inf_dur_std_dur_function),  # Duration distribution
            
            # Treatment seeking parameters
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),
            
            # Chronic carrier parameters
            p_cpg=0.15,                         # Probability of becoming a chronic carrier
            dur_chro_dist=ss.constant(v=102.0), # Duration of chronic carrier state (weeks)
            
            # Recovered state parameters
            dur_rec_dist=ss.constant(v=1.0),    # Duration of recovered state (days)
            
            # Death parameters
            p_death=ss.bernoulli(p=0.01),       # Probability of death from acute infection
            
            # Immunity parameters
            tai=40_000.0,                        # Acute infectiousness (CFU)
            tpri=0.5,                            # Relative susceptibility
            tsri=1.0,                            # Relative transmissibility
            tcri=0.241,                          # Relative chronic infectiousness
            tppi=0.98,                           # Protection per infection
            drc_alpha=0.175,                     # Dose-Response Curve alpha parameter
            drc_n50=1.11e6,                      # Dose-Response Curve N50 parameter
            
            # Environmental transmission parameters
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=0.0),          # Probability of infection from environment
                exposure2contact_rate=1.0,                  # Exposure rate to contact
                ppl2ppl_p_inf=ss.bernoulli(p=0.0),          # Infection probability from contact
                p_route=ss.uniform(),                        # Transmission route probability
            ),
            
            # Beta parameter (set to 1.0 as a placeholder)
            beta=1.0,
        )
        
        # Update parameters with user-supplied values
        self.update_pars(pars, **kwargs)
        
        # Define additional states related to immunity
        self.add_states(
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="Total CFU Dose"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),
            ss.FloatArr("ti_infected", label="Time of Infection"),
            ss.FloatArr("ti_susceptible", label="Time of Becoming Susceptible"),
            ss.FloatArr("ti_prepatent", label="Time of Prepatent Stage"),
            ss.FloatArr("ti_subclinical", label="Time of Subclinical Stage"),
            ss.FloatArr("ti_acute", label="Time of Acute Stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.FloatArr("ti_chronic", label="Time of Chronic Stage"),
            ss.FloatArr("ti_recovered", label="Time of Recovery"),
            ss.FloatArr("ti_dead", label="Time of Death"),
            ss.FloatArr("rel_sus", default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative Transmissibility"),
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),
        )
        
        # Define random number generators for transmission
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')
        
        # Initialize counters
        self.n_initial_cases = None
        
        return

    def init_pre(self, sim):
        """
        Initialize module-specific prerequisites before the simulation run.
        
        Args:
            sim (ss.Sim): The simulation object.
        """
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def validate_beta(self):
        """
        Validate the beta parameter to ensure it matches the networks in the simulation.
        """
        betamap = self._check_betas()
        self.betamap = betamap  # Store the beta mapping for later use
        return

    def validate_environment(self):
        """
        Validate the presence of the environmental transmission pool in demographics.
        """
        demographic_modules = self.sim.demographics
        environmental_key = "environmentalpool"
        if demographic_modules is not None and len(demographic_modules) > 0:
            if environmental_key in demographic_modules:
                self.pars.has_environment = True
            else:
                self.pars.has_environment = False
                msg = f"{environmental_key} module not found. Running simulation without environmental transmission."
                ss.warn(msg)
        else:
            self.pars.has_environment = False
            msg = "No demographic modules found. Running simulation without environmental transmission."
            ss.warn(msg)
        return

    def init_post(self):
        """
        Set initial values for all agent states and seed initial cases if provided.
        """
        super().init_post()
        self.make_susceptible()
        
        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter((self.susceptible).uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent()
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0
        return

    def prepare_partial_prep_funs(self):
        """
        Prepare partially evaluated functions for prepatent duration parameters based on CFU dose.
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
    def asymptomatic(self):
        """Individuals who are in prepatent, subclinical, or chronic stages."""
        return self.prepatent | self.subclinical | self.chronic

    @property
    def symptomatic(self):
        """Individuals who are in the acute stage."""
        return self.acute

    def init_results(self):
        """
        Initialize Result objects for tracking simulation outcomes.
        """
        super().init_results()
        npts = self.sim.t.npts
        self.results += [
            ss.Result(self.name, "prevalence", shape=npts, dtype=float, scale=False, label="Prevalence"),
            ss.Result(self.name, "new_infections", shape=npts, dtype=int, scale=True, label="New Infections"),
            ss.Result(self.name, "cum_infections", shape=npts, dtype=int, scale=True, label="Cumulative Infections"),
            ss.Result(self.name, "new_susceptible", shape=npts, dtype=int, scale=True, label="New Susceptible"),
            ss.Result(self.name, "new_prepatent", shape=npts, dtype=int, scale=True, label="New Prepatent"),
            ss.Result(self.name, "new_acute", shape=npts, dtype=int, scale=True, label="New Acute"),
            ss.Result(self.name, "cum_acute", shape=npts, dtype=int, scale=True, label="Cumulative Acute"),
            ss.Result(self.name, "new_subclinical", shape=npts, dtype=int, scale=True, label="New Subclinical"),
            ss.Result(self.name, "new_chronic", shape=npts, dtype=int, scale=True, label="New Chronic"),
            ss.Result(self.name, "new_recovered", shape=npts, dtype=int, scale=True, label="New Recovered"),
            ss.Result(self.name, "new_deaths", shape=npts, dtype=int, scale=True, label="New Dead"),
            ss.Result(self.name, "cum_deaths", shape=npts, dtype=int, scale=True, label="Cumulative Dead"),
        ]
        return

    def _check_betas(self):
        """
        Validate that each beta key corresponds to an existing network.
        
        Returns:
            betamap (dict): A mapping from network keys to their respective beta values.
        """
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
                        errormsg = f'No network found for beta parameter "{bkey}". Available networks: {netkeys}'
                        raise ValueError(errormsg)
        return betamap

    def make_susceptible(self):
        """
        Transition individuals from unexposed to susceptible based on age-dependent probabilities.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def update_death(self, uids):
        """
        Reset states for individuals who have died.
        
        Args:
            uids (ss.uids): UIDs of individuals who have died.
        """
        states = ["susceptible", "infected", "prepatent", "acute", "subclinical", "chronic", "recovered"]
        for state in states:
            self.statesdict[state][uids] = False
            self.statesdict[f"ti_{state}"][uids] = np.nan
        self.statesdict["unexposed"][uids] = False
        return

    def update_pre(self):
        """
        Update the progression of the disease by handling state transitions.
        """
        super().update_pre()
        self.progress_to_diseased()
        self.progress_to_chronic()
        self.progress_to_recovered()
        self.progress_to_susceptible()
        self.progress_to_dead()
        return

    def progress_to_prepatent(self):
        """
        Transition individuals from susceptible to prepatent stage.
        """
        susc2prep = self.infected.uids  # Individuals just infected are now in prepatent
        self.prepatent[susc2prep] = True
        self.susceptible[susc2prep] = False
        self.infected[susc2prep] = True
        self.infected_ever[susc2prep] = True
        self.n_infections[susc2prep] += 1.0
        self.infectiousness[susc2prep] = self.pars.tai * self.pars.tpri
        dur_pre = self.get_prepatent_duration_by_exposure(susc2prep)
        self.ti_prepatent[susc2prep] = self.sim.ti + dur_pre
        return

    def progress_to_diseased(self):
        """
        Progress individuals from prepatent to acute or subclinical stages.
        """
        pre_to_acute = (self.prepatent & (self.ti_acute <= self.sim.ti)).uids
        pre_to_subcl = (self.prepatent & (self.ti_subclinical <= self.sim.ti)).uids
        
        # Acute transition
        self.acute[pre_to_acute] = True
        self.prepatent[pre_to_acute] = False
        self.infectiousness[pre_to_acute] = self.pars.tai
        
        # Subclinical transition
        self.subclinical[pre_to_subcl] = True
        self.prepatent[pre_to_subcl] = False
        self.infectiousness[pre_to_subcl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self):
        """
        Progress individuals from acute or subclinical stages to chronic carriers.
        """
        acu2chro = self.will_become_chronic_carrier(self.acute.uids)
        scl2chro = self.will_become_chronic_carrier(self.subclinical.uids)
        
        # Acute to chronic
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        self.ti_chronic[acu2chro] = self.sim.ti + dur_acu
        
        # Subclinical to chronic
        self.chronic[scl2chro] = True
        self.subclinical[scl2chro] = False
        self.infectiousness[scl2chro] = self.pars.tai * self.pars.tcri
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[scl2chro] = self.sim.ti + dur_scl
        return

    def progress_to_dead(self):
        """
        Transition individuals to death based on probability.
        """
        deaths = self.p_death.filter(self.acute.uids)
        if len(deaths):
            self.sim.people.request_death(deaths)
            self.update_death(deaths)
        return

    def progress_to_recovered(self):
        """
        Transition individuals from acute or subclinical stages to recovered state.
        """
        # Acute to recovered
        acu2rec = (self.acute & (self.ti_recovered <= self.sim.ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0
        
        # Subclinical to recovered
        scl2rec = (self.subclinical & (self.ti_recovered <= self.sim.ti)).uids
        self.recovered[scl2rec] = True
        self.subclinical[scl2rec] = False
        self.infected[scl2rec] = False
        self.infectiousness[scl2rec] = 0.0
        return

    def progress_to_susceptible(self):
        """
        Transition individuals from recovered to susceptible state based on immunity waning.
        """
        rec2susc = (self.recovered & (self.ti_susceptible <= self.sim.ti)).uids
        self.susceptible[rec2susc] = True
        self.recovered[rec2susc] = False
        self.update_immunity(rec2susc)
        return

    def update_immunity(self, uids):
        """
        Update susceptibility based on acquired immunity.
        
        Args:
            uids (ss.uids): UIDs of individuals whose immunity is updated.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def set_prognoses(self, uids, source_uids=None):
        """
        Set prognoses for newly infected individuals.
        
        Args:
            uids (ss.uids): UIDs of newly infected individuals.
            source_uids (ss.uids, optional): UIDs of infection sources.
        """
        if len(uids):
            self.set_address_prepatent(uids)
            self.infc_origin[uids] = tyd.TransmissionRoute.CONTACT.value
        return

    def set_address_prepatent(self, uids):
        """
        Address the transition to prepatent stage for newly infected individuals.
        
        Args:
            uids (ss.uids): UIDs of newly infected individuals.
        """
        self.ti_prepatent[uids] = self.sim.ti + self.get_prepatent_duration_by_exposure(uids)
        return

    def make_new_cases(self):
        """
        Handle transmission of pathogens and determine new infections via contact and environment.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Handle multiple transmission routes sequentially.
        """
        self.make_new_cases_contact()
        if self.pars.has_environment:
            self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle new cases arising from contact networks.
        """
        new_cases = []
        sources = []
        networks = []
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)
            beta = self.betamap.get(nkey, 1.0)  # Default beta=1.0 if not specified

            # Compute infection probabilities
            p_infc = self.pars.transmission.ppl2ppl_p_inf(filter_uids=net.get_inds(np.arange(len(net)))).astype(float)
            
            # Draw infections
            got_infected = self.pars.transmission.ppl2ppl_p_inf(net.edges.p2)
            new_cases_bool = got_infected

            # Append new cases
            infected_uids = net.edges.p2[new_cases_bool]
            sources_uids = net.edges.p1[new_cases_bool]
            new_cases.append(infected_uids)
            sources.append(sources_uids)
            networks.append(np.full(len(infected_uids), dtype=ss_int_, fill_value=i))

        # Tidy up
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
            # Assign CFU dose
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent()
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle new cases arising from environmental transmission.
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

        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = (susc).uids

        # Exposure
        self.exposure_amount[susc_uids] = (
            (environment.pars.transmission.exposure2contact_rate.rvs(susc_uids.size) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Infection
        p_infc_env = self.pars.transmission.env2ppl_p_inf(susc_uids)
        got_infected_env = self.pars.transmission.env2ppl_p_inf.filter(susc_uids)
        new_cases_env = susc_uids[got_infected_env]
        if len(new_cases_env):
            self.cfu_dose[new_cases_env] = self.cfu_dose_per_exposure[new_cases_env]
            self.set_prognoses(new_cases_env, source_uids=None)
            self.progress_to_prepatent()
            self.infc_origin[new_cases_env] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding
        effective_shedding = (
            (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        )
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = (
            environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
        )
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]
        
        return new_cases_env

    def drc(self, cfu_dose):
        """
        Dose-Response Curve for infection probability based on CFU dose.
        
        Args:
            cfu_dose (float or array): Number of CFUs received.
        
        Returns:
            p_response (float or array): Probability of infection.
        """
        p_response = 1.0 - (
            1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)
        ) ** (-self.pars.drc_alpha)
        return p_response

    def infection_prob_function_env(self, uids):
        """
        Calculate the probability of infection from the environment.
        
        Args:
            uids (ss.uids): UIDs of susceptible individuals.
        
        Returns:
            p_infc (np.ndarray): Probability of infection for each UID.
        """
        p_resp = self.drc(self.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (
            1.0 - (self.rel_sus[uids] * self.susceptibility[uids] * p_resp)
        ) ** self.n_exposures[uids]
        return p_infc

    def infection_prob_function_contact(self, uids):
        """
        Calculate the probability of infection from contact networks.
        
        Args:
            uids (ss.uids): UIDs of susceptible individuals.
        
        Returns:
            p_infc (np.ndarray): Probability of infection for each UID.
        """
        p_infc = self.rel_sus[uids] * self.susceptibility[uids] * self.p_resp[uids]
        return p_infc

    def summarize(self, how='default'):
        """
        Provide a summary of the simulation results.
        
        Args:
            how (str or dict): Summary method. 'default' uses predefined methods.
                                Can also provide a dictionary mapping result keys to summary methods.
        
        Returns:
            summary (dict): A dictionary containing summarized results.
        """
        summary = super().summarize(how)
        return summary


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-dependent probability of transitioning from unexposed to susceptible.
    Derived from Gauld et al 2018, Fig. 2B.
    
    Args:
        module (Typhoid): The Typhoid disease module.
        sim (ss.Sim): The simulation object.
        uids (ss.uids): UIDs of individuals eligible for transition.
    
    Returns:
        p_sus (np.ndarray): Probability of transitioning to susceptible for each UID.
    """
    sep = str(np.round(sim.dt, 3))
    sat_age = module.pars.unexp2sus_saturation_age
    slope = module.pars.unexp2sus_slope
    
    # Age-dependent sigmoid function
    p_sus = 1.0 / (1.0 + np.exp(-slope * (sim.people.age[uids] - sat_age)))
    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect individuals who have crossed a specific age anniversary.
    
    Args:
        sim (ss.Sim): The simulation object.
        age_anniversary (float): The age threshold to detect.
    
    Returns:
        reached_anniv (ss.uids): UIDs of individuals who have reached the age anniversary.
    """
    age_prev = sim.people.age - sim.dt
    age_current = sim.people.age
    reached_anniv = (age_prev < age_anniversary) & (age_current >= age_anniversary)
    return reached_anniv.uids


def _detect_birthday(sim):
    """
    Detect individuals who have had their birthday.
    
    Args:
        sim (ss.Sim): The simulation object.
    
    Returns:
        had_bday (ss.uids): UIDs of individuals who had their birthday.
    """
    age_prev = sim.people.age - sim.dt
    age_current = sim.people.age
    had_bday = (age_current.astype(int) - age_prev.astype(int)) == 1
    return had_bday.uids


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Stratify a parameter based on age bins.
    
    Args:
        age_bin_edges (np.ndarray): Edges of the age bins (ascending order).
        par_bin_values (np.ndarray): Parameter values corresponding to each age bin.
    
    Returns:
        age_stratified_parameter (callable): Function that returns parameter value based on age.
    
    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        age_stratified_parameter(25)  # Returns 0.0
    """
    def age_stratified_parameter(age):
        bin_index = np.digitize(age, age_bin_edges) - 1
        bin_index = np.clip(bin_index, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_index]
    
    return age_stratified_parameter
