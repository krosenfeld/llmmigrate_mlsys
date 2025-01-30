
FILENAME: starsim/typhoid.py
'''python
"""
Typhoid module compatible with the starsim library.

This module defines the Typhoid disease dynamics, including transmission,
natural history, immunity waning, and interactions with the environment.
"""

import numpy as np
import sciris as sc
import starsim as ss

ss_int_ = ss.dtypes.int

__all__ = ['Typhoid', 'unexp2sus_childhood_prob_function_gauld2018']


class Typhoid(ss.Infection):
    """
    Typhoid disease module that includes the natural history of the disease in a human agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """
        Initialize the Typhoid disease module with parameters.

        Args:
            pars (dict or ss.Pars, optional): Dictionary or Pars object with parameters.
            *args: Additional arguments (not used).
            **kwargs: Additional keyword arguments for parameters.
        """
        super().__init>(*args, **kwargs)
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% of people are susceptible to exposure
            unexp2sus_slope=1.0,              # Slope of the sigmoid function

            # Prepatent stage parameters
            prep_dur_dpars=ss.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters
            prep_dur_fun=self.double_sigmoid_tanh,                     # Sigmoid function for duration parameters
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU low to medium
            cfu_me_hi=55_000_000.0,  # Threshold CFU medium to high

            # Infected/Diseased stage parameters
            p_acute=ss.bernoulli(p=0.16),  # Probability of becoming acute
            inf_dur_th_age=30.0,     # Age threshold for acute/subclinical duration
            inf_dur_mean_le=1.172,   # Mean duration if age < threshold, in weeks
            inf_dur_std_le=0.483,    # Std duration if age < threshold, in weeks
            inf_dur_mean_geq=1.172,  # Mean duration if age >= threshold, in weeks
            inf_dur_std_geq=0.788,   # Std duration if age >= threshold, in weeks
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean,
                                       stdev=self.inf_dur_std),     # Duration distribution
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # Time to seek treatment

            # Long-term stages parameters
            p_cpg=0.15,    # Base probability of becoming chronic
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Probability of becoming chronic modulated by gallstones
            p_gall=ss.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Probability of recovering from chronic state
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks

            # Recovered stage parameters
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days

            # Death parameters
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute infection

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Acute infectiousness (CFUs)
            tpri=0.5,      # Relative prepatent infectiousness
            tsri=1.0,      # Relative subclinical infectiousness
            tcri=0.241,    # Relative chronic infectiousness
            tppi=0.98,     # Decrease in susceptibility per infection
            drc_alpha=0.175,  # Dose-Response Curve parameter alpha
            drc_n50=1.11e6,   # Dose-Response Curve parameter N50

            # ENVIRONMENT PARAMETERS
            has_environment=None,

            # Transmission parameters
            transmission=ss.Pars(
                # Behavioural interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),

                # Behavioural interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Rate determining the daily number of exposures for the contact route
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # Probability of infection per contact

                # Multiroute transmission
                p_route=ss.uniform()  # Probability of choosing a transmission route
            ),

             beta=None, # Set beta to 1 to neutralize its effect in starsim networks
        )
        self.update_pars(pars, **kwargs)

        # Parametrization of prepatent duration distribution parameters
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur   =  self.stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/ss.days_per_year)
        self.imm_waning_time =  self.stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/ss.days_per_year)
        self.imm_peak        =  self.stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Define infection states
        self.define_states(
            # Infection life cycle states
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infectious"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),  # Born unexposed and immune
            ss.BoolArr("prepatent", default=False, label="Prepatent"),  # Exposed state
            ss.BoolArr("acute", default=False, label="Acute"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered/Been Infected"),
            ss.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # Immunity-related states
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose Per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="CFU Dose"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Probability tracking
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),

            # Timing of events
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

        # Initialize random number generators for different transmission routes
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

    def prepare_partial_prep_funs(self):
        """
        Partially evaluate functions that return parameters (mean and std) of the
        distribution of prepatent durations.
        """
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

    @staticmethod
    def stratify_parameter_by_age(age_bin_edges, par_bin_values):
        """
        Returns a callable that, given an age, returns the value of a parameter
        assigned to the age bin the given age falls into.

        Args:
            age_bin_edges (np.ndarray): The edges of the age bins. Should be in ascending order.
            par_bin_values (np.ndarray): The parameter values assigned to each age bin.
                                          Should be the of length age_bin_edges - 1.

        Returns:
            age_bin_function (callable): A function that takes an age and returns the parameter value
                                         for the bin that the age falls into.
        """
        def age_stratified_parameter(age):
            bin_index = tyum.digitize_age(age, age_bin_edges)
            return par_bin_values[bin_index]

        return age_stratified_parameter

    def infection_prob_function_env(self, sim, uids):
        """
        Calculate the probability of infection via the environmental route.

        Args:
            sim (Sim): The simulation object.
            uids (array-like): UIDs of agents exposed to the environment.

        Returns:
            np.ndarray: Array of infection probabilities for each UID.
        """
        # Dose-Response Curve
        p_resp = self.drc(self.cfu_dose_per_exposure[uids])

        # Calculate Probability of Infection
        p_infc = 1.0 - (1.0 - self.rel_sus[uids] * self.susceptibility[uids] * p_resp) ** self.n_exposures[uids]

        return np.array(p_infc)

    def infection_prob_function_contact(self, sim, uids):
        """
        Calculate the probability of infection via the contact route.

        Args:
            sim (Sim): The simulation object.
            uids (array-like): UIDs of agents exposed via contact.

        Returns:
            np.ndarray: Array of infection probabilities for each UID.
        """
        p_infc = self.rel_sus[uids] * self.susceptibility[uids] * self.p_resp[uids]
        return np.array(p_infc)

    def drc(self, cfu_dose):
        """
        Dose-Response Curve: Calculate the probability of infection based on CFU dose.

        Args:
            cfu_dose (float or np.ndarray): Colony Forming Units dose received.

        Returns:
            np.ndarray: Probability of infection.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0**(1.0/self.pars.drc_alpha) - 1.0)/self.pars.drc_n50))**(-self.pars.drc_alpha)
        return p_response

    def set_prognoses(self, uids, sources=None):
        """
        Set prognoses for newly infected agents.

        Args:
            uids (array-like): UIDs of newly infected agents.
            sources (array-like, optional): UIDs of sources (infectors). Defaults to None.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set infection timing and states
        self.ti_infected[uids] = ti
        self.infected[uids] = True
        self.infected_ever[uids] = True

        # Determine prepatent durations based on CFU dose
        dur_prep = self.get_prepatent_duration_by_exposure(uids)
        self.ti_prepatent[uids] = ti + dur_prep.astype(float)

        # Determine progression to acute or subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        self.ti_acute[acute_uids] = ti + self.get_acute_duration_by_age(acute_uids)
        self.ti_subclinical[subcl_uids] = ti + self.get_subclinical_duration_by_age(subcl_uids)

        # Determine time to seek treatment for acute cases
        dur_wait = self.get_wait_duration(acute_uids)
        self.ti_seek_trtmnt[acute_uids] = self.ti_acute[acute_uids] + dur_wait

        # Determine progression to chronic state
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + self.get_chronic_duration(acu2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + self.get_chronic_duration(scl2chro_uids)

        # Handle recovery and death for acute cases
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = p.p_death.filter(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Handle recovery for subclinical cases
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(self.will_become_chronic_carrier(scl2rec_uids))

        # Determine recovery timings
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_recovered[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec

        # Handle death
        dead_uids = can_die_uids[will_die]
        if len(dead_uids):
            dur_acu = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu

        # Calculate readiness/post-processing
        self.update_immunity(will_recover_uids)

        return

    def make_new_cases_environmental(self):
        """
        Handle environmental transmission: expose susceptible agents and determine new infections.
        """
        if not self.pars.has_environment:
            return np.array([], dtype=int)

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)

        exposure_volume = 1.0 / n_agents  # Ensures proportional distribution of CFUs

        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine susceptible individuals
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        if len(susc_uids) == 0:
            return np.array([], dtype=int)

        # Exposure: Calculate exposure amounts
        self.exposure_amount[susc_uids] = (
            (env_trans_pars.env2ppl_p_inf.rvs(susc_uids.size) / ss.days_per_year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate CFU dose from environment
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.state_values.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Determine new infections
        p_infc = self.infection_prob_function_env(self.sim, susc_uids)
        new_cases = susc_uids[p_infc]

        if len(new_cases):
            # Assign CFU dose and set prognoses
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(ti)  # Handle incubation
            self.infc_origin[new_cases] = typhoidsim.TransmissionRoute.ENVIRONMENT.value

        # Update environmental CFU concentration based on shedding
        shedders = self.infected.uids
        shedded_cfu = (self.rel_trans[shedders] * self.infectiousness[shedders]).sum()
        current_level = environment.state_values.cfu_conc[ti] * environment.pars.volume + shedded_cfu * self.pars.transmission.exposure2contact_rate

        # Update CFU concentration
        environment.state_values.cfu_conc[ti] = current_level / environment.pars.volume
        environment.state_values.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.state_values.cfu_conc[ti]

        return new_cases

    def make_new_cases_contact(self):
        """
        Handle contact-based transmission: determine new infections via network contacts.
        """
        new_cases, sources, networks = super().make_new_cases()
        if len(new_cases):
            self.infc_origin[new_cases] = typhoidsim.TransmissionRoute.CONTACT.value
        return new_cases

    def update_immunity(self, uids):
        """
        Update susceptibility based on the number of infections.

        Args:
            uids (array-like): UIDs of agents who have recovered.
        """
        # Update susceptibility using exponential decrease based on number of infections
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def set_congenital(self, uids, sources=None):
        """
        Handle congenital transmission (not implemented).

        Args:
            uids (array-like): UIDs of congenital infections.
            sources (array-like, optional): UIDs of sources.
        """
        # Placeholder for congenital transmission handling
        pass

    def end_step(self):
        """
        Handle end-of-step processes specific to Typhoid.
        """
        super().end_step()

        # Handle any additional end-of-step processes if necessary
        return

    def finalize(self):
        """
        Finalize the disease module by calculating cumulative results.
        """
        super().finalize()
        self.results.cumulative[:] = np.cumsum(self.results.new)
        return

    # Helper Methods

    def prepare_partial_prep_funs(self):
        """
        Prepare partially evaluated functions for prepatent duration parameters.
        """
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

    @staticmethod
    def stratify_parameter_by_age(age_bin_edges, par_bin_values):
        """
        Stratify a parameter based on age bins.

        Args:
            age_bin_edges (np.ndarray): Edges of the age bins.
            par_bin_values (np.ndarray): Parameter values corresponding to each age bin.

        Returns:
            callable: Function that returns the parameter value for a given age.
        """
        def age_stratified_parameter(age):
            bin_index = tyum.digitize_age(age, age_bin_edges)
            return par_bin_values[bin_index]

        return age_stratified_parameter

    def get_prepatent_duration_by_exposure(self, uids):
        """
        Determine prepatent duration based on CFU dose.

        Args:
            uids (array-like): UIDs of agents exposed.

        Returns:
            np.ndarray: Array of prepatent durations in timesteps.
        """
        dur_prep = self.dur_prep_dist.rvs(uids).astype(float)  # in days
        dur_prep = dur_prep / ss.days_per_year             # convert to years
        return sc.randround(dur_prep / self.sim.dt)        # in timesteps

    def get_acute_duration_by_age(self, uids):
        """
        Determine acute duration based on age.

        Args:
            uids (array-like): UIDs of acute agents.

        Returns:
            np.ndarray: Array of acute durations in timesteps.
        """
        dur_acu = self.dur_inf_dist.rvs(uids) * ss.days_per_week  # in days
        dur_acu = dur_acu / ss.days_per_year                      # convert to years
        return sc.randround(dur_acu / self.sim.dt)               # in timesteps

    def get_subclinical_duration_by_age(self, uids):
        """
        Determine subclinical duration based on age.

        Args:
            uids (array-like): UIDs of subclinical agents.

        Returns:
            np.ndarray: Array of subclinical durations in timesteps.
        """
        dur_scl = self.dur_inf_dist.rvs(uids) * ss.days_per_week  # in days
        dur_scl = dur_scl / ss.days_per_year                      # convert to years
        return sc.randround(dur_scl / self.sim.dt)               # in timesteps

    def get_wait_duration(self, uids):
        """
        Determine duration until treatment-seeking.

        Args:
            uids (array-like): UIDs of agents seeking treatment.

        Returns:
            np.ndarray: Array of wait durations in timesteps.
        """
        dur_wait = self.dur_wait2treatment.rvs(uids).astype(float)  # in days
        dur_wait = dur_wait / ss.days_per_year                       # convert to years
        return sc.randround(dur_wait / self.sim.dt)                 # in timesteps

    def get_recovered_duration(self, uids):
        """
        Determine duration of recovered state.

        Args:
            uids (array-like): UIDs of recovered agents.

        Returns:
            np.ndarray: Array of recovered durations in timesteps.
        """
        dur_rec = self.dur_rec_dist.rvs(uids)  # in days
        dur_rec = dur_rec / ss.days_per_year    # convert to years
        return sc.randround(dur_rec / self.sim.dt)  # in timesteps

    def get_chronic_duration(self, uids):
        """
        Determine duration of chronic state.

        Args:
            uids (array-like): UIDs of chronic agents.

        Returns:
            np.ndarray: Array of chronic durations in timesteps.
        """
        dur_chro = self.dur_chro_dist.rvs(uids) * ss.days_per_week  # in days
        dur_chro = dur_chro / ss.days_per_year                       # convert to years
        return sc.randround(dur_chro / self.sim.dt)                 # in timesteps

    def will_become_chronic_carrier(self, uids):
        """
        Determine which agents will become chronic carriers.

        Args:
            uids (array-like): UIDs of agents exposed.

        Returns:
            ss.uids: UIDs of agents who will become chronic carriers.
        """
        return self.d_chro.filter(uids)

    def make_susceptible(self):
        """
        Move agents from unexposed to susceptible based on age-dependent probabilities.
        """
        never_exposed = self.unexposed.uids
        p_sus = self.unexp2sus.filter(never_exposed)
        self.susceptible[never_exposed] = p_sus
        self.unexposed[never_exposed] = ~p_sus
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def summarize(self, how='default'):
        """
        Summarize the simulation results.

        Args:
            how (str or dict): How to summarize each result (e.g., 'mean', 'median', 'last').
                                Can be a dictionary mapping result keys to summary methods.

        Returns:
            sc.objdict: Summary statistics.
        """
        super().summarize(how=how)
        return self.summary


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from unexposed to susceptible.
    Based on Gauld et al. 2018, Fig. 2B.

    Args:
        module (Typhoid): The Typhoid disease module.
        sim (Sim): The simulation object.
        uids (array-like): UIDs of agents transitioning.

    Returns:
        np.ndarray: Array of probabilities for each UID.
    """
    sat_age = module.pars.unexp2sus_saturation_age
    slope = module.pars.unexp2sus_slope
    cps = module.prep_dur_dpars["cps"]  # Assuming 'cps' key exists in prep_dur_dpars

    p_sus = ss.utils.sigmoid(sim.people.age[uids], sat_age, slope)
    p_sus = 1.0 - (1.0 - p_sus)

    return p_sus

'''

# Refactored Typhoid Module Compatible with starsim Library

