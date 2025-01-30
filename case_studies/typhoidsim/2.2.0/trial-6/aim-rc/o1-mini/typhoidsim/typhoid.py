
"""
Typhoid Disease Module for Starsim

This module defines the Typhoid disease within the Starsim framework, modeling the natural history
of the disease, including states such as susceptible, infected, prepatent, acute, subclinical, chronic,
recovered, and dead. It incorporates parameters for transmission, immunity, and disease progression.

Author: [Your Name]
Date: [Date]
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

ss_int = ss.dtypes.int


# Context-specific functions that can be used as parameters of the Typhoid module
__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


class Typhoid(ss.Infection):
    """
    Typhoid Disease Module

    This class models the Typhoid disease, including its natural history and transmission dynamics.
    It inherits from the `ss.Infection` base class provided by the Starsim library.

    Args:
        pars (dict or ss.Pars): Parameters for the Typhoid simulation.
        *args: Additional positional arguments (not used).
        **kwargs: Additional keyword arguments passed to the base class.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize the Typhoid disease module with parameters."""
        super().__init__()
        
        # Define default parameters
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # Transition probabilities from unexposed/invulnerable to susceptible at specific ages
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # At 6 months
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # At 3 years
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # At 6 years

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% are susceptible
            unexp2sus_slope=1.0,              # Slope of the sigmoid function

            # Prepatent stage: Parameters for duration distributions
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function for mean and std based on CFU dose
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            # CFU thresholds for dose-dependent parameters
            cfu_lo_me=5_050_000.0,   # Threshold to switch from low to medium dose
            cfu_me_hi=55_000_000.0,  # Threshold to switch from medium to high dose

            # Infected/Diseased stage parameters
            p_acute=ss.bernoulli(p=0.16),  # Probability of becoming acute
            inf_dur_th_age=30.0,           # Age threshold for acute/subclinical durations
            inf_dur_mean_le=1.172,         # Mean duration for age < threshold (weeks)
            inf_dur_std_le=0.483,          # Std duration for age < threshold (weeks)
            inf_dur_mean_geq=1.172,        # Mean duration for age >= threshold (weeks)
            inf_dur_std_geq=0.788,         # Std duration for age >= threshold (weeks)
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean_dur_function,
                                       stdev=self.inf_dur_std_dur_function),  # Acute/Subclinical duration distribution
            dur_wait2treatment=ss.lognorm_ex(mean=2.332, stdev=0.543),    # Time to seek treatment (days)

            # Long-term stages: Chronic
            p_cpg=0.15,                              # Base probability of becoming chronic
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),  # Probability adjusted by gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),           # Gallstone probabilities by age and sex
            p_rec=ss.bernoulli(p=0.0),                             # Probability of recovering from chronic
            dur_chro_dist=ss.constant(v=102.0),                   # Duration of chronic state (weeks)

            # Recovered stage
            dur_rec_dist=ss.constant(v=1.0),                       # Duration of recovered state (days)

            # Death parameters
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute stage

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,                  # Acute infectiousness (CFUs)
            tpri=0.5,                      # Relative prepatent infectiousness
            tsri=1.0,                      # Relative subclinical infectiousness
            tcri=0.241,                    # Relative chronic infectiousness
            tppi=0.98,                     # Decrease in susceptibility per infection
            drc_alpha=0.175,               # Dose-Response Curve alpha parameter
            drc_n50=1.11e6,                # Dose-Response Curve N50 parameter

            # ENVIRONMENT PARAMETERS
            has_environment=None,

            # Transmission parameters
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,  # Daily exposure rate for contact routes
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(),        # Placeholder for transmission route selection
            ),

            beta=None,  # Placeholder for beta required by networks
        )
        self.update_pars(pars, **kwargs)

        # Parameterization for prepatent duration based on CFU dose
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization for immunity waning based on age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / tyd.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_decay / tyd.days_per_year
        )
        self.imm_peak = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_max_acq_response
        )

        # Define boolean states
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

            # Immunity-related states
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="Total CFU Dose"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Probabilities and origins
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

        # Define random number generators for making new cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

    def init_post(self):
        """
        Initialize post-preparation steps, including setting up initial susceptibilities
        and seeding initial infections if provided.
        """
        super().init_post()
        self.set_network_states()
        self.add_pairs()
        return

    def set_network_states(self):
        """
        Set network-specific states, if any. This can include setting up
        contact probabilities, adjusting transmission rates based on network properties, etc.
        """
        for network in self.sim.networks():
            network.set_network_states(self.sim.people)
        return

    def make_susceptible(self):
        """
        Move individuals from the unexposed state to the susceptible state based
        on predefined probabilities at specific age milestones.
        """
        never_exposed = self.unexposed.uids
        self.susceptible[never_exposed] = self.pars.p_unexp2sus.rvs(never_exposed)
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti  # Record the time of becoming susceptible
        return

    def update_immunity(self, uids):
        """
        Update the susceptibility of individuals based on the number of infections
        they have experienced, modeling immunity waning.

        Args:
            uids (ss.uids): Indices of individuals whose immunity should be updated.
        """
        # Update susceptibility based on the number of infections (exponential decrease)
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    def set_prognoses(self, uids, source_uids=None):
        """
        Assign prognoses to newly infected individuals, setting their disease progression times.

        Args:
            uids (ss.uids): Indices of newly infected individuals.
            source_uids (ss.uids, optional): Indices of sources of infection.
        """
        # Log infections if logging is enabled
        if self.pars.log:
            self.log_infections(uids, source_uids)

        # Transition to prepatent stage
        self.progress_to_prepatent(self.sim.ti, uids)

        return

    def progress_to_prepatent(self, ti, uids):
        """
        Transition individuals to the prepatent stage, initializing their infection timings.

        Args:
            ti (int): Current timestep.
            uids (ss.uids): Indices of individuals transitioning to prepatent stage.
        """
        # Set timing for prepatent stage
        self.ti_prepatent[uids] = ti
        self.infected[uids] = True
        self.infected_ever[uids] = True

        # Assign prepatent duration based on exposure dose
        dur_prep = self.get_prepatent_duration_by_exposure(uids)
        self.ti_acute[uids] = ti + dur_prep  # Transition to acute stage
        self.ti_subclinical[uids] = ti + dur_prep  # Transition to subclinical stage

        # Determine whether they become acute or subclinical
        acu_scl = self.pars.p_acute.rvs(uids)
        acute_uids = uids[acu_scl]
        subcl_uids = uids[~acu_scl]

        # Assign durations for acute and subclinical stages
        dur_acu = self.get_acute_duration_by_age(acute_uids)
        dur_scl = self.get_subclinical_duration_by_age(subcl_uids)

        self.ti_acute[acute_uids] = ti + dur_prep[acu_scl] + dur_acu
        self.ti_subclinical[subcl_uids] = ti + dur_prep[~acu_scl] + dur_scl

        return

    def progress_to_diseased(self, ti):
        """
        Manage transitions from prepatent to acute and subclinical stages.

        Args:
            ti (int): Current timestep.
        """
        # Transition prepatent -> acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        self.acute[prep2acute] = True
        self.prepatent[prep2acute] = False
        self.infectiousness[prep2acute] = self.pars.tai * self.pars.tpri

        # Transition prepatent -> subclinical
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        self.subclinical[prep2subcl] = True
        self.prepatent[prep2subcl] = False
        self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri

        return

    def progress_to_chronic(self, ti):
        """
        Manage transitions from acute and subclinical stages to the chronic stage.

        Args:
            ti (int): Current timestep.
        """
        # Transition acute -> chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        self.chronic[acu2chro] = True
        self.acute[acu2chro] = False
        self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # Transition subclinical -> chronic
        sub2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        self.chronic[sub2chro] = True
        self.subclinical[sub2chro] = False
        self.infectiousness[sub2chro] = self.pars.tai * self.pars.tcri

        return

    def progress_to_dead(self, ti):
        """
        Manage deaths in the acute stage based on predefined probabilities.

        Args:
            ti (int): Current timestep.
        """
        # Identify individuals in the acute stage eligible for death
        can_die_uids = self.acute.uids
        will_die = self.pars.p_death.rvs(can_die_uids)

        # Assign death timings
        dead_uids = can_die_uids[will_die]
        dur_acu = self.get_acute_duration_by_age(dead_uids)
        self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu

        # Reset states for dead individuals
        if len(dead_uids):
            self.sim.people.request_death(dead_uids)
            self.update_death(dead_uids)

        return

    def progress_to_recovered(self, ti):
        """
        Manage transitions from acute and subclinical stages to the recovered stage.

        Args:
            ti (int): Current timestep.
        """
        # Transition acute -> recovered
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        self.recovered[acu2rec] = True
        self.acute[acu2rec] = False
        self.infected[acu2rec] = False
        self.infectiousness[acu2rec] = 0.0

        # Transition subclinical -> recovered
        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        self.recovered[sub2rec] = True
        self.subclinical[sub2rec] = False
        self.infected[sub2rec] = False
        self.infectiousness[sub2rec] = 0.0

        return

    def make_new_cases_contact(self):
        """
        Handle transmission through contact networks, determining new infections based on
        interactions within those networks.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self._check_betas()

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            nbetas = betamap[nkey]
            edges = net.edges

            # Relative Transmissibility: Relevant for sources
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # Define source, target, and beta for transmission
            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                if beta == 0:
                    continue

                # Calculate probability of infection
                self.p_resp[trg] = (
                    self.infectiousness[src] / self.pars.tai
                ) * (
                    self.pars.transmission.exposure2contact_rate / tyd.day2year
                ) * self.sim.dt

                # Determine infections based on probability
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)

                # Append new cases
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), dtype=ss_int, fill_value=i))

        # Consolidate new cases
        if len(new_cases) and len(sources):
            new_cases = ss.uids.cat(new_cases)
            new_cases, inds = new_cases.unique(return_index=True)
            sources = ss.uids.cat(sources)[inds]
            networks = np.concatenate(networks)[inds]
        else:
            new_cases = ss.uids()
            sources = ss.uids()
            networks = np.empty(0, dtype=ss_int)

        if len(new_cases):
            # Update CFU dose based on exposure
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti, new_cases)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle transmission through environmental exposure, determining new infections
        based on exposure to environmental pathogens.
        """
        if not self.pars.has_environment:
            return ss.uids()

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = self.sim.people.alive.count()
        exposure_volume = 1.0 / n_agents  # Normalize exposure based on population size
        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine susceptible individuals
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        # Exposure: Calculate CFU dose from environmental exposure
        self.exposure_amount[susc_uids] = (
            (environment.pars.transmission.env2ppl_p_inf.rvs(susc_uids.size) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Infection: Determine who gets infected based on CFU dose and immunity
        p_infc = self.pars.transmission.env2ppl_p_inf(susc_uids)
        got_infected = p_infc > self.sim.dists.rand(size=susc_uids.size)
        new_cases = susc_uids[got_infected]

        if len(new_cases):
            # Assign CFU dose and set prognoses
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(ti, new_cases)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shred infectiousness into environment
        effective_shedding = (
            (environment.pars.transmission.env2ppl_p_inf.v * dt)
        )
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    def summarize(self, how='default'):
        """
        Provide a summary of the simulation results for the Typhoid module.

        Args:
            how (str or dict): Method to summarize results. Options include:
                - 'mean': Average over time.
                - 'median': Median over time.
                - 'last': Final value.
                - dict: Specific methods for specific keys.
        
        Returns:
            summary (dict): A dictionary containing summarized results.
        """
        return super().summarize(how=how)

    # Additional helper methods can be defined as needed


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible based on Gauld et al. 2018, Fig. 2B.

    Args:
        module (ss.Disease): The Typhoid disease module.
        sim (ss.Sim): The simulation object.
        uids (ss.uids): Indices of eligible individuals.

    Returns:
        p_sus (np.ndarray): Array of probabilities for transitioning to susceptible.
    """
    sat_age = module.pars.unexp2sus_saturation_age
    slope = module.pars.unexp2sus_slope
    p2 = tyum.sigmoid(sim.people.age[uids], sat_age, slope)
    p1 = tyum.sigmoid(sim.people.age[uids] - sim.dt, sat_age, slope)
    
    if sim.ti == 0:
        p_sus = p2
    else:
        p_sus = ((p2 - p1) / (1.0 - p1))
    
    return np.array(p_sus)


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Stratify a parameter based on age bins.

    Args:
        age_bin_edges (np.ndarray): Edges of the age bins (must be sorted).
        par_bin_values (np.ndarray): Parameter values for each age bin.

    Returns:
        age_bin_function (callable): Function that maps age to parameter value.
    """
    def age_bin_function(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges) - 1
        bin_index = np.clip(bin_index, 0, len(par_bin_values) - 1)
        return par_bin_values[bin_index]
    
    return age_bin_function
