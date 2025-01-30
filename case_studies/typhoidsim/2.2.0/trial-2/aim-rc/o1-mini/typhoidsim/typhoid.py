
"""
Typhoid model compatible with the starsim library.
"""

import numpy as np
import sciris as sc
import starsim as ss

# Define the functions that are used as parameters
def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.

    Args:
        module: a starsim (disease) Module
        sim: the starsim Sim object (fully initialized)
        uids: the uids of the eligible people

    Returns:
        p_sus (array): array of probabilities for every agent in uids.
    """
    sat_age = module.pars.unexp2sus_saturation_age
    slope = module.pars.unexp2sus_slope
    # Define the sigmoid function
    p2 = 1 / (1 + np.exp(-slope * (sim.people.age[uids] - sat_age)))
    p1 = 1 / (1 + np.exp(-slope * (sim.people.age[uids] - sat_age - sim.dt)))
    if sim.t.ti == 0:
        p_sus = p2
    else:
        p_sus = (p2 - p1) / (1.0 - p1)
    return p_sus

def chronic_gall_prob_function(module, sim, uids):
    """
    Scale the probability of becoming a chronic carrier based on gallstone prevalence.

    Args:
        module: a starsim (disease) Module
        sim: the starsim Sim object (fully initialized)
        uids: the uids of the eligible people

    Returns:
        p_chro (array): array of probabilities for becoming chronic carriers.
    """
    mpars = module.pars
    age_ints = np.digitize(sim.people.age[uids], bins=mpars.gallstone_age_bins) - 1
    p_gall = mpars.gallstone_probs  # Should be a 2D array with shape (n_age_bins, n_sex)
    p_chro = mpars.p_cpg * p_gall[age_ints, sim.people.female[uids].astype(int)]
    return p_chro

def chronic_prob_function(module, sim, uids):
    """
    Use a fixed probability of becoming a chronic carrier.

    Args:
        module: a starsim (disease) Module
        sim: the starsim Sim object (fully initialized)
        uids: the uids of the eligible people

    Returns:
        p_chro (array): array of probabilities for becoming chronic carriers.
    """
    mpars = module.pars
    p_chro = np.full(len(uids), mpars.p_cpg)
    return p_chro

class Typhoid(ss.Infection):
    """
    Typhoid disease module for starsim. Implements the natural history of Typhoid infection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__(pars=pars, *args, **kwargs)

        # Define disease-specific parameters
        self.define_pars(
            # Initial transmission parameters
            init_prev=ss.bernoulli(p=0.005),  # Initial prevalence

            # Transition probabilities from unexposed to susceptible at different ages
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),

            # Combined unexposed to susceptible probability function
            p_unexp2sus=ss.bernoulli(p=unexp2sus_childhood_prob_function_gauld2018),

            # Parameters for the sigmoid function that determines susceptibility transition
            unexp2sus_saturation_age=20.0,    # Age after which 100% are susceptible
            unexp2sus_slope=1.0,              # Slope of the sigmoid function

            # Prepatent stage duration parameters, dependent on CFU dose
            prep_dur_dpars=ss.Pars(
                mean_dur_lo=ss.constant(v=10.0),    # Mean duration (weeks) for low dose
                mean_dur_me=ss.constant(v=20.0),    # Mean duration (weeks) for medium dose
                mean_dur_hi=ss.constant(v=30.0),    # Mean duration (weeks) for high dose
                std_dur_lo=ss.constant(v=2.0),      # Std duration (weeks) for low dose
                std_dur_me=ss.constant(v=3.0),      # Std duration (weeks) for medium dose
                std_dur_hi=ss.constant(v=4.0),      # Std duration (weeks) for high dose
            ),

            # CFU dose thresholds
            cfu_lo_me=5_050_000.0,   # Threshold to switch from low to medium dose
            cfu_me_hi=55_000_000.0,  # Threshold to switch from medium to high dose

            # Chronic carrier parameters
            p_cpg=ss.bernoulli(p=0.15),  # Probability of becoming chronic carrier given gallstones
            gallstone_age_bins=[0.0, 5.0, 15.0, 120.0],  # Age bins for gallstone probability
            gallstone_probs=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),  # Gallstone probabilities by age bin and sex

            # Recovery parameters
            p_rec=ss.bernoulli(p=0.0),  # Probability of recovering from chronic

            # Chronic carrier duration parameters
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state in weeks

            # Transmission parameters
            transmission=ss.Pars(
                # Environmental transmission parameters
                env2ppl_p_inf=ss.bernoulli(p=0.3),  # Probability of infection from environment
                # Contact transmission parameters
                exposure2contact_rate=1.0,  # Exposure rate per contact per time step
                ppl2ppl_p_inf=ss.bernoulli(p=0.05),  # Probability of infection per contact
                # Transmission route selection
                p_route=ss.random(),  # Random selection of transmission route
            ),
        )

        # Define disease-specific states
        self.define_states(
            ss.BoolArr("susceptible", default=False, label="Susceptible"),
            ss.BoolArr("infected", default=False, label="Infected"),
            ss.BoolArr("prepatent", default=False, label="Prepatent"),
            ss.BoolArr("acute", default=False, label="Acute"),
            ss.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.BoolArr("chronic", default=False, label="Chronic"),
            ss.BoolArr("recovered", default=False, label="Recovered"),
            ss.BoolArr("unexposed", default=True, label="Unexposed"),  # People start here
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount (CFUs)"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="Total CFU Dose"),
            ss.FloatArr("infectiousness", default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),
            ss.FloatArr("ti_infected", label="Time of Infection"),
            ss.FloatArr("ti_susceptible", label="Start of Susceptible State"),
            ss.FloatArr("ti_prepatent", label="Start of Prepatent Stage"),
            ss.FloatArr("ti_subclinical", label="Start of Subclinical Stage"),
            ss.FloatArr("ti_acute", label="Start of Acute Stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.FloatArr("ti_chronic", label="Start of Chronic Stage"),
            ss.FloatArr("ti_recovered", label="Time of Recovery"),
            ss.FloatArr("ti_dead", label="Time of Death"),
            ss.FloatArr("rel_sus", default=1.0, label="Relative Susceptibility"),
            ss.FloatArr("rel_trans", default=1.0, label="Relative Transmissibility"),
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),
        )

        # Define random number generators
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

        # Prepare prepatent duration functions based on CFU dose
        self.partial_prep_dur_mean,  self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Stratify immunity parameters by age
        self.imm_fixed_dur   = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / ss.typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay / ss.typhoidsim.days_per_year)
        self.imm_peak        = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        return

    def prepare_partial_prep_funs(self):
        """
        Prepare functions for prepatent duration based on CFU dose.
        """
        from functools import partial

        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdpars = self.pars.prep_dur_dpars

        return (
            partial(
                custom_sigmoid,
                l1=pdpars.mean_dur_lo.interpolate(),
                l2=pdpars.mean_dur_me.interpolate(),
                l3=pdpars.mean_dur_hi.interpolate(),
                x_12=th1, x_23=th2
            ),
            partial(
                custom_sigmoid,
                l1=pdpars.std_dur_lo.interpolate(),
                l2=pdpars.std_dur_me.interpolate(),
                l3=pdpars.std_dur_hi.interpolate(),
                x_12=th1, x_23=th2
            )
        )

    def init_post(self):
        """Initialize post-run state and seed initial cases"""
        super().init_post()
        # Make susceptible based on unexposed
        self.make_susceptible()

        # Seed initial cases if specified
        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            if len(initial_cases):
                self.set_prognoses(initial_cases)
                self.progress_to_prepatent(self.sim.ti)  # Incubation period
                self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0
        return

    def set_prognoses(self, uids, sources=None):
        """
        Set prognoses for newly infected agents, defining their disease progression.
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Assign durations for prepatent stage
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Determine who becomes acute or subclinical
        acu_scl = p.p_acute.filter(uids, both=True)
        if len(acu_scl):
            acute_uids, subclinical_uids = acu_scl
            self.ti_acute[acute_uids] = ti + dur_pre[np.isin(uids, acute_uids)]
            self.ti_subclinical[subclinical_uids] = ti + dur_pre[np.isin(uids, subclinical_uids)]
        else:
            acute_uids, subclinical_uids = ss.uids(), ss.uids()

        # Set time to seek treatment for acute cases
        if len(acute_uids):
            dur_wait = self.get_wait_duration(acute_uids)
            self.ti_seek_trtmnt[acute_uids] = ti + dur_wait

        # Determine chronic carriers
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subclinical_uids)

        # Set durations for becoming chronic
        if len(acu2chro_uids):
            dur_chro_acu = self.get_chronic_duration(acu2chro_uids)
            self.ti_chronic[acu2chro_uids] = ti + dur_chro_acu
            self.chronic[acu2chro_uids] = True
            self.acute[acu2chro_uids] = False
            self.infectiousness[acu2chro_uids] = p.tcri * p.tai
        if len(scl2chro_uids):
            dur_chro_scl = self.get_chronic_duration(scl2chro_uids)
            self.ti_chronic[scl2chro_uids] = ti + dur_chro_scl
            self.chronic[scl2chro_uids] = True
            self.subclinical[scl2chro_uids] = False
            self.infectiousness[scl2chro_uids] = p.tcri * p.tai

        # Recover from acute and subclinical stages
        treat_recov_uids = acu2chro_uids.concat(scl2chro_uids)
        if len(treat_recov_uids):
            dur_rec = self.get_recovered_duration(treat_recov_uids)
            self.ti_recovered[treat_recov_uids] = ti + dur_rec
            self.recovered[treat_recov_uids] = True
            self.acute[treat_recov_uids] = False
            self.subclinical[treat_recov_uids] = False
            self.infected[treat_recov_uids] = False

        # Deaths
        death_uids = p.p_death.filter(uids)
        if len(death_uids):
            self.sim.people.request_death(death_uids)
            dur_dead = self.get_acute_duration_by_age(death_uids)
            self.ti_dead[death_uids] = ti + dur_dead

        # Update susceptibility due to acquired immunity
        self.update_immunity(treat_recov_uids)
        return

    def make_susceptible(self):
        """
        Move individuals from unexposed to susceptible based on age-dependent probabilities.
        """
        never_exposed = self.unexposed.uids
        p_sus = self.pars.p_unexp2sus(module=self, sim=self.sim, uids=never_exposed)
        self.susceptible[never_exposed] = p_sus
        self.unexposed[never_exposed] = ~self.susceptible[never_exposed]
        self.ti_susceptible[never_exposed] = self.sim.ti
        return

    def infect(self):
        """
        Handle infection via transmission networks.
        Overridden from ss.Infection to implement Typhoid-specific transmission details.
        """
        new_cases, sources, networks = super().infect()

        if len(new_cases):
            # Assign CFU dose for new infections
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            # Set prognoses for new cases
            self.set_prognoses(new_cases)
            # Progress newly infected to prepatent stage
            self.progress_to_prepatent(self.sim.ti)
            self.infc_origin[new_cases] = ss.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle environmental transmission.
        """
        new_cases = super().make_new_cases_environmental()
        return new_cases

    def finalize(self):
        """
        Finalize the disease module by summarizing results.
        """
        super().finalize()
        return

    def update_immunity(self, uids):
        """
        Update susceptibility based on acquired immunity.
        """
        # Update susceptibility exponentially based on number of infections (p_ppi)
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    # Define functions to get durations, using starsim's distribution framework
    def get_prepatent_duration_by_exposure(self, uids):
        """
        Get durations for prepatent stage based on CFU dose.
        """
        # Get the mean and std durations based on CFU dose
        mean_dur = self.partial_prep_dur_mean(module=self, sim=self.sim, uids=uids)
        std_dur = self.partial_prep_dur_std(module=self, sim=self.sim, uids=uids)
        # Define the duration distribution for each agent
        dur_prep_dist = ss.lognorm_ex(mean=mean_dur, stdev=std_dur)
        dur_pre = dur_prep_dist.rvs()
        # Convert duration from weeks to timesteps
        dur_pre = sc.randround(dur_pre / (ss.typhoidsim.days_per_week * ss.typhoidsim.days_per_year) / self.sim.dt)
        return dur_pre

    def get_acute_duration_by_age(self, uids):
        """
        Get duration of acute stage based on age.
        """
        p = self.pars
        dur_acu = p.dur_inf_dist.rvs(mean=self.inf_dur_mean(module=self, sim=self.sim, uids=uids))
        dur_acu = dur_acu * ss.typhoidsim.days_per_week / ss.typhoidsim.days_per_year
        return sc.randround(dur_acu / self.sim.dt)

    def get_subclinical_duration_by_age(self, uids):
        """
        Get duration of subclinical stage based on age.
        """
        p = self.pars
        dur_scl = p.dur_inf_dist.rvs(std=self.inf_dur_std(module=self, sim=self.sim, uids=uids))
        dur_scl = dur_scl * ss.typhoidsim.days_per_week / ss.typhoidsim.days_per_year
        return sc.randround(dur_scl / self.sim.dt)

    def get_wait_duration(self, uids):
        """
        Get the duration before seeking treatment for acute cases.
        """
        p = self.pars
        dur_wait = p.dur_wait2treatment.rvs(uids)
        return sc.randround(dur_wait / ss.typhoidsim.days_per_year / self.sim.dt)

    def get_recovered_duration(self, uids):
        """
        Get the duration of the recovered state.
        """
        p = self.pars
        dur_rec = p.dur_rec_dist.rvs(uids)
        dur_rec = dur_rec * ss.typhoidsim.days_per_year / self.sim.dt
        return sc.randround(dur_rec / self.sim.dt)

    def get_chronic_duration(self, uids):
        """
        Get the duration of the chronic stage.
        """
        p = self.pars
        dur_chro = p.dur_chro_dist.rvs(uids)
        dur_chro = dur_chro * ss.typhoidsim.days_per_week / ss.typhoidsim.days_per_year
        return sc.randround(dur_chro / self.sim.dt)

    def validate_environment(self):
        """
        Validate environment-related parameters.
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
                ss.warn(msg)
        return
