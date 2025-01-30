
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
            init_prev=ss.random.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.random.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.random.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.random.bernoulli(p=0.61),

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.random.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent stage, the parameters of the distribution of durations is CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.random.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                                stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity parameters
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infected/Diseased stage, (acute and sublinical)
            p_acute=ss.random.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.random.lognorm_ex(mean=self.inf_dur_mean,
                                              stdev=self.inf_dur_std),
            dur_wait2treatment=ss.random.lognorm_ex(mean=2.33219066, stdev=0.5430),

            # Long-term stages
            p_cpg=0.15,
            d_chro=ss.random.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.random.bernoulli(p=0.0),
            dur_chro_dist=ss.random.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.random.constant(v=1.0),

            # Death
            p_death=ss.random.bernoulli(p=0.01),

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # ENVIRONMENT PARAMETERS
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.random.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.random.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.random.uniform()
            ),

            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Parametrisation of prepatent duration distribution parameters
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterisation of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = np.array(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak = stratify_parameter_by_age(self.pars.immunity_age_bins, self.pars.immunity_max_acq_response)

        # Boolean states
        self.add_states(
            ss.State(name="susceptible", default=False, dtype=bool, label="Susceptible"),
            ss.State(name="infected", default=False, dtype=bool, label="Infectious"),
            ss.State(name="unexposed", default=True, dtype=bool, label="Unexposed"),
            ss.State(name="prepatent", default=False, dtype=bool, label="Prepatent"),
            ss.State(name="acute", default=False, dtype=bool, label="Acute"),
            ss.State(name="subclinical", default=False, dtype=bool, label="Subclinical"),
            ss.State(name="chronic", default=False, dtype=bool, label="Chronic"),
            ss.State(name="recovered", default=False, dtype=bool, label="Recovered/Been Infected"),
            ss.State(name="infected_ever", default=False, dtype=bool, label="Ever Infected"),

            ss.State(name="n_exposures", default=0.0, dtype=float, label="Number of Exposures"),
            ss.State(name="exposure_amount", default=0.0, dtype=float, label="Number of Exposures"),
            ss.State(name="cfu_dose_per_exposure", default=0.0, dtype=float, label="Single environmental exposure amount (CFUs)"),
            ss.State(name="cfu_dose", default=0.0, dtype=float, label="Exposure amount (CFUs)"),
            ss.State(name="infectiousness", default=0.0, dtype=float, label="Infectiousness"),
            ss.State(name="n_infections", default=0.0, dtype=float, label="Number of Infections"),
            ss.State(name="susceptibility", default=1.0, dtype=float, label="Susceptibility Level"),
            ss.State(name="immunity_acquired", default=0.0, dtype=float, label="Acquired Immunity Level"),

            ss.State(name="p_resp", default=0.0, dtype=float, label="Probability of response to infection"),
            ss.State(name="p_infc", default=0.0, dtype=float, label="Probability of Infection"),
            ss.State(name="p_route", default=0.0, dtype=float, label="Probability Route Draw"),
            ss.State(name="infc_origin", dtype=float, label="Origin of infection"),

            ss.State(name="rel_sus", default=1.0, dtype=float, label="Relative susceptibility"),
            ss.State(name="rel_trans", default=1.0, dtype=float, label="Relative transmissibility"),

            ss.State(name="ti_infected", dtype=float, label="Time of infection"),
            ss.State(name="ti_susceptible", dtype=float, label="Start of susceptible state"),
            ss.State(name="ti_prepatent", dtype=float, label="Start of prepatent stage"),
            ss.State(name="ti_subclinical", dtype=float, label="Start of subclinical stage"),
            ss.State(name="ti_acute", dtype=float, label="Start of acute stage"),
            ss.State(name="ti_seek_trtmnt", dtype=float, label="Time to seek treatment"),
            ss.State(name="ti_chronic", dtype=float, label="Start of chronic stage"),
            ss.State(name="ti_recovered", dtype=float, label="Time of recovery"),
            ss.State(name="ti_dead", dtype=float, label="Time of death"),
        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.random.rand_raw(name='target')
        self.rng_source = ss.random.rand_raw(name='source')

        self.n_initial_cases = None

        return

    # Continue with the rest of the class methods, updating as needed...

