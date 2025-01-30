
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
        super().__init__(pars=pars, *args, **kwargs)
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion at 6 months
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion at 3 years
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion at 6 years

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which all are susceptible
            unexp2sus_slope=1.0,              # Slope of susceptibility increase

            # Prepatent stage, the parameters of the distribution of durations is CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),   # CFU dose-dependent duration distribution parameters, in days.
            prep_dur_fun=tyum.double_sigmoid_tanh,                        # Function for smooth parameter interpolation
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),  # Prepatent duration distribution

            # Thresholds for CFU doses
            cfu_lo_me=5_050_000.0,   # Low dose threshold
            cfu_me_hi=55_000_000.0,  # Medium dose threshold

            # Chronic parameters
            p_cpg=0.15,    # Base prob of becoming chronic
            d_chro=ss.bernoulli(p=0.175),  # Probability modifier based on gallstone prevalence
            p_gall=tyu.load_dataset("gallstone_probs"),    # Probability of having gallstones by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Probability of recovering from chronic state
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state, in weeks.

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state, in days.

            # Death
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute infection

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            infectiousness=0.0,
            n_infections=0.0,
            susceptibility=1.0,
            immunity_acquired=0.0,

            # Dose-response parameters
            drc_alpha=0.175,  # Parameter for dose-response curve
            drc_n50=1.11e6,   # Parameter for dose-response curve

            # Environmental parameters
            has_environment=None,
            # Transmission parameters
            transmission=ss.Pars(
                # Behavioral interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=0.0),  # Probability of infection from environment
                # Behavioral interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Daily exposure rate from contacts
                ppl2ppl_p_inf=ss.bernoulli(p=0.0),  # Infection probability from contacts
                # Multiroute transmission
                p_route=ss.uniform()  # Placeholder for transmission route selection
            ),

            beta=1.0,  # Placeholder for beta to satisfy starsim's network requirements
        )
        self.update_pars(pars, **kwargs)

        # Parametrisation of prepatent duration distribution parameters
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Immunity parametrisation
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_fixed_dur / tyd.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_decay / tyd.days_per_year
        )
        self.imm_peak = stratify_parameter_by_age(
            self.pars.immunity_age_bins,
            self.pars.immunity_max_acq_response
        )

        # Boolean and Float states
        self.define_states(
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

            # States that track immunity-related quantities or variables
            ss.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.FloatArr("cfu_dose", default=0.0, label="Total CFU Dose"),
            ss.FloatArr("infectiousness", default=0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", default=0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),
            ss.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),

            # States that track timing of events
            ss.FloatArr("ti_infected", label="Time of Infection"),
            ss.FloatArr("ti_susceptible", label="Time Became Susceptible"),
            ss.FloatArr("ti_prepatent", label="Time Entered Prepatent Stage"),
            ss.FloatArr("ti_subclinical", label="Time Entered Subclinical Stage"),
            ss.FloatArr("ti_acute", label="Time Entered Acute Stage"),
            ss.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.FloatArr("ti_chronic", label="Time Entered Chronic Stage"),
            ss.FloatArr("ti_recovered", label="Time of Recovery"),
            ss.FloatArr("ti_dead", label="Time of Death"),
        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

        return

    def init_post(self):
        """ Initialize objects and validate parameters after simulation setup """
        super().init_post()
        self.validate_beta()
        self.validate_environment()
        self.make_susceptible()

        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter(self.susceptible.uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0.0

        return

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
        Initialize Result objects specific to Typhoid.
        """
        super().init_results()
        npts = self.sim.npts
        self.results += [
            ss.Result(
                name="prevalence",
                label="Prevalence",
                dtype=float,
                shape=npts,
                scale=False,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_infections",
                label="New Infections",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="cum_infections",
                label="Cumulative Infections",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_susceptible",
                label="New Susceptible",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_prepatent",
                label="New Prepatent",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_acute",
                label="New Acute",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="cum_acute",
                label="Cumulative Acute",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_subclinical",
                label="New Subclinical",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_chronic",
                label="New Chronic",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_recovered",
                label="New Recovered",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="new_deaths",
                label="New Dead",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
            ss.Result(
                name="cum_deaths",
                label="Cumulative Dead",
                dtype=int,
                shape=npts,
                scale=True,
                timevec=self.sim.t.timevec
            ),
        ]
        return

    def _check_betas(self):
        """ Check that there's a network for each beta key """
        betamap = super()._check_betas()
        # Update beta to be dt as a placeholder
        for net_key, betas in betamap.items():
            betamap[net_key] = [self.sim.dt, self.sim.dt]
        return betamap

    def validate_environment(self):
        """
        Validate the presence of an environmental pool.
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
        else:
            self.pars.has_environment = False
            msg = f"No demographic modules found. Will run simulation without environmental transmission."
            ss.warn(msg)
        return

    # Methods that handle transitions between states
    def progress_to_prepatent(self, ti):
        """
        Transition agents from susceptible/unexposed to prepatent stage.
        """
        susc2prep = (self.prepatent & (self.ti_prepatent == ti)).uids
        self.prepatent[susc2prep] = True
        self.susceptible[susc2prep] = False
        self.unexposed[susc2prep] = False
        self.infected[susc2prep] = True
        self.infected_ever[susc2prep] = True
        self.n_infections[susc2prep] += 1.0
        self.infectiousness[susc2prep] = self.pars.tai * self.pars.tpri

    def progress_to_diseased(self, ti):
        """
        Transition agents from prepatent to acute or subclinical stages.
        """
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
        """
        Transition agents from acute or subclinical stages to chronic stage.
        """
        # Progress acute -> chronic
        acu2chro_uids = self.will_become_chronic_carrier(self.acute.uids)
        self.chronic[acu2chro_uids] = True
        self.acute[acu2chro_uids] = False
        self.infectiousness[acu2chro_uids] = self.pars.tai * self.pars.tcri

        # Progress subclinical -> chronic
        scl2chro_uids = self.will_become_chronic_carrier(self.subclinical.uids)
        self.chronic[scl2chro_uids] = True
        self.subclinical[scl2chro_uids] = False
        self.infectiousness[scl2chro_uids] = self.pars.tai * self.pars.tcri

    def progress_to_dead(self, ti):
        """
        Handle deaths from acute stage.
        """
        # Trigger deaths
        deaths = (self.ti_dead <= ti).uids
        if len(deaths):
            self.sim.people.request_death(deaths)
        return

    def progress_to_recovered(self, ti):
        """
        Transition agents from acute, subclinical, or chronic stages to recovered.
        """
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

    def make_new_cases(self):
        """
        Handle transmission of pathogens and determine new infections.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Sequentially handle different transmission routes.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle contact-based transmission and determine new acute/subclinical infections.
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

            p1p2b0 = [edges.p1, edges.p2, nbetas[0]]
            for src, trg, beta in [p1p2b0]:
                # Skip networks with no transmission
                if beta == 0:
                    continue

                # Calculate relative transmissibility
                self.p_resp[trg] = (
                    self.infectiousness[src] / self.pars.tai *
                    self.pars.transmission.exposure2contact_rate * dt
                )

                # Determine new infections based on probability
                new_cases_bool = self.pars.transmission.ppl2ppl_p_inf(trg)

                # Append new cases
                new_cases.append(trg[new_cases_bool])
                sources.append(src[new_cases_bool])
                networks.append(np.full(np.count_nonzero(new_cases_bool), dtype=ss_int_, fill_value=i))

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
            # Assign a high CFU dose to ensure appropriate prepatent durations
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return new_cases, sources, networks

    def make_new_cases_environmental(self):
        """
        Handle environmental transmission and determine new infections.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)  # Current number of alive agents
        exposure_volume = 1.0 / n_agents  # Exposure volume per agent

        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine susceptible individuals
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = susc.uids

        # EXPOSURE: Calculate CFU dose from environment
        self.exposure_amount[susc_uids] = (
            env_trans_pars.env2ppl_p_inf.rvs(susc_uids.size) / tyd.day2year * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate CFU dose per exposure
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # INFECTION OUTCOME: Determine who gets infected
        got_infected = trans_pars.env2ppl_p_inf(susc_uids)
        new_cases = susc_uids[got_infected]
        if len(new_cases):
            # Assign CFU dose based on exposure
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # SHEDDING: Transmission people -> environment
        effective_shedding = (
            env_trans_pars.shedding_rate / tyd.day2year * dt
        )
        shedded_cfu = (
            (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        )
        current_level = (
            environment.sv.cfu_conc[ti] * environment.pars.volume +
            shedded_cfu * effective_shedding
        )

        # Update CFU concentration in environment
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    def set_prognoses(self, uids, source_uids=None):
        """
        Set the prognosis for newly infected individuals, determining their disease progression.
        """
        # Set prepatent duration
        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        self.ti_prepatent[uids] = self.sim.ti + dur_pre

        # Determine who becomes acute or subclinical
        acu_scl = self.pars.p_acute.filter(uids, both=True)
        acute_uids, subcl_uids = acu_scl

        # Set acute duration
        dur_acu = self.get_acute_duration_by_age(acute_uids)
        self.ti_acute[acute_uids] = self.sim.ti + dur_acu

        # Set subclinical duration
        dur_scl = self.get_subclinical_duration_by_age(subcl_uids)
        self.ti_subclinical[subcl_uids] = self.sim.ti + dur_scl

        # Determine who becomes chronic carrier
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subcl_uids)

        # Set chronic durations
        dur_chro_acu = self.get_chronic_duration(acu2chro_uids)
        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_chro_acu

        dur_chro_scl = self.get_chronic_duration(scl2chro_uids)
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_chro_scl

        # Determine who recovers from chronic state
        chro2rec_uids = acu2chro_uids.concat(scl2chro_uids)[self.pars.p_rec.rvs(acu2chro_uids.concat(scl2chro_uids))]
        dur_rec = self.get_recovered_duration(chro2rec_uids)
        self.ti_recovered[chro2rec_uids] = self.ti_chronic[chro2rec_uids] + dur_rec

        # Handle deaths from acute stage
        can_die_uids = np.setdiff1d(acute_uids, acu2chro_uids)
        will_die = self.pars.p_death.rvs(can_die_uids)
        acu2rec_uids = can_die_uids[~will_die]

        # Recovery for acute and subclinical who do not become chronic
        scl2rec_uids = np.setdiff1d(subcl_uids, scl2chro_uids)
        will_recover_uids = acu2rec_uids.concat(scl2rec_uids).concat(chro2rec_uids)
        dur_rec = self.get_recovered_duration(will_recover_uids)
        self.ti_susceptible[will_recover_uids] = self.ti_recovered[will_recover_uids] + dur_rec

        # Handle deaths
        dead_uids = can_die_uids[will_die]
        if len(dead_uids):
            dur_die = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_die

        return

    def update_immunity(self, uids):
        """
        Update immunity levels based on number of infections.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        # Additional immunity waning can be implemented here if needed
        return

    def drc(self, cfu_dose):
        """
        Dose-Response Curve: Calculate probability of infection based on CFU dose.
        """
        p_response = 1.0 - (1.0 + cfu_dose * ((2.0 ** (1.0 / self.pars.drc_alpha) - 1.0) / self.pars.drc_n50)) ** (-self.pars.drc_alpha)
        return p_response

    # Transmission-related methods
    def validate_beta(self):
        """ Validate beta parameters specific to Typhoid """
        super().validate_beta()
        # For Typhoid, set beta to sim.dt to neutralize its effect
        betamap = self._check_betas()
        for net_key in betamap.keys():
            betamap[net_key] = [self.sim.dt, self.sim.dt]  # Neutralize transmissibility
        return betamap

    def step(self):
        """
        Perform a single simulation timestep:
        - Update disease progression
        - Handle transmissions
        """
        # Update disease states
        self.update_pre()
        
        # Handle transmissions and determine new cases
        new_cases, sources, networks = self.make_new_cases()
        
        # Finalize timestep
        super().finish_step()
        return

    def finalize(self):
        """
        Finalize the simulation by computing cumulative sums and other final statistics.
        """
        super().finalize()

        # Compute cumulative infections and deaths are already handled in progress methods
        return

    def plot(self, fig=None, **kwargs):
        """ Plot Typhoid-specific results """
        # Only plot results related to Typhoid
        keys = [
            "prevalence",
            "new_infections",
            "cum_infections",
            "new_susceptible",
            "new_prepatent",
            "new_acute",
            "cum_acute",
            "new_subclinical",
            "new_chronic",
            "new_recovered",
            "new_deaths",
            "cum_deaths",
        ]
        sim = self.sim
        data = {k: sim.results[k].values for k in keys if k in sim.results}
        df = sc.dataframe(data, index=sim.results.timevec)
        df.plot(subplots=True, figsize=(12, 18), layout=(6, 2), title=[sim.results[k].full_label for k in keys if k in sim.results])
        plt.tight_layout()
        if fig is not None:
            return fig
        plt.show()
        return


# Context-Specific Function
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
    p_sus = np.zeros(len(uids))

    # Santiago de Chile case-specific parameters
    _6m = 0.5  # Age in years (6 months)
    _3y = 3.0  # Age in years (3 years)
    _6y = 6.0  # Age in years (6 years)

    # Detect if agents have reached their age milestones
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    # Assign probabilities based on age milestones
    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(uids[became_6m].size).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(uids[became_3y].size).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(uids[became_6y].size).astype(float)

    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect agents who have crossed a specific age_anniversary.

    Args:
        sim: The starsim Sim object.
        age_anniversary (float): The age threshold to detect.

    Returns:
        reached_anniv (ss.uids): UIDs of agents who have crossed the age_anniversary.
    """
    reached_anniv = (
        (sim.people.age >= age_anniversary) &
        (sim.people.age - sim.dt < age_anniversary)
    )
    return reached_anniv.uids


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin the given age falls into.

    Args:
        age_bin_edges (np.ndarray): The edges of the age bins. Should be in
            ascending order.
        par_bin_values (np.ndarray): The parameter values assigned to each age bin.
            Should be the of length age_bin_edges - 1.

    Returns:
        age_bin_function (callable): A function that takes an age
            and returns the parameter value for the bin that the age falls into.

    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        age_stratified_parameter = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        age_stratified_parameter(25)  # should return 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter
