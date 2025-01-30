
"""
Typhoid model compatible with the starsim library.
"""

import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum

ss_int_ = ss.dtypes.int

# Context-specific functions that can be used as parameters of the Typhoid module
__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Estimate the age-dependent probability of transitioning from
    unexposed to susceptible. From Gauld et al 2018, Fig. 2B.

    Args:
        module: A starsim Disease module.
        sim: The starsim Sim object (fully initialized).
        uids: The uids of the eligible people.

    Returns:
        p_sus (array): Array of probabilities for every agent in uids.
    """
    p_sus = np.zeros(len(uids))

    # Age thresholds in years
    _6m = 0.5  # 6 months
    _3y = 3.0  # 3 years
    _6y = 6.0  # 6 years

    # Detect whether people have reached/crossed their 'age' anniversaries
    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    # Assign probabilities based on age milestones
    p_sus[became_6m] = module.pars.p_unexp2sus_6m.rvs(uids[became_6m]).astype(float)
    p_sus[became_3y] = module.pars.p_unexp2sus_3y.rvs(uids[became_3y]).astype(float)
    p_sus[became_6y] = module.pars.p_unexp2sus_6y.rvs(uids[became_6y]).astype(float)

    return p_sus


def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect people who have crossed a specific age anniversary.

    Args:
        sim: The starsim Sim object.
        age_anniversary (float): The age milestone to detect.

    Returns:
        Boolean array indicating which agents have crossed the anniversary.
    """
    return (sim.people.age >= age_anniversary) & (sim.people.age - sim.dt < age_anniversary)


class Typhoid(ss.Infection):
    """
    Typhoid module that includes the natural history of the disease in a human
    agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        """Initialize with parameters"""
        super().__init__()
        self.define_pars(
            # Initial conditions and transmissibility beta
            init_prev=ss.bernoulli(p=0.005),

            # NATURAL HISTORY PARAMETERS
            # From never exposed/invulnerable to susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),  # Proportion at 6 months
            p_unexp2sus_3y=ss.bernoulli(p=0.29),  # Proportion at 3 years
            p_unexp2sus_6y=ss.bernoulli(p=0.61),  # Proportion at 6 years

            # Default mechanism to move agents from never exposed/invulnerable to susceptible to exposure
            p_unexp2sus=ss.bernoulli(p=unexp2sus_childhood_prob_function_gauld2018),
            unexp2sus_saturation_age=20.0,    # Age after which 100% are susceptible
            unexp2sus_slope=1.0,              # Slope of the sigmoid function

            # Prepatent stage, CFU-dose dependent
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),  # CFU dose-dependent duration params
            prep_dur_fun=tyum.double_sigmoid_tanh,                       # Sigmoid function for duration
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        stdev=self.prepatent_std_dur_function),

            cfu_lo_me=5_050_000.0,   # Threshold CFU for low dose
            cfu_me_hi=55_000_000.0,  # Threshold CFU for medium dose

            # Infection life cycle stages
            p_acute=ss.bernoulli(p=0.16),  # Probability of becoming acute

            # Age-dependent acute and subclinical duration distribution parameters
            inf_dur_th_age=30.0,     # Age threshold for acute/subclinical
            inf_dur_mean_le=1.172,   # Mean duration if age < threshold (weeks)
            inf_dur_std_le=0.483,    # Std duration if age < threshold (weeks)
            inf_dur_mean_geq=1.172,  # Mean duration if age >= threshold (weeks)
            inf_dur_std_geq=0.788,   # Std duration if age >= threshold (weeks)
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean_dur_function,
                                       stdev=self.inf_dur_std_dur_function),  # Duration distribution

            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, stdev=0.5430),  # Time to seek treatment (days)

            # Long-term stages
            # Chronic
            p_cpg=0.15,    # Base prob of becoming chronic given gallstones
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),    # Prob of becoming chronic
            p_gall=tyu.load_dataset("gallstone_probs"),    # Gallstone probability by age and sex
            p_rec=ss.bernoulli(p=0.0),           # Prob of recovering from chronic state
            dur_chro_dist=ss.constant(v=102.0),  # Duration of chronic state (weeks)

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),  # Duration of recovered state (days)

            # Death
            p_death=ss.bernoulli(p=0.01),   # Probability of dying from acute

            # IMMUNE SYSTEM-WITHIN HOST PARAMETERS
            # Infectiousness parameters
            tai=40_000.0,  # Acute infectiousness (CFUs)
            tpri=0.5,      # Relative prepatent infectiousness
            tsri=1.0,      # Relative subclinical infectiousness
            tcri=0.241,    # Relative chronic infectiousness
            tppi=0.98,     # Decrease in susceptibility per infection
            drc_alpha=0.175,  # Dose Response Curve alpha parameter
            drc_n50=1.11e6,   # Dose Response Curve N50 parameter

            # ENVIRONMENT PARAMETERS
            has_environment=None,

            # Transmission parameters
            transmission=ss.Pars(
                # Behavioral interaction parameters between people and environment
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),

                # Behavioral interaction parameters between people and other people in their contact networks
                exposure2contact_rate=1.0,  # Daily number of exposures
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),  # Probability of infection per contact

                # Multiroute transmission
                p_route=ss.uniform()  # Placeholder for transmission route selection
            ),

            # NOTE: Typhoid does not use beta, but starsim's networks expect it.
            # Set beta to 1/dt to neutralize its effect.
            beta=1.0  # This will be validated and adjusted to 1/dt in validate_beta
        )
        self.update_pars(pars, **kwargs)

        # Parametrization of prepatent duration distribution parameters (mean and std as functions of CFU dose)
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity waning parameters with respect to age
        self.pars.immunity_age_bins = sc.promotetoarray(self.pars.immunity_age_bins)
        self.pars.immunity_fixed_dur = sc.promotetoarray(self.pars.immunity_fixed_dur)
        self.pars.immunity_decay = sc.promotetoarray(self.pars.immunity_decay)
        self.pars.immunity_max_acq_response = sc.promotetoarray(self.pars.immunity_max_acq_response)

        self.imm_fixed_dur = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_fixed_dur / typhoidsim.days_per_year
        )
        self.imm_waning_time = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_decay / typhoidsim.days_per_year
        )
        self.imm_peak = stratify_parameter_by_age(
            self.pars.immunity_age_bins, self.pars.immunity_max_acq_response
        )

        # Define infection lifecycle states
        self.add_states(
            # Infection life cycle states
            ss.Arr("susceptible", dtype=float, default=0.0, label="Susceptible"),
            ss.Arr("infected", dtype=float, default=0.0, label="Infected"),
            ss.arrays.BoolArr("unexposed", default=True, label="Unexposed"),  # Born unexposed
            ss.arrays.BoolArr("prepatent", default=False, label="Prepatent"),  # Exposed state
            ss.arrays.BoolArr("acute", default=False, label="Acute"),
            ss.arrays.BoolArr("subclinical", default=False, label="Subclinical"),
            ss.arrays.BoolArr("chronic", default=False, label="Chronic"),
            ss.arrays.BoolArr("recovered", default=False, label="Recovered"),
            ss.arrays.BoolArr("infected_ever", default=False, label="Ever Infected"),

            # Immunity-related states
            ss.arrays.FloatArr("n_exposures", default=0.0, label="Number of Exposures"),
            ss.arrays.FloatArr("exposure_amount", default=0.0, label="Exposure Amount"),
            ss.arrays.FloatArr("cfu_dose_per_exposure", default=0.0, label="CFU Dose per Exposure"),
            ss.arrays.FloatArr("cfu_dose", default=0.0, label="CFU Dose"),
            ss.arrays.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.arrays.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.arrays.FloatArr("susceptibility", default=1.0, label="Susceptibility Level"),
            ss.arrays.FloatArr("immunity_acquired", default=0.0, label="Acquired Immunity Level"),

            # Probabilities
            ss.arrays.FloatArr("p_resp", default=0.0, label="Probability of Response to Infection"),
            ss.arrays.FloatArr("p_infc", default=0.0, label="Probability of Infection"),
            ss.arrays.FloatArr("p_route", default=0.0, label="Probability Route Draw"),
            ss.arrays.FloatArr("infc_origin", label="Origin of Infection"),

            # Timing states
            ss.arrays.FloatArr("ti_infected", label="Time of Infection"),
            ss.arrays.FloatArr("ti_susceptible", label="Time of Becoming Susceptible"),
            ss.arrays.FloatArr("ti_prepatent", label="Time of Prepatent Stage"),
            ss.arrays.FloatArr("ti_subclinical", label="Time of Subclinical Stage"),
            ss.arrays.FloatArr("ti_acute", label="Time of Acute Stage"),
            ss.arrays.FloatArr("ti_seek_trtmnt", label="Time to Seek Treatment"),
            ss.arrays.FloatArr("ti_chronic", label="Time of Chronic Stage"),
            ss.arrays.FloatArr("ti_recovered", label="Time of Recovery"),
            ss.arrays.FloatArr("ti_dead", label="Time of Death"),
        )

        # Define random number generators for make_new_cases
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = None

    def init_post(self):
        """
        Set initial values for all agent states, and seed new cases if initial
        prevalence is provided.
        """
        super().init_post()
        self.connect_to_environment()  # Assign environment pool
        self.set_n_infections_initial()
        self.update_infectiousness_initial()

        # Handle seeding of initial cases
        if self.pars.init_prev is not None:
            initial_cases = self.pars.init_prev.filter((self.infected_ever).uids)
            self.set_prognoses(initial_cases)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.n_initial_cases = len(initial_cases)
        else:
            self.n_initial_cases = 0.0

        self.recovered.sort(reverse=True)  # Sort recovered agents if needed
        return

    def connect_to_environment(self):
        """
        Connect the disease to the environment pool for environmental transmission.
        """
        self.envpool = self.sim.demographics['environmentalpool']
        self.envpool.pars.transmission = self.pars.transmission
        self.envpool.init_post()
        return

    def set_n_infections_initial(self):
        """
        Set the number of infections for initial cases.
        """
        if self.pars.init_prev is not None:
            self.n_infections[self.pars.init_prev.uids] = 1.0  # Assuming one prior infection
        return

    def update_infectiousness_initial(self):
        """
        Set the infectiousness for initial infections.
        """
        self.infectiousness[self.pars.init_prev.uids] = self.pars.tai
        return

    def make_susceptible(self):
        """
        Transition agents from unexposed to susceptible based on age-dependent probabilities.
        """
        never_exposed = self.unexposed.uids
        susceptible = self.p_unexp2sus.rvs(never_exposed, module=self)
        self.susceptible[never_exposed] = susceptible
        self.unexposed[never_exposed] = ~susceptible
        self.ti_susceptible[never_exposed] = self.sim.ti  # Record time of becoming susceptible
        return

    def set_prognoses(self, uids, sources=None):
        """
        Set prognoses (stage transitions) for newly infected agents.

        Args:
            uids (ss.uids): UIDs of agents newly infected.
            sources (ss.uids): UIDs of sources of infection (unused here).
        """
        p = self.pars
        ti = self.sim.ti
        dt = self.sim.dt

        # Set initial infection states
        self.ti_infected[uids] = ti
        self.infected[uids] = True
        self.infected_ever[uids] = True

        # Assign prepatent duration based on CFU dose
        dur_pre = self.get_prepatent_duration_by_exposure(uids)
        self.ti_prepatent[uids] = ti + dur_pre

        # Determine transition to acute or subclinical
        acu_scl = p.p_acute.rvs(uids, module=self).astype(bool)
        acute_uids = uids[acu_scl]
        subclinical_uids = uids[~acu_scl]

        # Assign durations for acute and subclinical stages
        dur_acute = self.get_acute_duration_by_age(acute_uids)
        dur_subclinical = self.get_subclinical_duration_by_age(subclinical_uids)

        self.ti_acute[acute_uids] = ti + dur_acute
        self.ti_subclinical[subclinical_uids] = ti + dur_subclinical

        # Handle chronic carriage
        acu2chro_uids = self.will_become_chronic_carrier(acute_uids)
        scl2chro_uids = self.will_become_chronic_carrier(subclinical_uids)

        dur_chro_acu = self.get_chronic_duration(acu2chro_uids)
        dur_chro_scl = self.get_chronic_duration(scl2chro_uids)

        self.ti_chronic[acu2chro_uids] = self.ti_acute[acu2chro_uids] + dur_chro_acu
        self.ti_chronic[scl2chro_uids] = self.ti_subclinical[scl2chro_uids] + dur_chro_scl

        # Handle recovery
        chro2rec_uids = acu2chro_uids[self.pars.p_rec.rvs(acu2chro_uids)]
        scl2rec_uids = scl2chro_uids[self.pars.p_rec.rvs(scl2chro_uids)]
        rec_uids = chro2rec_uids.concat(scl2rec_uids)

        dur_rec = self.get_recovered_duration(rec_uids)
        self.ti_recovered[rec_uids] = ti + dur_rec

        # Handle death
        can_die_uids = ss.setdiff1d(acute_uids, acu2chro_uids)
        will_die = self.pars.p_death.rvs(can_die_uids, module=self).astype(bool)
        dead_uids = can_die_uids[will_die]
        self.sim.people.request_death(dead_uids)
        if len(dead_uids):
            dur_wait = self.get_wait_duration(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_wait

        return

    def progress_to_prepatent(self, ti):
        """
        Handle transition from prepatent to acute/subclinical stages.
        """
        pass  # Transitions are handled in set_prognoses

    def progress_to_diseased(self, ti):
        """
        Handle transitions to diseased states (acute/subclinical).
        """
        pass  # Transitions are handled in set_prognoses

    def progress_to_chronic(self, ti):
        """
        Handle transitions to chronic state.
        """
        pass  # Transitions are handled in set_prognoses

    def progress_to_dead(self, ti):
        """
        Handle transitions to dead state.
        """
        pass  # Deaths are handled in set_prognoses

    def progress_to_recovered(self, ti):
        """
        Handle transitions to recovered state.
        """
        pass  # Recoveries are handled in set_prognoses

    def update_immunity(self, uids):
        """
        Update susceptibility based on number of infections.

        Args:
            uids (ss.uids): UIDs of agents recovering.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi) ** self.n_infections[uids]
        return

    # Transmission-related methods
    def make_new_cases(self):
        """
        Handle transmission routes and create new cases.
        """
        self.make_new_cases_sequential()
        return

    def make_new_cases_sequential(self):
        """
        Handle different transmission routes sequentially.
        """
        self.make_new_cases_contact()
        self.make_new_cases_environmental()
        return

    def make_new_cases_contact(self):
        """
        Handle contact-based transmission.
        """
        new_cases = []
        sources = []
        networks = []
        betamap = self.betamap
        dt = self.sim.dt

        for i, (nkey, net) in enumerate(self.sim.networks.items()):
            if not len(net):
                continue

            betas = betamap[nkey]
            edges = net.edges

            # Relative transmissibility
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # Iterate over source-target-beta triples
            for src, trg, beta in zip(edges.p1, edges.p2, betas[0]):
                if beta == 0:
                    continue

                # Calculate infection probability
                p_infc = self.rel_sus[trg] * self.susceptibility[trg] * self.p_resp[trg]
                infected = self.pars.transmission.ppl2ppl_p_inf(trg).filter(ss.uids(trg[infected]))

                if len(infected):
                    new_cases.append(infected)
                    sources.append(src)
                    networks.append(i)

        # Aggregate new cases
        if new_cases:
            new_cases = ss.uids.cat(new_cases)
            sources = ss.uids.cat(sources)
            networks = np.array(networks, dtype=ss_int_)

            # Assign CFU dose and set prognoses
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi + 0.1 * self.pars.cfu_me_hi
            self.set_prognoses(new_cases, sources)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return

    def make_new_cases_environmental(self):
        """
        Handle environmental transmission.
        """
        if not self.pars.has_environment:
            return []

        ti = self.sim.ti
        dt = self.sim.dt
        n_agents = np.count_nonzero(self.sim.people.alive)  # Current number of agents alive
        exposure_volume = 1.0 / n_agents  # Volume per agent

        environment = self.sim.demographics['environmentalpool']
        env_trans_pars = environment.pars.transmission
        trans_pars = self.pars.transmission

        # Determine susceptible individuals
        susc = self.susceptible.asnew(self.susceptible * self.rel_sus)
        susc_uids = (susc).uids

        # Exposure: Update exposure amounts
        self.exposure_amount[susc_uids] = (
            (trans_pars.env2ppl_exposure_rate.rvs(susc_uids.size) / tyd.day2year) * dt
        )
        self.n_exposures[susc_uids] = self.exposure_amount[susc_uids] / environment.pars.volume

        # Calculate CFU dose from environment
        self.cfu_dose_per_exposure[susc_uids] = (
            environment.sv.cfu_conc[ti - 1] * exposure_volume * env_trans_pars.rel_trans
        )

        # Infection probability based on CFU dose
        p_infc = self.pars.transmission.env2ppl_p_inf(self)
        new_cases = susc_uids[p_infc > self.rng_target.rvs(p_infc.size)]

        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases, source_uids=None)
            self.progress_to_prepatent(self.sim.ti)  # Incubation period
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding: Update environment CFU concentration
        effective_shedding = (
            (environment.pars.transmission.shedding_rate / tyd.day2year) * dt
        )
        shedded_cfu = (self.rel_trans[self.infected] * self.infectiousness[self.infected]).sum()
        current_level = environment.sv.cfu_conc[ti] * environment.pars.volume + shedded_cfu * effective_shedding
        environment.sv.cfu_conc[ti] = current_level / environment.pars.volume
        environment.sv.cfu_conc_buffer[(ti + 1) % environment.buffer_isteps] = environment.sv.cfu_conc[ti]

        return new_cases

    def update_results(self):
        """
        Update simulation results after each timestep.
        """
        super().update_results()
        res = self.results
        ti = self.sim.ti
        n_alive = np.count_nonzero(self.sim.people.alive)

        res.prevalence[ti] = res.n_infected[ti] / n_alive
        res.new_infections[ti] = np.count_nonzero(self.ti_infected == ti) + (
            self.n_initial_cases if ti == 0 else 0
        )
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


class AlreadyRunError(RuntimeError):
    """Raised if trying to re-run an already-run sim without re-initializing."""
    pass


def diff_sims(sim1, sim2, skip_key_diffs=False, skip=None, full=False, output=False, die=False):
    """
    Compute the difference of the summaries of two simulations, and print any
    values which differ.

    Args:
        sim1 (Sim/MultiSim/dict): Either a simulation/MultiSim object or the sim.summary dictionary.
        sim2 (Sim/MultiSim/dict): Ditto.
        skip_key_diffs (bool): Whether to skip keys that don't match between sims.
        skip (list): A list of values to skip.
        full (bool): Whether to print out all values (not just those that differ).
        output (bool): Whether to return the output as a string (otherwise print).
        die (bool): Whether to raise an exception if the sims don't match.

    **Example**::

        s1 = ss.Sim(diseases='sir', networks='random').run()
        s2 = ss.Sim(pars=dict(diseases='sir', networks='random')).run()
        ss.diff_sims(s1, s2)
    """
    if len(args) < 2:
        errormsg = "Must compare at least 2 sims"
        raise ValueError(errormsg)
    base = args[0]
    matches = []
    for other in args[1:]:
        diff = diff_sims(base, other, full=False, output=False, die=False)
        matches.append(not(diff))  # Return the opposite of the diff
    if full:
        return matches
    else:
        return all(matches)


def check_sims_match(*args, full=False):
    """
    Shortcut to using ss.diff_sims() to check if multiple sims match.

    Args:
        args (list): A list of 2 or more sims to compare.
        full (bool): If True, return whether each sim matches the first.

    **Example**::

        s1 = ss.Sim(diseases='sir', networks='random')
        s2 = ss.Sim(pars=dict(diseases='sir', networks='random'))
        s3 = ss.Sim(diseases=ss.SIR(), networks=ss.RandomNet())
        assert ss.check_sims_match(s1, s2, s3)
    """
    if len(args) < 2:
        errormsg = "Must compare at least 2 sims"
        raise ValueError(errormsg)
    base = args[0]
    summary1 = base.summarize()
    summaries = [summary1]
    for other in args[1:]:
        summary2 = other.summarize()
        summaries.append(summary2)
    # Compare each summary to the base
    for i, summary in enumerate(summaries[1:], start=2):
        if not diff_sims(base, summary, full=full):
            if full:
                return False
            else:
                return False
    return True


def demo(run=True, plot=True, summary=True, show=True, **kwargs):
    """
    Create a simple demo simulation for Starsim.

    Defaults to using the SIR model with a random network, but these can be configured.

    Args:
        run (bool): Whether to run the sim.
        plot (bool): Whether to plot the results.
        summary (bool): Whether to print a summary of the results.
        show (bool): Whether to display the plot.
        kwargs (dict): Passed to ss.Sim().

    **Examples**::

        ss.demo()  # Run, plot, and show results.
        ss.demo(diseases='hiv', networks='mf')  # Run with different defaults.
    """
    pars = sc.mergedicts(dict(diseases='sir', networks='random'), kwargs)
    sim = ss.Sim(pars=pars)
    if run:
        sc.heading('Running demo:')
        sim.run()
        if summary:
            sc.heading('Results:')
            print(sim.summary)
            if plot:
                sim.plot()
                if show:
                    plt.show()
    return sim
