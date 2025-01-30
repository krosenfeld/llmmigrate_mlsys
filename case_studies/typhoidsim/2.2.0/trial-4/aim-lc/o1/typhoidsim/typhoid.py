"""
Typhoid model, refactored for starsim library compatibility.
"""
import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim
import typhoidsim.utils as tyu
import typhoidsim.defaults as tyd
import typhoidsim.utils_math as tyum


__all__ = ["Typhoid", "unexp2sus_childhood_prob_function_gauld2018"]


# Helper function to detect crossing a specific "anniversary" age
def _detect_age_anniversary(sim, age_anniversary):
    """
    Detect which people have just crossed a specific age_anniversary, not necessarily a birthday.
    """
    prev_age = sim.people.age - sim.t.dt
    curr_age = sim.people.age
    crossed = (prev_age < age_anniversary) & (curr_age >= age_anniversary)
    return crossed


def _detect_birthday(sim):
    """
    Detect who had a birthday this timestep. Assumes dt<=1 and integer-based ages.
    """
    prev_int_age = sim.people.age - sim.t.dt
    curr_int_age = sim.people.age
    had_bday = (curr_int_age.astype(int) - prev_int_age.astype(int)) == 1
    return had_bday


def stratify_parameter_by_age(age_bin_edges, par_bin_values):
    """
    Returns a callable that, given an age, returns the value of a parameter
    assigned to the age bin into which that age falls.

    Example:
        age_bin_edges = np.array([0, 2, 5, 120])
        par_bin_values = np.array([904.4, 240.9, 0.0])
        age_strat_par = stratify_parameter_by_age(age_bin_edges, par_bin_values)
        val_25 = age_strat_par(25)  # returns 0.0
    """
    def age_stratified_parameter(age):
        bin_index = tyu.digitize_ages(age, age_bin_edges)
        return par_bin_values[bin_index]

    return age_stratified_parameter


def unexp2sus_childhood_prob_function_gauld2018(module, sim, uids):
    """
    Age-dependent probability of transitioning from unexposed to susceptible,
    based on Gauld et al. (2018), focusing on three milestones: 6 months, 3 years, 6 years.
    See module docstring for details.
    """
    p_sus = np.zeros(len(uids))

    _6m = 0.5   # age in years for "6 months"
    _3y = 3.0
    _6y = 6.0

    became_6m = _detect_age_anniversary(sim, _6m)
    became_3y = _detect_age_anniversary(sim, _3y)
    became_6y = _detect_age_anniversary(sim, _6y)

    # note: for those who just turned 6 months
    p_sus[became_6m] = module.pars.p_unexp2sus_6m(uids[became_6m]).astype(float)
    # note: for those who just turned 3 years
    p_sus[became_3y] = module.pars.p_unexp2sus_3y(uids[became_3y]).astype(float)
    # note: for those who just turned 6 years
    p_sus[became_6y] = module.pars.p_unexp2sus_6y(uids[became_6y]).astype(float)
    return p_sus


class Typhoid(ss.Infection):
    """
    A model of Typhoid fever dynamics, including multiple disease stages and
    environmental transmission, adapted for the new starsim library structure.

    This module extends ss.Infection to handle custom transitions and states.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(pars=None, *args, **kwargs)

        # Define parameters
        self.define_pars(
            init_prev=ss.bernoulli(p=0.005),

            # Movement from unexposed -> susceptible
            p_unexp2sus_6m=ss.bernoulli(p=0.14),
            p_unexp2sus_3y=ss.bernoulli(p=0.29),
            p_unexp2sus_6y=ss.bernoulli(p=0.61),
            p_unexp2sus=ss.bernoulli(p=self.unexp2sus_prob_gauld2018),
            unexp2sus_saturation_age=20.0,
            unexp2sus_slope=1.0,

            # Prepatent/incubation durations
            prep_dur_dpars=tyu.load_dataset("prepatent_dur_dist_pars"),
            prep_dur_fun=tyum.double_sigmoid_tanh,
            dur_prep_dist=ss.lognorm_ex(mean=self.prepatent_mean_dur_function,
                                        std=self.prepatent_std_dur_function),
            cfu_lo_me=5_050_000.0,
            cfu_me_hi=55_000_000.0,

            # Immunity
            immunity_age_bins=[0.75, 2.0, 5.0, 15.0, 125.0],
            immunity_fixed_dur=[940.4, 240.9, 0.0, 0.0],
            immunity_decay=[505.27, 505.27, 505.27, 505.27],
            immunity_max_acq_response=[1.0, 1.0, 1.0, 1.0],

            # Infection stage durations
            p_acute=ss.bernoulli(p=0.16),
            inf_dur_th_age=30.0,
            inf_dur_mean_le=1.172,
            inf_dur_std_le=0.483,
            inf_dur_mean_geq=1.172,
            inf_dur_std_geq=0.788,
            dur_inf_dist=ss.lognorm_ex(mean=self.inf_dur_mean, std=self.inf_dur_std),
            dur_wait2treatment=ss.lognorm_ex(mean=2.33219066, std=0.5430),

            # Chronic; gallstones
            p_cpg=0.15,
            d_chro=ss.bernoulli(p=self.chronic_gall_prob_function),
            p_gall=tyu.load_dataset("gallstone_probs"),
            p_rec=ss.bernoulli(p=0.0),
            dur_chro_dist=ss.constant(v=102.0),

            # Recovered
            dur_rec_dist=ss.constant(v=1.0),

            # Death from acute
            p_death=ss.bernoulli(p=0.01),

            # Infectiousness parameters
            tai=40_000.0,
            tpri=0.5,
            tsri=1.0,
            tcri=0.241,
            tppi=0.98,
            drc_alpha=0.175,
            drc_n50=1.11e6,

            # Environmental route
            has_environment=None,
            transmission=ss.Pars(
                env2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_env),
                exposure2contact_rate=1.0,
                ppl2ppl_p_inf=ss.bernoulli(p=self.infection_prob_function_contact),
                p_route=ss.uniform(), # placeholder
            ),

            # This disease doesn't use a standard network transmissibility "beta" directly;
            # but we must define it so that networks do not crash
            beta=None,
        )
        self.update_pars(pars, **kwargs)

        # Precompute partial functions for dose-based prepatent durations
        self.partial_prep_dur_mean, self.partial_prep_dur_std = self.prepare_partial_prep_funs()

        # Parameterization of immunity w.r.t. age
        self.pars.immunity_age_bins = np.array(self.pars.immunity_age_bins, dtype=float)
        self.pars.immunity_fixed_dur = np.array(self.pars.immunity_fixed_dur, dtype=float)
        self.pars.immunity_decay    = np.array(self.pars.immunity_decay,    dtype=float)
        self.pars.immunity_max_acq_response = np.array(self.pars.immunity_max_acq_response, dtype=float)

        self.imm_fixed_dur   = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                  self.pars.immunity_fixed_dur/typhoidsim.days_per_year)
        self.imm_waning_time = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                  self.pars.immunity_decay/typhoidsim.days_per_year)
        self.imm_peak        = stratify_parameter_by_age(self.pars.immunity_age_bins,
                                  self.pars.immunity_max_acq_response)

        # Define states
        self.define_states(
            ss.State("susceptible", default=False, label="Susceptible"),
            ss.State("infected", default=False, label="Infectious"),
            ss.State("unexposed", default=True, label="Unexposed"),
            ss.State("prepatent", default=False, label="Prepatent"),
            ss.State("acute", default=False, label="Acute"),
            ss.State("subclinical", default=False, label="Subclinical"),
            ss.State("chronic", default=False, label="Chronic"),
            ss.State("recovered", default=False, label="Recovered/Been Infected"),
            ss.State("infected_ever", default=False, label="Ever Infected"),

            ss.FloatArr("n_exposures", 0.0, label="Number of Exposures"),
            ss.FloatArr("exposure_amount", 0.0, label="Exposure Amount"),
            ss.FloatArr("cfu_dose_per_exposure", 0.0, label="Dose per Exposure"),
            ss.FloatArr("cfu_dose", 0.0, label="Dose (CFUs)"),
            ss.FloatArr("infectiousness", 0.0, label="Infectiousness"),
            ss.FloatArr("n_infections", 0.0, label="Number of Infections"),
            ss.FloatArr("susceptibility", 1.0, label="Susceptibility"),
            ss.FloatArr("immunity_acquired", 0.0, label="Acquired Immunity"),

            ss.FloatArr("p_resp", 0.0, label="Prob. of response"),
            ss.FloatArr("p_infc", 0.0, label="Prob. of Infection"),
            ss.FloatArr("p_route", 0.0, label="Prob. route draw"),
            ss.FloatArr("infc_origin", label="Origin of Infection"),

            ss.FloatArr("rel_sus", 1.0, label="Relative susceptibility"),
            ss.FloatArr("rel_trans", 1.0, label="Relative transmissibility"),

            ss.FloatArr("ti_infected", label="Time of infection"),
            ss.FloatArr("ti_susceptible", label="Time -> susceptible"),
            ss.FloatArr("ti_prepatent", label="Time -> prepatent"),
            ss.FloatArr("ti_subclinical", label="Time -> subclinical"),
            ss.FloatArr("ti_acute", label="Time -> acute"),
            ss.FloatArr("ti_seek_trtmnt", label="Time -> seek treatment"),
            ss.FloatArr("ti_chronic", label="Time -> chronic"),
            ss.FloatArr("ti_recovered", label="Time -> recovered"),
            ss.FloatArr("ti_dead", label="Time -> death"),
        )

        # RNGs for contact-based transmissions
        self.rng_target = ss.rand_raw(name='target')
        self.rng_source = ss.rand_raw(name='source')

        self.n_initial_cases = 0
        return


    #################################################################
    # Initialization
    #################################################################

    def init_pre(self, sim):
        """Run pre-initialization logic, e.g. validating parameters & environment."""
        super().init_pre(sim)
        self.validate_beta()
        self.validate_environment()
        return

    def init_post(self):
        """Handle initial states after sim's People have been created."""
        super().init_post()

        # Make some agents susceptible (i.e. unexposed -> susceptible transition)
        self.make_susceptible()

        # Initialize prevalence
        if self.pars.init_prev is not None:
            all_susceptible = self.susceptible.uids
            initial_cases = self.pars.init_prev.filter(all_susceptible)
            if len(initial_cases):
                self.set_prognoses(initial_cases)
                self.progress_to_prepatent(self.ti)
                self.n_initial_cases = len(initial_cases)
        return

    def validate_beta(self):
        """
        Typhoid doesn't use beta in the standard sense, but networks require it.
        If no beta is supplied, set it so that the net effect is ~1.0 per dt.
        """
        if 'beta' not in self.pars:
            errormsg = f"{self.name} is missing beta; and Typhoid requires a placeholder. Provided parameters: {sc.strjoin(self.pars.keys())}"
            raise sc.KeyNotFoundError(errormsg)

        if self.pars.beta is None:
            # Force a "beta" so that network code won't break; effectively 1.0 across dt
            self.pars.beta = 1.0 / self.t.dt

        # If user provided a single beta, apply it to all networks
        netdict = self.sim.networks
        if not netdict:
            return

        β = self.pars.beta
        if sc.isnumber(β):
            # Convert to a dict with [β,β]
            newdict = sc.objdict()
            for nkey in netdict.keys():
                newdict[nkey] = [β, β]
            self.pars.beta = newdict
        elif isinstance(β, dict):
            for k,v in β.items():
                if sc.isnumber(v):
                    β[k] = [v,v]
            self.pars.beta = β
        return

    def validate_environment(self):
        """Check if environment module is present; if not, set has_environment=False."""
        env_key = "environmentalpool"
        self.pars.has_environment = False
        if self.sim.demographics:
            if env_key in self.sim.demographics.keys():
                self.pars.has_environment = True
        return

    def init_results(self):
        """Set up results for Typhoid."""
        super().init_results()
        shape = self.t.npts
        tv    = self.t.timevec
        self.define_results(
            ss.Result('prevalence',     shape=shape, timevec=tv, dtype=float, scale=False, label='Prevalence'),
            ss.Result('new_infections', shape=shape, timevec=tv, dtype=int,   scale=True,  label='New Infections'),
            ss.Result('cum_infections', shape=shape, timevec=tv, dtype=int,   scale=True,  label='Cumulative Infections'),

            ss.Result('new_susceptible',  shape=shape, timevec=tv, dtype=int, scale=True, label='New Susceptible'),
            ss.Result('new_prepatent',    shape=shape, timevec=tv, dtype=int, scale=True, label='New Prepatent'),
            ss.Result('new_acute',        shape=shape, timevec=tv, dtype=int, scale=True, label='New Acute'),
            ss.Result('cum_acute',        shape=shape, timevec=tv, dtype=int, scale=True, label='Cumulative Acute'),
            ss.Result('new_subclinical',  shape=shape, timevec=tv, dtype=int, scale=True, label='New Subclinical'),
            ss.Result('new_chronic',      shape=shape, timevec=tv, dtype=int, scale=True, label='New Chronic'),
            ss.Result('new_recovered',    shape=shape, timevec=tv, dtype=int, scale=True, label='New Recovered'),
            ss.Result('new_deaths',       shape=shape, timevec=tv, dtype=int, scale=True, label='New Typhoid Deaths'),
            ss.Result('cum_deaths',       shape=shape, timevec=tv, dtype=int, scale=True, label='Cumulative Typhoid Deaths'),
        )
        return


    #################################################################
    # Standard infection overrides
    #################################################################

    def step_die(self, uids):
        """If a person is about to die, reset Typhoid states."""
        for state in [
            "susceptible","infected","prepatent","acute","subclinical","chronic","recovered",
            "unexposed"
        ]:
            self[state][uids] = False
            self[f"ti_{state}"][uids] = np.nan
        return

    def step_state(self):
        """
        Perform all autonomous transitions that happen for Typhoid this timestep,
        e.g. unexposed->susceptible, prepatent->acute/subclinical, etc.
        """
        self.make_susceptible()
        self.progress_to_diseased(self.ti)
        self.progress_to_chronic(self.ti)
        self.progress_to_recovered(self.ti)
        self.progress_to_dead(self.ti)
        return

    def step(self):
        """
        Typhoid's main step function: handle disease progression, then new infections (all routes).
        """
        self.step_state()
        new_cases = self.make_new_cases()
        return new_cases


    #################################################################
    # Disease progression methods
    #################################################################

    def make_susceptible(self):
        """
        Move unexposed individuals to susceptible. By default, the formula is age-based
        (unexp2sus_prob_gauld2018), or a user-supplied function in self.pars.p_unexp2sus.
        """
        never_exposed = self.unexposed.uids
        # Probability of transitioning unexposed->susceptible
        moveprob = self.pars.p_unexp2sus.filter(never_exposed)
        newly_susc = never_exposed[moveprob]
        if len(newly_susc):
            self.susceptible[newly_susc] = True
            self.unexposed[newly_susc] = False
            self.ti_susceptible[newly_susc] = self.ti
        return

    def progress_to_dead(self, ti):
        """Mark people about to die at this timestep."""
        dead_uids = (self.ti_dead <= ti).uids
        if len(dead_uids):
            self.sim.people.request_death(dead_uids)
        return

    def progress_to_prepatent(self, ti):
        """
        Move newly infected people to the prepatent stage, e.g. from susceptible.
        It's triggered in set_prognoses(), but we also finalize it here.
        """
        new_preps = (self.prepatent & (self.ti_prepatent == ti)).uids
        if len(new_preps):
            self.prepatent[new_preps] = True
            self.susceptible[new_preps] = False
            self.unexposed[new_preps] = False
            self.infected[new_preps] = True
            self.infected_ever[new_preps] = True
            self.n_infections[new_preps] += 1.0
            self.infectiousness[new_preps] = self.pars.tai * self.pars.tpri
        return

    def progress_to_diseased(self, ti):
        """
        Move prepatent -> acute or subclinical
        """
        # Prepatent->acute
        prep2acute = (self.prepatent & (self.ti_acute <= ti)).uids
        if len(prep2acute):
            self.acute[prep2acute] = True
            self.prepatent[prep2acute] = False
            self.infectiousness[prep2acute] = self.pars.tai

        # Prepatent->subclinical
        prep2subcl = (self.prepatent & (self.ti_subclinical <= ti)).uids
        if len(prep2subcl):
            self.subclinical[prep2subcl] = True
            self.prepatent[prep2subcl] = False
            self.infectiousness[prep2subcl] = self.pars.tai * self.pars.tsri
        return

    def progress_to_chronic(self, ti):
        """
        Move acute->chronic or subclinical->chronic
        """
        # acute->chronic
        acu2chro = (self.acute & (self.ti_chronic <= ti)).uids
        if len(acu2chro):
            self.chronic[acu2chro] = True
            self.acute[acu2chro] = False
            self.infectiousness[acu2chro] = self.pars.tai * self.pars.tcri

        # subclinical->chronic
        scl2chro = (self.subclinical & (self.ti_chronic <= ti)).uids
        if len(scl2chro):
            self.chronic[scl2chro] = True
            self.subclinical[scl2chro] = False
            self.infectiousness[scl2chro] = self.pars.tai * self.pars.tcri
        return

    def progress_to_recovered(self, ti):
        """Move acute/subclinical->recovered, then eventually recovered->susceptible."""
        # acute->recovered
        acu2rec = (self.acute & (self.ti_recovered <= ti)).uids
        if len(acu2rec):
            self.recovered[acu2rec] = True
            self.acute[acu2rec] = False
            self.infected[acu2rec] = False
            self.infectiousness[acu2rec] = 0.0

        # subclinical->recovered
        sub2rec = (self.subclinical & (self.ti_recovered <= ti)).uids
        if len(sub2rec):
            self.recovered[sub2rec] = True
            self.subclinical[sub2rec] = False
            self.infected[sub2rec] = False
            self.infectiousness[sub2rec] = 0.0

        # recovered->susceptible (again)
        rec2suc = (self.recovered & (self.ti_susceptible <= ti)).uids
        if len(rec2suc):
            self.susceptible[rec2suc] = True
            self.recovered[rec2suc] = False
            self.update_immunity(rec2suc)
        return


    #################################################################
    # Transmission
    #################################################################

    def make_new_cases(self):
        """
        Handle new infections from all routes: contact, environment, etc.
        Called by step().
        """
        new_contact = self.make_new_cases_contact()
        new_env     = self.make_new_cases_environmental()
        all_new     = sc.mergelists(new_contact[0], new_env)
        return all_new

    def make_new_cases_contact(self):
        """
        Create new infections via any direct contact networks (person->person).
        """
        new_cases = []
        sources   = []
        networks  = []

        # Validate the betas if needed
        beta_map = self.validate_beta()  # Or no-op if already validated
        netdict = self.sim.networks
        if not netdict:
            return ([], [], [])

        # For each network, compute transmissions
        for i, (nkey, net) in enumerate(netdict.items()):
            if not len(net):
                continue

            b0,b1 = beta_map[nkey] if isinstance(beta_map, dict) and nkey in beta_map else [1.0,1.0]
            edges = net.edges
            # Infectiousness in the source
            rel_trans = self.rel_trans.asnew(self.infectious * self.rel_trans)

            # Just do one direction for demonstration
            src, trg, betaval = edges.p1, edges.p2, b0
            if betaval == 0:
                continue

            # Probability of exposure
            self.p_resp[trg] = (self.infectiousness[src]/self.pars.tai)*rel_trans[src]*((self.pars.transmission.exposure2contact_rate/tyd.day2year)*self.t.dt)
            new_bool = self.pars.transmission.ppl2ppl_p_inf.filter(trg)
            if len(new_bool):
                new_cases.append(trg[new_bool])
                sources.append(src[new_bool])
                networks.append(np.full(len(new_bool), i, dtype=ss.dtypes.int))

        if len(new_cases)==0:
            return ([], [], [])

        # Combine new infections
        new_cases = ss.uids.cat(new_cases)
        new_cases, inds = new_cases.unique(return_index=True)
        sources = ss.uids.cat(sources)[inds]
        networks = np.concatenate(networks)[inds]

        # Everyone infected by contact route => set high dose
        if len(new_cases):
            self.cfu_dose[new_cases] = self.pars.cfu_me_hi*1.1
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.CONTACT.value

        return (new_cases, sources, networks)

    def make_new_cases_environmental(self):
        """
        Create new infections via environment, if environment is present.
        """
        if not self.pars.has_environment:
            return []
        ti = self.ti
        dt = self.t.dt

        env_mod = self.sim.demographics['environmentalpool']  # The environment module
        env_par = env_mod.pars.transmission
        own_par = self.pars.transmission

        # Who is susceptible?
        targ = self.susceptible.asnew(self.susceptible * self.rel_sus).uids
        if not len(targ):
            return []

        # Exposures from the environment
        self.exposure_amount[targ] = (env_mod.pars.transmission.env2ppl_exposure_rate.rvs(len(targ))/tyd.day2year)*dt
        self.n_exposures[targ] = self.exposure_amount[targ]/env_mod.pars.volume

        # CFU dose per exposure
        cfu_conc = env_mod.sv.cfu_conc[ti-1] if ti>0 else env_mod.sv.cfu_conc[0]
        exp_volume = 1.0/(max(1, self.sim.people.alive.count()))
        self.cfu_dose_per_exposure[targ] = cfu_conc*exp_volume*env_par.rel_trans

        # Probability infection
        # p_infc = own_par.env2ppl_p_inf(...) => calls infection_prob_function_env()
        new_bool = own_par.env2ppl_p_inf.filter(targ)
        new_cases = targ[new_bool]
        if len(new_cases):
            self.cfu_dose[new_cases] = self.cfu_dose_per_exposure[new_cases]
            self.set_prognoses(new_cases)
            self.progress_to_prepatent(self.ti)
            self.infc_origin[new_cases] = tyd.TransmissionRoute.ENVIRONMENT.value

        # Shedding back to environment
        # sum over all infected
        infected_uids = self.infected.uids
        total_shed = (self.rel_trans[infected_uids]*self.infectiousness[infected_uids]).sum()
        # partial
        eff_shed = (env_par.shedding_rate/tyd.day2year)*dt
        cfu_now = env_mod.sv.cfu_conc[ti]*env_mod.pars.volume + total_shed*eff_shed
        env_mod.sv.cfu_conc[ti] = cfu_now/env_mod.pars.volume
        idx = (ti+1) % env_mod.buffer_isteps
        env_mod.sv.cfu_conc_buffer[idx] = env_mod.sv.cfu_conc[ti]

        return new_cases


    #################################################################
    # Setting Prognoses
    #################################################################

    def set_prognoses(self, uids, sources=None):
        """
        Assign entire disease course for each newly infected person: prepatent,
        acute/subcl, chronic, or death, plus durations for each stage.
        Called from step().
        """
        super().set_prognoses(uids, sources)  # for logging, if logging is enabled

        p = self.pars
        ti = self.ti

        # Mark them for prepatent
        self.ti_prepatent[uids] = ti
        self.ti_infected[uids]  = ti
        self.prepatent[uids]    = True

        # prepatent durations
        dur_pre = self.get_prepatent_duration_by_exposure(uids)

        # Split into acute vs subclinical
        # user-specified p_acute with filter(..., both=True)
        acu_flag, scl_flag = p.p_acute.filter(uids, both=True)
        # Set times
        self.ti_acute[acu_flag] = ti + dur_pre[np.isin(uids, acu_flag)]
        self.ti_subclinical[scl_flag] = ti + dur_pre[np.isin(uids, scl_flag)]

        # Treatment seeking
        dur_wait = self.get_wait_duration(acu_flag)
        self.ti_seek_trtmnt[acu_flag] = self.ti_acute[acu_flag] + dur_wait

        # who becomes chronic?
        acu2chro = self.will_become_chronic_carrier(acu_flag)
        scl2chro = self.will_become_chronic_carrier(scl_flag)
        dur_acu = self.get_acute_duration_by_age(acu2chro)
        dur_scl = self.get_subclinical_duration_by_age(scl2chro)
        self.ti_chronic[acu2chro] = self.ti_acute[acu2chro] + dur_acu
        self.ti_chronic[scl2chro] = self.ti_subclinical[scl2chro] + dur_scl

        # who recovers from chronic?
        chro2rec = acu2chro[p.p_rec.filter(acu2chro)]
        chro2rec = chro2rec.concat( scl2chro[p.p_rec.filter(scl2chro)] )
        dur_chro = self.get_chronic_duration(chro2rec)
        self.ti_recovered[chro2rec] = self.ti_chronic[chro2rec] + dur_chro

        # acute ->(recover|die), subclinical->(recover)
        can_die     = np.setdiff1d(acu_flag, acu2chro)
        will_die    = p.p_death.filter(can_die)
        acu2recover = can_die[~will_die]
        scl2recover = np.setdiff1d(scl_flag, scl2chro)
        rec_all     = acu2recover.concat(scl2recover).concat(chro2rec)

        # times for acutes who recover
        dur_acu2r = self.get_acute_duration_by_age(acu2recover)
        self.ti_recovered[acu2recover] = self.ti_acute[acu2recover] + dur_acu2r
        # times for subclinicals who recover
        dur_scl2r = self.get_subclinical_duration_by_age(scl2recover)
        self.ti_recovered[scl2recover] = self.ti_subclinical[scl2recover] + dur_scl2r

        # times for final readmission to susceptible
        dur_rec = self.get_recovered_duration(rec_all)
        self.ti_susceptible[rec_all] = self.ti_recovered[rec_all] + dur_rec

        # time of acute death
        dead_uids = can_die[will_die]
        if len(dead_uids):
            dur_acu_dead = self.get_acute_duration_by_age(dead_uids)
            self.ti_dead[dead_uids] = self.ti_acute[dead_uids] + dur_acu_dead
        return


    #################################################################
    # Probability of infection
    #################################################################

    @staticmethod
    def infection_prob_function_env(module, sim, uids):
        """
        Probability of infection from environment route. Uses a dose-response curve.
        p_infc = 1 - (1 - rel_sus*susceptibility*drc(...) )^(n_exposures)
        """
        p_resp = module.drc(module.cfu_dose_per_exposure[uids])
        p_infc = 1.0 - (1.0 - (module.rel_sus[uids]*module.susceptibility[uids]*p_resp))**module.n_exposures[uids]
        return np.array(p_infc)

    @staticmethod
    def infection_prob_function_contact(module, sim, uids):
        """
        Probability of infection from contact route.
        p_infc = rel_sus[susceptibility]*p_resp[uids]
        """
        p_infc = module.rel_sus[uids]*module.susceptibility[uids]*module.p_resp[uids]
        return np.asarray(p_infc)


    #################################################################
    # Durations & progression logic
    #################################################################

    def prepare_partial_prep_funs(self):
        """
        Construct partial functions for CFU dose-dependent prepatent durations.
        """
        th1 = self.pars.cfu_lo_me
        th2 = self.pars.cfu_me_hi
        pdp = self.pars.prep_dur_dpars
        # partial(mean) and partial(std)
        from functools import partial
        return (
            partial(self.pars.prep_dur_fun, l1=pdp["mean_dur"]["lo"], l2=pdp["mean_dur"]["me"], l3=pdp["mean_dur"]["hi"], x_12=th1, x_23=th2),
            partial(self.pars.prep_dur_fun, l1=pdp["std_dur"]["lo"],  l2=pdp["std_dur"]["me"], l3=pdp["std_dur"]["hi"], x_12=th1, x_23=th2)
        )

    @staticmethod
    def unexp2sus_prob_gauld2018(module, sim, uids):
        """
        Default unexposed->susceptible probability by age, from Gauld (2018).
        """
        sat_age = module.pars.unexp2sus_saturation_age
        slope   = module.pars.unexp2sus_slope
        old_age = sim.people.age[uids] - sim.t.dt
        new_age = sim.people.age[uids]

        p2 = tyum.sigmoid(new_age, sat_age, slope)
        p1 = tyum.sigmoid(old_age, sat_age, slope)
        if sim.ti == 0:
            p = p2
        else:
            p = (p2 - p1)/np.clip((1.0 - p1), a_min=1e-9, a_max=None)
        return np.maximum(0.0, np.minimum(1.0, p))

    @staticmethod
    def prepatent_mean_dur_function(module, sim, uids):
        """
        Return the mean (μ) of the lognormal distribution for prepatent duration,
        based on cfu_dose. If cfu_dose is large, use high-dose distribution, etc.
        """
        if uids is None:
            return []
        return module.partial_prep_dur_mean(module.cfu_dose[uids])

    @staticmethod
    def prepatent_std_dur_function(module, sim, uids):
        """
        Return the std (σ) of the lognormal distribution for prepatent duration,
        based on cfu_dose.
        """
        if uids is None:
            return []
        return module.partial_prep_dur_std(module.cfu_dose[uids])

    @staticmethod
    def inf_dur_mean(module, sim, uids):
        """Age-based mean for acute/subclinical durations."""
        if uids is None:
            return []
        th = module.pars.inf_dur_th_age
        age = sim.people.age[uids]
        out = np.ones(age.shape)
        out[ age < th ] = module.pars.inf_dur_mean_le
        out[ age >=th ] = module.pars.inf_dur_mean_geq
        return out

    @staticmethod
    def inf_dur_std(module, sim, uids):
        """Age-based std for acute/subclinical durations."""
        if uids is None:
            return []
        th = module.pars.inf_dur_th_age
        age = sim.people.age[uids]
        out = np.ones(age.shape)
        out[ age < th ] = module.pars.inf_dur_std_le
        out[ age >=th ] = module.pars.inf_dur_std_geq
        return out

    @staticmethod
    def chronic_gall_prob_function(module, sim, uids):
        """
        Probability of becoming chronic carrier if gallstones are present, by age & sex.
        p_chro = p_cpg * p_gall(age,sex).
        """
        age_ints = tyu.digitize_ages_1yr(sim.people.age[uids])
        pgall_ix = module.pars.p_gall[age_ints, sim.people.female[uids].astype(int)]
        return module.pars.p_cpg * pgall_ix

    @staticmethod
    def chronic_prob_function(module, sim, uids):
        """
        If no gallstone data are used, fallback to a single probability p_cpg.
        """
        return np.full(len(uids), module.pars.p_cpg)

    def will_become_chronic_carrier(self, uids):
        """
        Determine which infected agents will eventually become chronic carriers.
        """
        return self.pars.d_chro.filter(uids)

    def drc(self, cfu_dose):
        """
        Dose response curve:
        p_response = 1 - [1 + cfu_dose*(2^(1/α)-1)/N50]^(-α).
        """
        alpha = self.pars.drc_alpha
        n50   = self.pars.drc_n50
        top = cfu_dose*((2.0**(1.0/alpha)-1.0)/n50)
        p_response = 1.0-(1.0+top)**(-alpha)
        return p_response

    def get_prepatent_duration_by_exposure(self, uids):
        """
        Return integer (# timesteps) for prepatent stage, based on cfu dose.
        """
        raw_days = self.pars.dur_prep_dist.rvs(uids)  # in days
        dur_years = raw_days*tyd.day2year
        dt_steps  = dur_years/self.t.dt
        return sc.randround(dt_steps)

    def get_acute_duration_by_age(self, uids):
        """
        Return integer (# timesteps) for acute stage, based on age distribution.
        """
        raw_weeks = self.pars.dur_inf_dist.rvs(uids) # in weeks
        raw_days  = raw_weeks*tyd.days_per_week
        dur_years = raw_days*tyd.day2year
        dt_steps  = dur_years/self.t.dt
        return sc.randround(dt_steps)

    def get_subclinical_duration_by_age(self, uids):
        """
        Return integer (# timesteps) for subclinical stage, based on age distribution.
        """
        raw_weeks = self.pars.dur_inf_dist.rvs(uids)
        raw_days  = raw_weeks*tyd.days_per_week
        dur_years = raw_days*tyd.day2year
        dt_steps  = dur_years/self.t.dt
        return sc.randround(dt_steps)

    def get_wait_duration(self, uids):
        """
        Day an acute person will seek treatment, relative to onset of acute.
        """
        raw_days  = self.pars.dur_wait2treatment.rvs(uids)
        dur_years = raw_days*tyd.day2year
        dt_steps  = dur_years/self.t.dt
        return sc.randround(dt_steps)

    def get_chronic_duration(self, uids):
        """
        Duration of chronic stage in # timesteps.
        """
        raw_weeks = self.pars.dur_chro_dist.rvs(uids)
        raw_days  = raw_weeks*tyd.days_per_week
        dur_years = raw_days*tyd.day2year
        dt_steps  = dur_years/self.t.dt
        return sc.randround(dt_steps)

    def get_recovered_duration(self, uids):
        """
        Duration of recovered stage in # timesteps.
        """
        raw_days  = self.pars.dur_rec_dist.rvs(uids)
        dur_years = raw_days*tyd.day2year
        dt_steps  = dur_years/self.t.dt
        return sc.randround(dt_steps)

    def update_immunity(self, uids):
        """
        Simple memory-based immunity:
        Each infection confers a factor (1 - tppi) in susceptibility.
        """
        self.susceptibility[uids] = (1.0 - self.pars.tppi)**self.n_infections[uids]
        return


    #################################################################
    # Updating results
    #################################################################

    def update_results(self):
        super().update_results()
        # For convenience
        ti = self.ti
        n  = self.sim.people.alive.count()
        r  = self.results

        r.prevalence[ti]     = r.n_infected[ti]/n if n>0 else 0
        r.new_infections[ti] = np.count_nonzero(self.ti_prepatent==ti) + (self.n_initial_cases if ti==0 else 0)
        r.cum_infections[ti] = r.new_infections[:ti+1].sum()

        r.new_susceptible[ti]  = np.count_nonzero(self.ti_susceptible==ti)
        r.new_prepatent[ti]    = np.count_nonzero(self.ti_prepatent==ti)
        r.new_acute[ti]        = np.count_nonzero(self.ti_acute==ti)
        r.cum_acute[ti]        = r.new_acute[:ti+1].sum()
        r.new_subclinical[ti]  = np.count_nonzero(self.ti_subclinical==ti)
        r.new_chronic[ti]      = np.count_nonzero(self.ti_chronic==ti)
        r.new_recovered[ti]    = np.count_nonzero(self.ti_recovered==ti)
        r.new_deaths[ti]       = np.count_nonzero(self.ti_dead==ti)
        r.cum_deaths[ti]       = r.new_deaths[:ti+1].sum()
        return
