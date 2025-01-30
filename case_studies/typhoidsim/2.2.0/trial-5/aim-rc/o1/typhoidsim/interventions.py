# typhoid_interventions.py
"""
Refactored code to be compatible with starsim, retaining the same classes and structure.
"""

import numpy as np
import sciris as sc
import starsim as ss


##############################################################################
# Placeholder utilities for references made by the original code:
##############################################################################

# Simple stubs to replace references to external modules.
# In a real application, replace with the actual implementations.

day2year = 1.0 / 365.0
days_per_year = 365.0

def box_exponential(current_time, start_time, fixed_dur, decay):
    """
    A placeholder function for the "box_exponential" used in the original code.
    In a real implementation, supply the actual math logic for how immunity behaves.
    """
    # For demonstration, returning 1.0 if within [start_time, start_time+fixed_dur],
    # then decays linearly up to start_time+fixed_dur+decay, else 0, etc.
    # Here we leave it as a trivial function returning 1.0:
    return 1.0

class Pattern:
    """
    A very simple placeholder "Pattern" class to mimic the pattern-based
    functionality from the original code.
    Call Pattern(...) to evaluate the pattern at time t.
    """
    def __init__(self, name, pars=None):
        self.name = name
        self.pars = sc.mergedicts(pars)

    def __call__(self, t):
        # For demonstration, return 1.0 + 0.1*sin(...) etc. 
        # In practice, you'd implement the actual pattern logic here.
        return 1.0


##############################################################################
# Interventions and Products for Typhoid
##############################################################################

__all__  = [
    'base_test',
    'acute_treatment',
    'infection_clearence',
    'vaccination_with_waning',
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
    'behavioral_change',
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]


# -- Treatments ----------------------------------------------------------------

class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects. Typically uses a product that reduces
    infectiousness (e.g., InfectiousnessRedux).
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'n_treated', sim.t.npts, dtype=int)
        return

    def apply(self, sim):
        """
        On each step, find newly-acute agents who decide to seek/accept
        treatment, administer product, and track how many were newly treated.
        """
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)

        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """ 
        By default, find acute agents who have chosen to seek treatment today.
        If self.eligibility is set, override or combine as needed. 
        """
        # Example: "ti_seek_trtmnt" might be a float array storing the time each agent
        # will attempt to get treated. Agents who are acute at that specific time
        # become new candidates.
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)

        if self.eligibility is not None:
            # If self.eligibility is a function, we can further filter new_candidates
            # or if it is just an array, intersect that array.
            pass

        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears a Typhoid infection from individuals who are infected. Typically uses
    a product that drives infectiousness to near-zero, eventually removing the
    active infection from the agent’s states.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'n_treated',      sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'n_started_tr',   sim.t.npts, dtype=int)
        return

    def apply(self, sim):
        """
        Each step, treat newly infected people plus those already under treatment
        continuing to receive the product. This intervention eventually drives
        their infectiousness below zero, at which point they are fully cleared.
        """
        new_patients, old_patients = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check for any agents whose infectiousness is fully cleared
        treated = ss.uids.cat(new_patients, old_patients)
        cleared_uids = treated.intersect(sim.people.typhoid.infectiousness < 0)

        if len(cleared_uids):
            # Reset states from infected to recovered
            ppl = sim.people
            ppl.typhoid.infectiousness[cleared_uids] = 0.0
            # Turn off any "infected" states
            for state in ['prepatent', 'acute', 'subclinical', 'chronic']:
                ppl.typhoid[state][cleared_uids] = False

            # Reset times
            for tstate in [
                'ti_prepatent',
                'ti_acute',
                'ti_seek_trtmnt',
                'ti_subclinical',
                'ti_chronic',
                'ti_dead',
            ]:
                ppl.typhoid[tstate][cleared_uids] = np.nan

            # Mark them as recovered and define the time of final clearance
            ppl.typhoid.recovered[cleared_uids] = True
            ppl.typhoid.ti_recovered[cleared_uids] = sim.ti
            ppl.typhoid.ti_susceptible[cleared_uids] = sim.ti + 1

            # Optionally, call an update to recalc results
            ppl.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Return new and existing patients requiring treatment on this step.
        For example, filter by infected or not.
        """
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = self.treated.uids
        untreated = (~self.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics ---------------------------------------------------------------

class base_test(ss.Intervention):
    """
    A simple diagnostic test for Typhoid. Example usage: find chronic carriers.
    By default, we test them at some probability prob_t, measure positivity
    with a probability of prob_tp, and so forth.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)

        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'new_positive', sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'new_tested',   sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'positivity',   sim.t.npts, dtype=float)
        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        return

    def apply(self, sim):
        """ 
        Each step, filter new eligibles, test them, and see how many actually test positive. 
        """
        self.check_still_positive(sim)

        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = sim.people.typhoid.infected.uids
        infected_tested = tested_uids.intersect(infected_uids)

        tested_pos_uids = self.test_dist.filter(infected_tested)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results['new_tested'][sim.ti]   = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.ti]   = sc.safedivide(self.results['new_positive'][sim.ti],
                                                             self.results['new_tested'][sim.ti])
        return

    def check_still_positive(self, sim):
        """
        If someone was marked positive but is no longer infected, reset to negative.
        """
        formerly_infected = (~sim.people.typhoid.infected).uids
        self.positive[formerly_infected] = False
        return

    def default_eligibility(self, sim):
        """
        By default, choose chronic carriers who have not yet been tested.
        """
        return sim.people.typhoid.chronic.uids.intersect(~self.tested)

    def _eligibility(self, sim):
        """
        If self.eligibility is a function or array, handle that here.
        """
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            return self.eligibility


# -- Environmental Interventions -----------------------------------------------

class WASH(ss.Intervention):
    """
    Base class for a water, sanitation and hygiene (WASH) intervention.
    Typically modifies a single environment or parameter within the sim.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_year = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # A "Pattern" or numeric
        self.efficacy = 0.0
        self.end = None
        self.time = None  # Vector of times from start_year to start_year+dur
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start_year is None:
            self.start_year = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['stop'] - sim.pars['start']

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'efficacy',       sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value',sim.t.npts, dtype=float)

        # If numeric, convert to a pattern
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy or pattern provided for WASH.')
        elif sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        return

    def _get_target_baseline(self, sim):
        """
        Fetch the baseline value in the object hierarchy indicated by self.target_attr_path,
        e.g., ["demographics", "environmentalpool", "pars", "transmission", "shedding_rate"].
        """
        if not self.target_attr_path:
            return None
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        return getattr(attr, final_attr)

    def _set_target_val(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        setattr(attr, final_attr, val)
        return

    def apply(self, sim):
        """
        Each step, if beyond start_year, evaluate the pattern, apply to baseline.
        """
        if sim.now('year') >= self.start_year and len(self.time):
            dt_val = self.time[0]
            self.time = self.time[1:]
            # Evaluate pattern
            self.efficacy = self.efficacy_pattern(dt_val)  # or year-based, etc.
            effective_val = (1.0 - self.efficacy)*self.target_baseline

            self._set_target_val(sim, effective_val)
            self._update_results(sim, effective_val)

            self.ti += 1
        else:
            # If not started, or finished
            self._update_results(sim, None)
        return

    def _update_results(self, sim, effective_val):
        self.results['efficacy'][sim.ti] = self.efficacy
        if effective_val is None:
            effective_val = self.target_baseline or 0
        self.results['effective_value'][sim.ti] = effective_val
        return


class shedding_reduction(WASH):
    """ 
    Example: modifies or reduces "shedding_rate" within a network or environment.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces exposures to the environment (e.g., number of times an agent contacts
    the environment). Example: modifies "exposure2env_rate.lam".
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_cleanup(WASH):
    """
    Example: might remove or reduce CFUs in the environment. Suppose we keep daily environment states
    in an array and reduce by pattern.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        # For arrays, we could store the baseline for all timesteps or perform direct manipulation
        # as needed. Here we just store None. In real usage, you'd store the known baseline array, etc.
        self.target_baseline = None
        return

    def apply(self, sim):
        """
        Instead of a single scalar baseline, you might do array manipulations.
        This is just a placeholder example.
        """
        if sim.now('year') >= self.start_year and len(self.time):
            dt_val = self.time[0]
            self.time = self.time[1:]
            eff = self.efficacy_pattern(dt_val)

            # Example: reduce current CFU by (1.0 - eff)
            # "cfu_conc" might be an array. This is a placeholder demonstration:
            tindex = sim.ti - 1
            cfu_vals = sim.demographics.environmentalpool.sv.cfu_conc
            if 0 <= tindex < len(cfu_vals):
                cfu_vals[tindex] *= (1.0 - eff)

            self.results['efficacy'][sim.ti] = eff
            self.ti += 1
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Another example for environment-based modifications, possibly time-based
    trapezoidal changes, etc.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        # Suppose we interpret the pattern in day-units, so time_days = sim.now('year')*days_per_year
        # then "call" the pattern at that day count. Example:
        if sim.now('year') >= self.start_year and len(self.time):
            time_days = sim.now('year') * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1

            # Just apply it by multiplying baseline. This is up to the user's design
            new_val = self.efficacy * self.target_baseline
            self._set_target_val(sim, new_val)
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = new_val
        else:
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = self.target_baseline
        return


class environmental_seasonality(ss.Intervention):
    """
    Injection or scaling of CFUs in the environment each step to reflect seasonal patterns.
    Example: For each day, we add a "seasonal_cfu" determined by a pattern function.
    """
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_year = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti = 0
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        if self.start_year is None:
            self.start_year = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['stop'] - sim.pars['start']
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)

        self.results += ss.Result(self.name, 'seasonal_cfu', sim.t.npts, dtype=float)
        return

    def apply(self, sim):
        if sim.now('year') >= self.start_year and len(self.time):
            cfu_incr = self.pattern(self.time[0])  # Evaluate the pattern
            self.time = self.time[1:]
            # Suppose we place it in the environment's cfu_conc
            envpool = sim.demographics.environmentalpool
            tindex = sim.ti - 1
            if 0 <= tindex < len(envpool.sv.cfu_conc):
                old_cfu = envpool.sv.cfu_conc[tindex] * envpool.pars.volume
                new_cfu = (old_cfu + cfu_incr) / envpool.pars.volume
                envpool.sv.cfu_conc[tindex] = new_cfu

            self.results['seasonal_cfu'][sim.ti] = cfu_incr
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates changes in agent behavior that reduce their susceptibility or
    the dose they receive from the environment (e.g., handwashing, food washing).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        if sim.now('year') >= self.start_year and len(self.time):
            eff = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]

            newval = (1.0 - eff) * self.target_baseline
            self._set_target_val(sim, newval)
            self.results['efficacy'][sim.ti] = eff
            self.ti += 1
        return


# -- Vaccination with waning ---------------------------------------------------

class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with time-based waning of immunity,
    or possibly repeated boosters. This is a demonstration of how you might combine
    a user-defined immunological model with the "starsim" approach.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval  # e.g., years between 1st dose and booster
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated',  default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated',  default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster',  default=np.nan)
        self.n_doses      = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Optionally, we set or expand booster_prob
        dt = sim.pars.dt
        self.booster_prob = sc.promotetoarray(self.booster_prob)*np.ones(len(self.prob))
        if self.debug:
            self.results += ss.Result(self.name, 'immunity', shape=(sim.t.npts, sim.pars.n_agents), dtype=float)
        return

    def age_eligibility(self, sim):
        """
        Example: only vaccinate agents between min_age and max_age.
        """
        p = self.age_pars
        is_eligible = (sim.people.age >= p.min_age) & (sim.people.age < p.max_age)
        return is_eligible

    def apply(self, sim):
        """
        For each timepoint, deliver first doses and boosters, then update immunity.
        """
        vaccinated_uids = self.vaccinated.uids
        if (sim.now('year') >= self.start_year) and (sim.now('year') <= self.end_year):
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.t.dt
            ti = sc.findinds(self.timepoints, sim.ti)[0]

            # Probability of new coverage
            prob = self.prob[ti]
            is_eligible = self.check_eligibility(sim)
            # Among those never vaccinated
            never_vax_uids = is_eligible & ~self.vaccinated

            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(never_vax_uids)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.now('year')
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Booster
            booster_prob = self.booster_prob[ti]
            if booster_prob > 0.0:
                elig_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(elig_booster)
                self.t_vaccinated[new_booster_uids] = sim.now('year')
                self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf
                self.n_doses[new_booster_uids] += 1

            # Everyone who is vaccinated, update immunity:
            vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)

        # Example: If immunity is used to reduce relative susceptibility:
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            # Store per-agent immunity for debugging
            self.results['immunity'][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return self.vaccinated.uids

    def update_acquired_immunity(self, sim, uids):
        """
        For demonstration, we pull out each agent’s time of vaccination, use it
        to compute the current time from vaccination, apply a placeholder "box_exponential"
        for waning, and store in sim.diseases.typhoid.immunity_acquired.
        """
        ty = sim.diseases.typhoid
        tvax = self.t_vaccinated[uids]
        avax = self.a_vaccinated[uids]

        # Suppose we define some placeholders for "peak immunity", "fixed immunity", "decay"
        # In a real usage, these might be real input parameters or a function of age
        def imm_peak(age):
            return 1.0  # For example, a constant

        def imm_fixed_dur(age):
            return 2.0  # e.g. 2 years

        def imm_waning_time(age):
            return 3.0  # e.g. 3 years after the fixed period

        max_imm_val = imm_peak(avax)
        fixed_dur = imm_fixed_dur(avax)
        decay = imm_waning_time(avax)

        # For each agent in uids, apply a box_exponential over (current_year, t_vaccinated, etc.)
        years = sim.now('year')
        factor = box_exponential(years, tvax, fixed_dur, decay)
        ty.immunity_acquired[uids] = np.clip(max_imm_val * factor, 0.0, 1.0)


# -- Products ------------------------------------------------------------------

class infectiousness_redux(ss.Product):
    """
    Example: Reduces Typhoid infectiousness by a multiplier (like partial blockade).
    Usually used for symptomatic individuals.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Example: Gradually shrinks Typhoid infectiousness at some rate each day until zero.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction/day, etc.
        self.update_pars(pars, **kwargs)
        return

    def administer(self, sim, uids):
        # sub-liner logic with day2year to convert to per-year or per-day
        # e.g. reduce Infectiousness by clearence_rate / day2year each year-step
        r = (self.pars.clearence_rate / day2year) * sim.t.dt
        clearence = sim.people.typhoid.infectiousness[uids] * r
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class blocking_vaccine(ss.Product):
    """
    A simple “acquisition-blocking” vaccine. If leaky: partially reduces
    susceptibility. If all-or-nothing: with probability efficacy, a person is fully
    protected.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            outcomes = np.random.binomial(n=1, p=(1.0 - self.pars.efficacy), size=len(uids))
            people.typhoid.rel_sus[uids] *= outcomes
        return


class typhoid_vaccine(ss.Vx):
    """
    A toy example of a Typhoid vaccine as a Product. 
    Very similar to "blocking_vaccine," but placed into a formal Vaccine class.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # all-or-nothing: with probability self.pars.efficacy, agent is fully protected
            # i.e. set rel_sus=0, else remain at original
            outcomes = np.random.binomial(n=1, p=(1.0 - self.pars.efficacy), size=len(uids))
            people.typhoid.rel_sus[uids] *= outcomes
        return

# End of file.