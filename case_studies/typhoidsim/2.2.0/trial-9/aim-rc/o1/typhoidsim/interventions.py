"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaign that finds eligible people) and also products.
"""

import numpy as np
import sciris as sc
import starsim as ss

# For local references in your Typhoid project -- "patterns", "day2year", "days_per_year", etc.
# can be updated or removed as needed
from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum

__all__ = [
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


# ---------------------------------------------------------------------------
# Treatments
# ---------------------------------------------------------------------------

class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects with a product that reduces infectiousness.

    Mechanics:
      1) Find new candidates: acute agents who are untreated and need treatment today
      2) Decide who accepts treatment
      3) Administer product (reduce shedding/infectiousness)
      4) Track how many are treated
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated', default=False)  # Agent-level state
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Initialize results
        self.define_results(
            ss.Result('n_treated', label='Number treated', dtype=int),
        )
        return

    def step(self):
        ti = self.ti
        new_candidates = self.get_eligible()
        newly_treated_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(newly_treated_uids)
        if newly_treated:
            self.product.administer(self.sim.people, newly_treated_uids)
            self.treated[newly_treated_uids] = True

        self.results.n_treated[ti] = newly_treated
        return

    def get_eligible(self):
        # By default, use "acute" plus checking time of seeking treatment
        # Adjust this logic or use self.eligibility as needed
        people = self.sim.people
        acute_uids = (people.typhoid.acute).uids
        seeks_uids = (people.typhoid.ti_seek_trtmnt == self.ti).uids
        new_candidates = acute_uids.intersect(seeks_uids)
        return new_candidates if self.eligibility is None else self.eligibility(self.sim)


class infection_clearence(ss.Intervention):
    """
    Clears any infected individual's Typhoid infection completely, if they're receiving this treatment.

    Mechanics:
      1) Identify infected individuals
      2) Among them, see who's new or continuing on this treatment
      3) Apply product that reduces infectiousness, potentially to zero
      4) If cleared, reset relevant states
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated', default=False)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.define_results(
            ss.Result('n_treated',       label='Treated this step',   dtype=int),
            ss.Result('n_started_tr',    label='Newly started tx',     dtype=int),
        )
        return

    def step(self):
        ti = self.ti
        new_uids, old_uids = self.get_eligible()
        newly_treated = len(new_uids)
        all_treated = newly_treated + len(old_uids)

        # New patients
        if newly_treated:
            self.product.administer(self.sim, new_uids)
            self.treated[new_uids] = True

        # Existing patients
        if len(old_uids):
            self.product.administer(self.sim, old_uids)

        self.results.n_started_tr[ti] = newly_treated
        self.results.n_treated[ti] = all_treated

        # Check if fully cleared
        treated = ss.uids.cat(new_uids, old_uids)
        cleared_uids = treated.intersect((self.sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            tp = self.sim.people.typhoid
            tp.infectiousness[cleared_uids] = 0.0
            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                tp.statesdict[state][cleared_uids] = False
            # Reset time-of-death fields if needed
            for state in [
                "ti_prepatent", "ti_acute", "ti_seek_trtment",
                "ti_subclinical", "ti_chronic", "ti_dead",
            ]:
                tp.statesdict[state][cleared_uids] = np.nan
            # Update recovery
            tp.statesdict["recovered"][cleared_uids] = True
            tp.statesdict["ti_recovered"][cleared_uids] = ti
            tp.statesdict["ti_susceptible"][cleared_uids] = ti + 1
            tp.update_results()
        return

    def get_eligible(self):
        people = self.sim.people
        infected_uids = (people.typhoid.infected).uids
        under_tx = self.treated.uids
        old_patients = infected_uids.intersect(under_tx)
        new_patients = infected_uids.remove(under_tx)
        if self.eligibility is not None:
            new_patients = new_patients.intersect(self.eligibility(self.sim))
        return new_patients, old_patients


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

class base_test(ss.Intervention):
    """
    Simple diagnostic intervention. By default, test chronic carriers.

    Args:
        prob_t  (float): probability of being tested
        prob_tp (float): probability that a tested infected person returns a positive
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs or {}
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist     = ss.bernoulli(p=self.prob_tp)
        self.tested   = ss.BoolArr('tested',   default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested   = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Store results
        self.define_results(
            ss.Result('new_tested',   dtype=int,   label="New tested"),
            ss.Result('new_positive', dtype=int,   label="Tested positive"),
            ss.Result('positivity',   dtype=float, label="Positivity"),
        )
        return

    def step(self):
        ti = self.ti
        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        newly_tested = len(tested_uids)

        # Among tested, see who is truly infected
        infected_uids = (self.sim.people.typhoid.infected).uids
        infected_and_tested = tested_uids.intersect(infected_uids)
        # Among those, see who tests positive
        tested_pos_uids = self.test_dist.filter(infected_and_tested)
        new_positives = len(tested_pos_uids)

        # Update states
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = ti
        self.ti_positive[tested_pos_uids] = ti

        # Store results
        self.results.new_tested[ti]   = newly_tested
        self.results.new_positive[ti] = new_positives
        self.results.positivity[ti]   = sc.safedivide(new_positives, newly_tested)

        return

    def check_still_positive(self):
        """
        If they have become uninfected, reset positive to False
        """
        not_infected = (~self.sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def _eligibility(self):
        """
        By default, test chronic carriers who haven't been tested yet.
        If self.eligibility is a callable or array, use that instead.
        """
        if callable(self.eligibility):
            return self.eligibility(self.sim, **self.eligibility_kwargs)
        elif self.eligibility is None:
            chronic_uids = self.sim.people.typhoid.chronic.uids
            not_tested = chronic_uids.remove(self.tested.uids)
            return not_tested
        else:
            return self.eligibility


# ---------------------------------------------------------------------------
# Environmental Interventions
# ---------------------------------------------------------------------------

class WASH(ss.Intervention):
    """
    Base class for interventions that modify environment-related parameters,
    e.g. shedding rate, CFU dose, exposure frequency, etc.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # can be a single float or a Pattern
        self.efficacy = 0.0
        self.end = None
        self.ti_local = 0  # local index if needed
        self.target_baseline = None
        self.target_paths = []  # store path if needed
        self.time_array = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        # Setup local time array for convenience
        self.time_array = sc.inclusiverange(0, self.dur, sim.t.dt)
        # Convert single efficacy to Pattern if needed
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified.')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("const_efficacy", pars={"efficacy": self.efficacy_pattern})

        self.define_results(
            ss.Result('efficacy',       dtype=float, label='Intervention efficacy'),
            ss.Result('effective_val',  dtype=float, label='Effective parameter'),
        )
        return

    def step(self):
        ti = self.ti
        year = self.t.now('year')

        # By default, do nothing if before start
        if year < self.start or not len(self.time_array):
            if ti<len(self.results.efficacy):
                self.results.efficacy[ti] = 0.0
                self.results.effective_val[ti] = self.target_baseline if self.target_baseline is not None else 0.0
            return

        # Evaluate pattern
        self.efficacy = self.efficacy_pattern(self.time_array[0]) if len(self.time_array) else 0.0
        if len(self.time_array):
            self.time_array = self.time_array[1:]

        # For each target path, set new value as (1 - efficacy)*baseline
        # Subclasses can override logic
        if self.target_baseline is not None:
            new_val = (1.0 - self.efficacy) * self.target_baseline
        else:
            new_val = 1.0

        # Store results
        self.results.efficacy[ti] = self.efficacy
        self.results.effective_val[ti] = new_val
        return


class shedding_reduction(WASH):
    """
    Example: reduce daily shedding amounts into environment, e.g. latrines etc.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        # For example, we might store path to:
        #   sim.demographics.environmentalpool.pars.transmission.shedding_rate
        self.target_baseline = sim.demographics.get('baseline_shedding_rate', 1.0)
        return


class environmental_exposure_reduction(WASH):
    """
    Example: reduce frequency of exposure to environment, e.g. reduce contact rate.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        # For example:
        # sim.diseases.typhoid.pars.transmission.exposure2env_rate.lam
        self.target_baseline = sim.diseases.get('typhoid', {}).get('exposure_baseline', 1.0)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Example: a custom shape for how environment gets infected, e.g., seasonality or trapezoidal.
    Overriding step for a different formula.
    """

    def step(self):
        ti = self.ti
        year = self.t.now('year')
        if year < self.start or not len(self.time_array):
            if ti < len(self.results.efficacy):
                self.results.efficacy[ti] = 0.0
                self.results.effective_val[ti] = self.target_baseline if self.target_baseline else 1.0
            return

        # Evaluate pattern in days
        time_days = year * days_per_year
        self.efficacy = self.efficacy_pattern(time_days)
        new_val = self.efficacy * (self.target_baseline or 1.0)
        self.results.efficacy[ti] = self.efficacy
        self.results.effective_val[ti] = new_val
        return


class environmental_cleanup(WASH):
    """
    Example: reduce environment CFU concentration.
    Overriding step to show how we might set array values in environment's CFU.
    """

    def step(self):
        ti = self.ti
        year = self.t.now('year')
        if year < self.start or not len(self.time_array):
            if ti < len(self.results.efficacy):
                self.results.efficacy[ti] = 0.0
                self.results.effective_val[ti] = 0.0
            return

        efficacy = self.efficacy_pattern(self.time_array[0])
        if len(self.time_array):
            self.time_array = self.time_array[1:]
        # Suppose CFU conc is in sim.demographics.environmentalpool.sv.cfu_conc[ti]
        # new = old*(1 - efficacy)
        # For brevity, demonstration only
        self.results.efficacy[ti] = efficacy
        self.results.effective_val[ti] = (1.0 - efficacy)
        return


class behavioral_change(WASH):
    """
    Example: changes in personal hygiene that reduce dose or rel_sus, etc.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_baseline = 1.0  # For demonstration
        return


class environmental_seasonality(ss.Intervention):
    """
    Applies a seasonal addition to environment CFU.

    For demonstration: we add "seasonal_cfu" into the environment over time.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, **kwargs):
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time_array = None
        self.ti_local = 0
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start
        self.time_array = sc.inclusiverange(0, self.dur, sim.t.dt)

        self.define_results(
            ss.Result('seasonal_cfu', label='Seasonal CFU', dtype=float),
        )
        return

    def step(self):
        ti = self.ti
        year = self.t.now('year')

        if year >= self.start and len(self.time_array):
            cfu_val = self.pattern(self.time_array[0])
            self.time_array = self.time_array[1:]

            # Example: add cfu_val to environment
            # Suppose the environment is sim.demographics['environmentalpool']
            # cfu_current = env.sv.cfu_conc[ti]
            # newcfu = (cfu_current * env.pars.volume + cfu_val)/env.pars.volume
            # env.sv.cfu_conc[ti] = newcfu

            self.results.seasonal_cfu[ti] = cfu_val
            self.ti_local += 1
        return


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------

class infectiousness_redux(ss.Product):
    """
    Simple product that reduces infectiousness by a multiplier.
    Typically for acute cases.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Gradually clears infectiousness, e.g., antibiotic over multiple steps.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(clearence_rate=0.2)  # fraction of CFUs cleared per day
        self.update_pars(pars, **kwargs)
        return

    def administer(self, sim, uids):
        # For each dt, we remove up to clearence_rate/day
        dt = sim.t.dt
        rate = self.pars.clearence_rate / day2year
        delta = sim.people.typhoid.infectiousness[uids] * rate * dt
        sim.people.typhoid.infectiousness[uids] -= delta
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    Example of a routine vaccination with adaptive/waning immunity.
    This logic is somewhat simplified: a first dose, optional booster, then immunity decays.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, age_pars=None, debug=False, label=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.debug = debug

        # States
        self.coverage_dist = ss.bernoulli(p=0)
        self.vaccinated = ss.BoolArr('vaccinated', default=False)
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.debug:
            self.define_results(
                ss.Result('immunity', shape=(sim.t.npts, sim.pars.n_agents), dtype=float, label="AcquiredImmunity"),
            )
        return

    def check_eligibility(self, sim):
        # By default, check age
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', 999)
        age_ok = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return age_ok

    def step(self):
        ti = self.ti
        sim = self.sim
        dt = sim.t.dt
        year = sim.t.now('year')

        if year < self.start_year or year > self.end_year:
            # Just update immunity if needed
            vaccinated_uids = self.vaccinated.uids
            if len(vaccinated_uids):
                self.update_acquired_immunity(vaccinated_uids)
            if self.debug and 'immunity' in self.results:
                self.results.immunity[ti] = sim.diseases.typhoid.immunity_acquired[:]
            return

        # Set coverage
        ii = sc.findinds(self.timepoints, ti)[0]
        p_coverage = self.prob[ii] if ii < len(self.prob) else 0.0
        p_booster = self.booster_prob[ii] if ii < len(self.booster_prob) else 0.0

        # Decrement timers
        needs_booster = (self.t_to_booster > 0)
        self.t_to_booster[needs_booster] -= dt

        # New first doses
        elig_by_age = self.check_eligibility(sim)
        not_vaccinated = ~self.vaccinated
        elig_first = elig_by_age & not_vaccinated
        self.coverage_dist.set(p=p_coverage)
        new_accept_uids = self.coverage_dist.filter(elig_first.uids)
        if len(new_accept_uids):
            self.vaccinated[new_accept_uids] = True
            self.t_vaccinated[new_accept_uids] = year
            self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
            self.n_doses[new_accept_uids] = 1
            self.t_to_booster[new_accept_uids] = self.dose_interval

        # Booster doses
        with_booster_elig = self.vaccinated & (self.n_doses == 1) & (self.t_to_booster <= 0)
        self.coverage_dist.set(p=p_booster)
        new_boosters = self.coverage_dist.filter(with_booster_elig.uids)
        if len(new_boosters):
            self.t_vaccinated[new_boosters] = year
            self.a_vaccinated[new_boosters] = sim.people.age[new_boosters]
            self.n_doses[new_boosters] += 1
            self.t_to_booster[new_boosters] = np.inf

        # Update immunity
        vaccinated_uids = self.vaccinated.uids
        if len(vaccinated_uids):
            self.update_acquired_immunity(vaccinated_uids)

        if self.debug and 'immunity' in self.results:
            self.results.immunity[ti] = sim.diseases.typhoid.immunity_acquired[:]
        return

    def update_acquired_immunity(self, uids):
        sim = self.sim
        ty = sim.diseases.typhoid
        t0 = self.t_vaccinated[uids]
        a0 = self.a_vaccinated[uids]
        max_imm = ty.imm_peak(a0)
        fix_imm = ty.imm_fixed_dur(a0)
        decay_t = ty.imm_waning_time(a0)

        # time in years from t0
        curr_year = sim.t.now('year')
        td = curr_year - t0
        # box_exponential example from utils
        imm_val = np.clip(max_imm * tyum.box_exponential(curr_year, t0, fix_imm, decay_t), 0, 1)
        ty.immunity_acquired[uids] = imm_val
        # Then incorporate into rel_sus if needed
        ty.rel_sus[uids] = 1.0 - imm_val
        return


class blocking_vaccine(ss.Product):
    """
    Vaccine that partially or completely reduces susceptibility to infection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        # reduce the susceptible fraction by `efficacy`
        people.typhoid.susceptibility[uids] *= (1 - self.pars.efficacy)
        return


class typhoid_vaccine(ss.Product):
    """
    Typhoid vaccine illustrating "leaky" vs. "all-or-nothing" approaches.

    If "leaky" is True, each exposure is partially blocked by efficacy.
    If "leaky" is False, with probability (efficacy) the vaccine confers total protection,
    otherwise 0% protection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # prob e = "full block", else no block
            protective = np.random.binomial(n=1, p=1 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] *= protective
        return
