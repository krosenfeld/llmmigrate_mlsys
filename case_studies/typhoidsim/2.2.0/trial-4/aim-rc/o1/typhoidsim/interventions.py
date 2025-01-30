"""
Define Typhoid-specific treatments and diagnostics (interventions). Includes
the intervention (campaign that finds eligible people) and also products.
"""

import numpy as np
import sciris as sc
import starsim as ss

# External references (keep or replace with your own code if needed)
from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum

__all__ = [
    # Diagnostics
    'base_test',
    # Treatments applied to people
    'acute_treatment',
    'infection_clearence',
    'vaccination_with_waning',
    # Interventions that modify environmental transmission
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
    # Interventions that modify agent properties
    'behavioral_change',
    # Products
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]


# ---------------------------------------------------------------------------
# TREATMENTS
# ---------------------------------------------------------------------------
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects. Uses a product that reduces or blocks shedding.
    - We find new candidates: acute agents who haven't been treated and who would
      seek treatment today.
    - They accept with probability 'prob', receive the product, and remain treated
      until they are no longer acute.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(
            self.name,
            'n_treated',
            shape=self.t.npts,
            dtype=int,
            label='Treated (acute)'
        )
        return

    def step(self):
        sim = self.sim
        # People who newly come for treatment
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results['n_treated'][self.ti] = newly_treated
        return

    def get_eligible(self):
        # For clarity:
        # 1) Agents who are acute: sim.people.typhoid.acute
        # 2) Those whose 'ti_seek_trtmnt' is today
        # 3) If not treated already
        ty = self.sim.people.typhoid
        acute_uids = (ty.acute).uids
        # Agents who were scheduled to seek treatment today
        seeks_treatment = (ty.ti_seek_trtmnt == self.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears infected individuals of typhoid infection:
      - product is expected to remove or drastically reduce infectiousness, so
        that eventually the agent reverts to susceptible if <0 threshold is achieved.
      - the same product is re-administered each step to anyone who is infected
        and is flagged as needing infection_clearence.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(
            self.name,
            'n_treated',
            shape=self.t.npts,
            dtype=int,
            label='All treatments each step'
        )
        self.results += ss.Result(
            self.name,
            'n_started_tr',
            shape=self.t.npts,
            dtype=int,
            label='Newly started treatment'
        )
        return

    def step(self):
        sim = self.sim
        ty = sim.people.typhoid

        new_patients, old_patients = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        # Apply product to new and old
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results['n_started_tr'][self.ti] = newly_treated
        self.results['n_treated'][self.ti] = all_treated

        # Check if any fully cleared
        treated = ss.uids.cat(new_patients, old_patients)
        cleared_uids = treated.intersect((ty.infectiousness < 0).uids)
        if len(cleared_uids):
            # Infectiousness => 0
            ty.infectiousness[cleared_uids] = 0.0
            # Clear states
            for state_name in ['prepatent', 'acute', 'subclinical', 'chronic']:
                ty.statesdict[state_name][cleared_uids] = False
            # Reset time-of-death, etc.
            for tstate_name in [
                'ti_prepatent', 'ti_acute', 'ti_seek_trtmnt', 'ti_subclinical',
                'ti_chronic', 'ti_dead'
            ]:
                ty.statesdict[tstate_name][cleared_uids] = np.nan

            # Now set them as recovered
            ty.statesdict['recovered'][cleared_uids] = True
            ty.statesdict['ti_recovered'][cleared_uids] = self.ti
            # Choose next step to become susceptible
            ty.statesdict['ti_susceptible'][cleared_uids] = self.ti + 1
            # Recalculate results
            ty.update_results()
        return

    def get_eligible(self):
        ty = self.sim.people.typhoid
        infected_uids = (ty.infected).uids
        under_treatment = (self.treated).uids
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.remove(under_treatment)
        return new_patients, old_patients


# ---------------------------------------------------------------------------
# DIAGNOSTICS
# ---------------------------------------------------------------------------
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    prob_t = Probability(eligible person is tested)
    prob_tp = Probability(test is positive if infected
    """
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None,
                 eligibility_kwargs=None, **kwargs):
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
        self.results += ss.Result(
            self.name,
            'new_positive',
            shape=self.t.npts,
            dtype=int,
            label='New Positive'
        )
        self.results += ss.Result(
            self.name,
            'new_tested',
            shape=self.t.npts,
            dtype=int,
            label='New Tested'
        )
        self.results += ss.Result(
            self.name,
            'positivity',
            shape=self.t.npts,
            dtype=float,
            label='Positivity'
        )
        # Default eligibility if none
        if self.eligibility is None:
            self.eligibility = self._default_eligibility
        return

    def step(self):
        # Step includes retesting eligibility, sampling coverage, applying test
        sim = self.sim
        self.check_still_positive()
        eligible_uids = self._compute_eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Among tested, see who is actually infected
        ty = sim.people.typhoid
        infected_uids = (ty.infected).uids
        possible_pos = tested_uids.intersect(infected_uids)
        test_positive = self.test_dist.filter(possible_pos)

        # Update states
        self.tested[tested_uids] = True
        self.positive[test_positive] = True
        self.ti_tested[tested_uids] = self.ti
        self.ti_positive[test_positive] = self.ti

        # Results
        self.results['new_tested'][self.ti] = len(tested_uids)
        self.results['new_positive'][self.ti] = len(test_positive)
        self.results['positivity'][self.ti] = sc.safedivide(
            self.results['new_positive'][self.ti],
            self.results['new_tested'][self.ti]
        )
        return

    def check_still_positive(self):
        # If no longer infected, remove positive
        not_infected = ~(self.sim.people.typhoid.infected)
        self.positive[not_infected.uids] = False
        return

    def _default_eligibility(self):
        # Default: test chronic carriers who haven't been tested yet
        ty = self.sim.people.typhoid
        chronic_untested = ty.chronic & (~self.tested)
        return chronic_untested.uids

    def _compute_eligibility(self):
        if callable(self.eligibility) and (self.eligibility_kwargs is not None):
            return self.eligibility(self.sim, **self.eligibility_kwargs)
        elif callable(self.eligibility):
            return self.eligibility(self.sim)
        else:
            return sc.promotetoarray(self.eligibility)


# ---------------------------------------------------------------------------
# ENVIRONMENTAL
# ---------------------------------------------------------------------------
class WASH(ss.Intervention):
    """
    Base class for a family of WASH interventions that reduce or modulate
    parameters related to shedding, dose, or exposures. By default, each step
    checks if we are in the time window [start, start+dur], and if so, updates
    the parameter based on an efficacy pattern or function.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy
        self.efficacy = 0.0
        self.end = None
        self.time = None  # Discrete steps from 0...dur
        self.ti_local = 0.0  # local stepping
        self.target_baseline = None
        self.target_attr_path = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Convert to starSim’s date approach
        if self.start is None:
            self.start = self.pars.start
        if self.dur is None:
            self.dur = self.pars.stop - self.pars.start

        # We store times for each step
        dt = self.sim.t.dt
        npts = int(self.dur / dt) if self.dur > 0 else 0
        # Make a time array for evaluating the pattern
        self.time = np.linspace(0, self.dur, npts) if npts > 0 else []

        self.results += ss.Result(self.name, 'efficacy', shape=self.t.npts, dtype=float, label='Intervention Efficacy')
        self.results += ss.Result(self.name, 'effective_value', shape=self.t.npts, dtype=float, label='Target Value')

        if isinstance(self.efficacy_pattern, (int, float)):
            # Convert to pattern-like function
            val = self.efficacy_pattern
            self.efficacy_pattern = lambda t: val

        return

    def step(self):
        # By default, do nothing if not within [start ... start+dur]
        year = self.t.now('year')
        if year < self.start or not len(self.time):
            self.results['effective_value'][self.ti] = self.target_baseline if self.target_baseline is not None else 0
            return

        # Next local step
        if self.ti_local < len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[int(self.ti_local)])
            self.ti_local += 1
        else:
            self.efficacy = self.efficacy_pattern(self.dur)

        # Apply the effect
        self.update_target_value()
        self.results['efficacy'][self.ti] = self.efficacy
        return

    def update_target_value(self):
        # Overwrite in child classes
        pass

    def fetch_target_baseline(self):
        # e.g. navigate sim.demographics.environmentalpool.pars.transmission.shedding_rate
        # by following each attribute in self.target_attr_path
        attr = self.sim
        for x in self.target_attr_path[:-1]:
            attr = getattr(attr, x)
        final_name = self.target_attr_path[-1]
        val = getattr(attr, final_name)
        return val

    def set_target_value(self, new_val):
        attr = self.sim
        for x in self.target_attr_path[:-1]:
            attr = getattr(attr, x)
        final_name = self.target_attr_path[-1]
        setattr(attr, final_name, new_val)
        return


class shedding_reduction(WASH):
    """
    Simulates a reduction in daily shedding amounts into environment
    (e.g. improved sanitation).
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        # example path
        self.target_attr_path = [
            'demographics', 'environmentalpool', 'pars',
            'transmission', 'shedding_rate'
        ]
        self.target_baseline = self.fetch_target_baseline()
        return

    def update_target_value(self):
        # new value = (1 - efficacy) * baseline
        new_val = (1.0 - self.efficacy) * self.target_baseline
        self.set_target_value(new_val)
        self.results['effective_value'][self.ti] = new_val
        return


class environmental_exposure_reduction(WASH):
    """
    Interpreted as a multiplier on #exposures in environment-based transmissions
    (like limiting raw produce, new cooking practices, etc.)
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'diseases', 'typhoid', 'pars',
            'transmission', 'exposure2env_rate', 'lam'
        ]
        self.target_baseline = self.fetch_target_baseline()
        return

    def update_target_value(self):
        # new value = (1 - efficacy) * baseline
        new_val = (1.0 - self.efficacy) * self.target_baseline
        self.set_target_value(new_val)
        self.results['effective_value'][self.ti] = new_val
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Updates the environment's 'rel_trans' as a function of the time-based
    trapezoid pattern or other piecewise pattern. Typically used for seasonal
    or multi-peak shapes.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'demographics', 'environmentalpool', 'pars',
            'transmission', 'rel_trans'
        ]
        self.target_baseline = self.fetch_target_baseline()
        return

    def update_target_value(self):
        new_val = self.efficacy * self.target_baseline
        self.set_target_value(new_val)
        self.results['effective_value'][self.ti] = new_val
        return


class environmental_cleanup(WASH):
    """
    Explicitly reduces the CFU_conc in the environment's state variable
    (sv.cfu_conc) at each time step by 'efficacy' fraction.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def step(self):
        # Instead of changing a single param, we reduce cfu_conc for today's index
        year = self.t.now('year')
        if year < self.start or not len(self.time):
            return
        if self.ti_local < len(self.time):
            factor = self.efficacy_pattern(self.time[int(self.ti_local)])
            self.ti_local += 1
        else:
            factor = self.efficacy_pattern(self.dur)

        # cfu_conc => cfu_conc*(1-factor)
        t_ind = self.ti - 1
        cfu_arr = self.sim.demographics.environmentalpool.sv.cfu_conc
        if 0 <= t_ind < len(cfu_arr):
            cfu_arr[t_ind] = cfu_arr[t_ind] * (1.0 - factor)
        self.results['efficacy'][self.ti] = factor
        return


class behavioral_change(WASH):
    """
    Examples: handwashing, cooking changes, etc. Interpreted here as a multiplier
    on an individual's rel_sus for typhoid. Typically 1 - efficacy times baseline.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self.fetch_target_baseline()
        return

    def update_target_value(self):
        new_val = (1.0 - self.efficacy) * self.target_baseline
        self.set_target_value(new_val)
        self.results['effective_value'][self.ti] = new_val
        return


class environmental_seasonality(ss.Intervention):
    """
    Example: add a seasonal CFU each time step. Could be partial-sinusoid or
    trapezoid pattern. Values are added onto the environment’s cfu_conc.
    """
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti_local = 0
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = self.pars.start
        if self.dur is None:
            self.dur = self.pars.stop - self.pars.start

        dt = self.sim.t.dt
        npts = int(self.dur / dt) if self.dur > 0 else 0
        self.time = np.linspace(0, self.dur, npts) if npts > 0 else []

        self.results += ss.Result(
            self.name,
            'seasonal_cfu',
            shape=self.t.npts,
            dtype=float,
            label='Seasonal CFUs'
        )
        return

    def step(self):
        year = self.t.now('year')
        if year < self.start or not len(self.time):
            return
        if self.ti_local < len(self.time):
            cfu_add = self.pattern(self.time[int(self.ti_local)])
            self.ti_local += 1
        else:
            cfu_add = self.pattern(self.dur)

        # Add to environment
        epool = self.sim.demographics.environmentalpool
        arr = epool.sv.cfu_conc
        t_ind = self.ti - 1
        if 0 <= t_ind < len(arr):
            val = arr[t_ind] * epool.pars.volume
            arr[t_ind] = (val + cfu_add) / epool.pars.volume
            self.results['seasonal_cfu'][self.ti] = cfu_add
        return


# ---------------------------------------------------------------------------
# PRODUCTS
# ---------------------------------------------------------------------------
class infectiousness_redux(ss.Product):
    """
    Reduces agent’s typhoid.infectiousness by some multiplier, e.g. 0.5 => half.
    Usually applied to acute cases for partial relief.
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
    Clears portion of agent’s infectiousness each step, eventually reaching <0
    and marking them as recovered.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction per year
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # fraction per day => times dt
        dt_factor = (self.pars.clearence_rate / day2year) * sim.t.dt
        current_inf = sim.people.typhoid.infectiousness[uids]
        delta = current_inf * dt_factor
        sim.people.typhoid.infectiousness[uids] -= delta
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    Example routine vaccination with possible booster. Agents have up to two
    doses. The vaccine triggers an acquired immunity response that decays (via
    imm_waning_time).
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None,
                 age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)  # Placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # If we interpret prob as annual probability, dt is accounted for in RoutineDelivery
        # Booster probability is likewise carried over
        if self.debug:
            self.results += ss.Result(
                self.name,
                'immunity',
                shape=(self.t.npts, self.pars.n_agents),
                dtype=float,
                label='Acquired Immunity'
            )
        return

    def age_eligibility(self):
        p = self.sim.people
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', 999)
        in_range = (p.age >= min_age) & (p.age < max_age)
        return in_range.uids

    def step(self):
        # Standard routine approach: check self.timepoints
        sim = self.sim
        ty = sim.diseases.typhoid
        if sim.ti in self.timepoints:
            ti_idx = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[ti_idx]
            # 1. new first dose
            not_vacc = ~self.vaccinated
            elig_age = self.check_eligibility()  # from parent
            is_eligible_not_vax = elig_age & not_vacc
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.t.now('year')
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # 2. booster for those waiting
            booster_p = self.booster_prob[ti_idx]
            if booster_p > 0.0:
                # Decrement time to booster
                waiting = (self.n_doses == 1) & (self.t_to_booster > 0.0)
                # Only reduce it if they are already vaccinated
                self.t_to_booster[waiting.uids] -= self.t.dt
                # If ready
                is_ready = (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_p)
                new_booster_uids = self.coverage_dist.filter(is_ready)
                if len(new_booster_uids):
                    self.t_vaccinated[new_booster_uids] = sim.t.now('year')
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.n_doses[new_booster_uids] += 1
                    self.t_to_booster[new_booster_uids] = np.inf

        # (Re)compute immunity
        self.update_acquired_immunity()
        # Convert immunity to rel_sus
        # e.g. rel_sus[u] = 1 - immunity
        vac_uids = self.vaccinated.uids
        ty.rel_sus[vac_uids] = 1.0 - ty.immunity_acquired[vac_uids]
        return

    def update_acquired_immunity(self):
        # Waning logic = peak * box_exponential(t, t0, fixed_immunity, decay)
        sim = self.sim
        ti = self.ti
        ty = sim.diseases.typhoid
        # For each vaccinated agent, compute new immunity
        uids = self.vaccinated.uids
        if not len(uids):
            return
        t_vacc = self.t_vaccinated[uids]
        a_vacc = self.a_vaccinated[uids]
        current_year = sim.t.now('year')
        # Peak immunity
        max_imm = ty.imm_peak(a_vacc)
        # Time to decay
        fix_imm = ty.imm_fixed_dur(a_vacc)
        decay = ty.imm_waning_time(a_vacc)
        val = np.clip(
            max_imm * tyum.box_exponential(current_year, t_vacc, fix_imm, decay),
            a_min=0.0, a_max=1.0
        )
        ty.immunity_acquired[uids] = val

        if self.debug:
            # Store immunity for each agent
            self.results['immunity'][ti, :] = ty.immunity_acquired[:]
        return


class blocking_vaccine(ss.Product):
    """
    "Leaky" or "All-or-nothing" approach. By default, leaky=True => everyone
    who receives it has partial efficacy each exposure. If leaky=False, there's
    a probability "efficacy" that they are fully protected (i.e., 0% chance).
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
            # with prob=efficacy, agent is fully protected => rel_sus=0
            n = len(uids)
            r = np.random.binomial(1, 1 - self.pars.efficacy, n)
            people.typhoid.rel_sus[uids] *= r
        return


class typhoid_vaccine(ss.Vx):
    """
    Typhoid Vaccine that modifies the probability of infection:
      - leaky = True => partial protection: susceptibility is multiplied by (1-efficacy)
      - leaky = False => "all-or-nothing" => with prob=efficacy => fully protected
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
            arr = np.random.binomial(1, (1.0 - self.pars.efficacy), size=len(uids))
            people.typhoid.rel_sus[uids] *= arr
        return