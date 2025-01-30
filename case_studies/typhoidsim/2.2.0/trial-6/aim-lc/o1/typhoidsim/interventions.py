"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaign that finds eligible people) and also products.
"""
import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


# Interventions
# Diagnostics
__all__  = ['base_test']
# Treatments applied to people
__all__ += ['acute_treatment', 'infection_clearence', 'vaccination_with_waning']
# Interventions applied to the environment or environmental transmission
__all__ += ['shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
            'environmental_seasonality', 'environmental_trapezoidal_modulation']
# Interventions that are not treatments but change some of the agents properties
__all__ += ['behavioral_change']
# Products
__all__ += ['infectiousness_redux', 'infectiousness_clearence', 'blocking_vaccine',
            'typhoid_vaccine']


# -- Treatments
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. new candidates: acute agents who are untreated and would
            seek treatment today
       - b. previous candidates: acute agents under treatment continue to
            be under treatment until they are no longer acute
    - 1. Of the ones that are eligible to 'seek' treatment today, decide who
         does and who doesn't receive treatment
    - 2. Treat new candidates
    - 3. Count how many people receive treatment today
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
        self.results += ss.Result('n_treated', shape=self.t.npts, dtype=int, label="Number treated")
        self.initialized = True
        return

    def get_eligible(self):
        """
        Get the agent indices who are newly eligible for treatment on this timestep.
        """
        # If an eligibility function is provided, use that
        if callable(self.eligibility):
            return self.eligibility(self.sim)

        # By default, only agents who have acute typhoid and are scheduled to seek treatment now
        acute_uids = (self.sim.people.typhoid.acute).uids
        seeks_treatment = (self.sim.people.typhoid.ti_seek_trtmnt == self.t.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates

    def step(self):
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated > 0:
            self.product.administer(self.sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results.n_treated[self.t.ti] = newly_treated
        return


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic).

    This is expected to use the "infectiousness_clearence" product, which
    results in progressive clearing of the infection over time.

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. new candidates: infected agents
       - b. previous candidates: people under treatment continue to
            be under treatment until they are no longer infected
    - 1. Apply the product to new and old patients
    - 2. If the infection is cleared, reset associated Typhoid states
    - 3. Count how many people receive treatment
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('n_treated',      shape=self.t.npts, dtype=int, label="Total treated (# new + old)")
        self.results += ss.Result('n_started_tr',   shape=self.t.npts, dtype=int, label="Newly started treatment")
        self.initialized = True
        return

    def get_eligible(self):
        """
        Return which agents are newly infected, and which are already under treatment.
        """
        # If custom eligibility is provided, use it
        if callable(self.eligibility):
            return self.eligibility(self.sim)

        # By default, "eligible" means "infected"
        infected_uids = (self.sim.people.typhoid.infected).uids
        under_treatment = self.treated.uids
        untreated = infected_uids.remove(under_treatment)

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = untreated
        return new_patients, old_patients

    def step(self):
        new_patients, old_patients = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        if newly_treated:
            self.product.administer(self.sim, new_patients)
            self.treated[new_patients] = True

        if len(old_patients):
            self.product.administer(self.sim, old_patients)

        self.results.n_started_tr[self.t.ti] = newly_treated
        self.results.n_treated[self.t.ti]    = all_treated

        # Check if infection is cleared in this step
        treated = ss.uids.cat(new_patients, old_patients)
        cleared_uids = treated[self.sim.people.typhoid.infectiousness[treated] < 0]
        if len(cleared_uids):
            # Reset infectiousness
            self.sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent","acute","subclinical","chronic"]:
               self.sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time of death or next state if needed
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                self.sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Mark them as recovered
            self.sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            self.sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = self.t.ti
            self.sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = self.t.ti + 1

            # Update results for Typhoid
            self.sim.people.typhoid.update_results()
        return


# -- Diagnostics
class base_test(ss.Intervention):
    """
    Default test: find who is a chronic typhoid carrier.

    Args:
         prob_t  (float): Probability of an eligible person being tested
         prob_tp (float): Probability that a tested infected person tests positive (true positive)
         eligibility (array/callable): Indices or a function returning indices
         eligibility_kwargs (dict): Optional kwargs for the eligibility function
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
        self.results += ss.Result('new_positive', shape=self.t.npts, dtype=int,   label="New test positives")
        self.results += ss.Result('new_tested',   shape=self.t.npts, dtype=int,   label="New tested")
        self.results += ss.Result('positivity',   shape=self.t.npts, dtype=float, label="Test positivity rate")

        # By default, test once for chronic carriers
        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        return

    def default_eligibility(self, sim):
        """ Default: test chronic carriers who have not been tested before """
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def get_eligible(self):
        """
        Return the UIDs that are eligible for testing on this step
        """
        if callable(self.eligibility):
            if self.eligibility_kwargs is None:
                return self.eligibility(self.sim)
            else:
                return self.eligibility(self.sim, **self.eligibility_kwargs)
        else:
            # assume it's an array of UIDs
            return ss.uids(self.eligibility)

    def step(self):
        self.check_still_positive()
        eligible_uids = self.get_eligible()

        # Decide who gets tested
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Among the tested, see who is truly infected
        infected_uids = (self.sim.people.typhoid.infected).uids
        infected_tested = infected_uids.intersect(tested_uids)

        # Now decide who returns a positive test among those infected
        self.test_dist.set(p=self.prob_tp)
        tested_pos_uids = self.test_dist.filter(infected_tested)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = self.t.ti
        self.ti_positive[tested_pos_uids] = self.t.ti

        # Update results
        new_tested = len(tested_uids)
        new_positive = len(tested_pos_uids)
        self.results.new_tested[self.t.ti]   = new_tested
        self.results.new_positive[self.t.ti] = new_positive
        self.results.positivity[self.t.ti]   = sc.safedivide(new_positive, new_tested)

        return

    def check_still_positive(self):
        """ If a previously positive agent is no longer infected, reset their positivity """
        not_infected = (~self.sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    A generic environmental intervention that modifies some parameter or state
    in the environment, typically over an interval of time with a provided
    efficacy or pattern of efficacy.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy  # pattern object or scalar
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = self.sim.pars.start
        if self.dur is None:
            self.dur = self.sim.pars.stop - self.sim.pars.start

        # Create a local time array
        self.time = sc.inclusiverange(0, self.dur, self.sim.pars.dt)

        self.results += ss.Result('efficacy',        shape=self.t.npts, dtype=float)
        self.results += ss.Result('effective_value', shape=self.t.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self):
        """
        Retrieve the baseline value for the environment parameter
        specified by self.target_attr_path
        """
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        val = getattr(attr, self.target_attr_path[-1])
        return val

    def _set_target_val_par(self, val):
        """
        Set a scalar parameter at self.target_attr_path
        """
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
        return

    def step(self):
        """
        On each step, if sim time >= start, apply the pattern-based update
        """
        year = self.t.now('year')
        if year < self.start or not len(self.time):
            # Not yet time to do anything
            self.results.efficacy[self.t.ti] = 0.0
            self.results.effective_value[self.t.ti] = self.target_baseline if self.target_baseline else 0.0
            return

        # Evaluate the efficacy at the next slice
        self.efficacy = self.efficacy_pattern(self.time[0])
        self.time = self.time[1:]
        new_val = (1.0 - self.efficacy)*self.target_baseline
        self._set_target_val_par(new_val)
        self.results.efficacy[self.t.ti] = self.efficacy
        self.results.effective_value[self.t.ti] = new_val
        self.ti += 1
        return


class shedding_reduction(WASH):
    """
    Sanitation interventions that reduce daily shedding amounts
    (transmission.shedding_rate).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','shedding_rate']
        self.target_baseline = self._get_target_baseline()
        return


class environmental_exposure_reduction(WASH):
    """
    Reduce exposure frequency or rate (diseases.typhoid.pars.transmission.exposure2env_rate.lam).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','pars','transmission','exposure2env_rate','lam']
        self.target_baseline = self._get_target_baseline()
        return


class environmental_trapezoidal_modulation(WASH):
    """
    A time-varying (often trapezoidal) pattern that modifies rel_trans in the environment.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics','environmentalpool','pars','transmission','rel_trans']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        year = self.t.now('year')
        if year < self.start or not len(self.time):
            self.results.efficacy[self.t.ti] = 0.0
            self.results.effective_value[self.t.ti] = self.target_baseline
            return

        current_day = year * days_per_year
        self.efficacy = self.efficacy_pattern(current_day)
        new_val = self.efficacy * self.target_baseline
        self._set_target_val_par(new_val)
        self.results.efficacy[self.t.ti] = self.efficacy
        self.results.effective_value[self.t.ti] = new_val
        self.ti += 1
        return


class environmental_cleanup(WASH):
    """
    Directly lowers the CFU concentration array by a certain fraction
    each day (or each step).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        # We'll store cfu_conc in the environmentalpool's sv
        # Typically cfu_conc is an array across time steps
        self.target_attr_path = ['demographics','environmentalpool','sv','cfu_conc']
        return

    def step(self):
        year = self.t.now('year')
        if year < self.start or not len(self.time):
            return

        efficacy = self.efficacy_pattern(self.time[0])
        self.time = self.time[1:]
        # We reduce the CFU last index by efficacy
        # "ti-1" might be the "previous" day
        idx = self.t.ti - 1
        if idx < 0:
            idx = 0
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        arr_name = self.target_attr_path[-1]
        arr = getattr(attr, arr_name)
        if 0 <= idx < len(arr):
            old_val = arr[idx]
            new_val = (1.0 - efficacy)*old_val
            arr[idx] = new_val
        self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates a reduction in dose or exposure from personal behaviors (handwashing, etc.).
    For Typhoid, we approximate this as reducing diseases.typhoid.rel_sus.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases','typhoid','rel_sus']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        year = self.t.now('year')
        if year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - efficacy)*self.target_baseline
            self._set_target_val_par(new_val)
            if 'efficacy' in self.results:
                self.results.efficacy[self.t.ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Increases CFUs in the environment over time according to a seasonal pattern.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = self.sim.pars.start
        if self.dur is None:
            self.dur = self.sim.pars.stop - self.sim.pars.start
        self.time = sc.inclusiverange(0, self.dur, self.sim.pars.dt)
        self.results += ss.Result('seasonal_cfu', shape=self.t.npts, dtype=float, label="Seasonal CFUs added")
        self.initialized = True
        return

    def step(self):
        year = self.t.now('year')
        if year >= self.start and len(self.time):
            add_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            envpool = self.sim.demographics.environmentalpool
            idx = self.t.ti - 1
            if idx < 0:
                idx = 0
            current_cfu = envpool.sv.cfu_conc[idx] * envpool.pars.volume
            new_cfu = (current_cfu + add_cfu)/envpool.pars.volume
            envpool.sv.cfu_conc[idx] = new_cfu
            self.results.seasonal_cfu[self.t.ti] = add_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness for acute cases.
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
    Gradual clearing of CFU from infected individuals,
    with a rate-based approach (clearence_rate).
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction of CFUs cleared per day
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        # reduce a fraction of the CFUs each day
        daily_clear = (self.pars.clearence_rate / day2year) * sim.pars.dt
        to_clear = sim.people.typhoid.infectiousness[uids] * daily_clear
        sim.people.typhoid.infectiousness[uids] -= to_clear
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A routine-delivery vaccination that confers time-limited acquired immunity,
    which decays (wanes) over time. Agents can receive multiple doses.

    Args:
         booster_prob  (float): Probability of receiving a booster once it's due
         dose_interval (float): Interval in years between first dose and booster
         age_pars      (dict): e.g. dict(min_age=0, max_age=5)
         debug         (bool): If True, store extra results
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.debug = debug
        self.coverage_dist = ss.bernoulli(p=0)  # placeholder
        self.eligibility = self.age_eligibility

        self.vaccinated   = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses      = ss.FloatArr('n_doses')

        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Convert booster probability to arrays if needed
        self.booster_prob = self.booster_prob * np.ones_like(self.prob)
        # If debug, store immAcquired for all agents
        if self.debug:
            n_agents = self.sim.pars.n_agents
            self.results += ss.Result('immunity', shape=(self.t.npts, n_agents), dtype=float, label="Acquired Immunity")
        return

    def age_eligibility(self, sim):
        is_eligible = (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
        return is_eligible

    def update_acquired_immunity(self, uids):
        """
        Update acquired immunity for vaccinated agents using
        time-since-vaccination (ti) logic from typhoid module
        """
        module = self.sim.diseases.typhoid
        t_vacc = self.t_vaccinated[uids]
        age_vacc = self.a_vaccinated[uids]
        max_immu = module.imm_peak(age_vacc)
        fix_immu = module.imm_fixed_dur(age_vacc)
        decay    = module.imm_waning_time(age_vacc)

        # Time-based decay
        year_now = self.t.now('year')
        # For each agent, time since vaccination
        dt_vacc = year_now - t_vacc
        # Use a "box-exponential" shape for the immunity decay
        # imm(t) = max_immu * boxexp(t, t_vacc, fix_immu, decay)
        imm_values = np.clip(max_immu * tyum.box_exponential(year_now, t_vacc, fix_immu, decay), a_min=0.0, a_max=1.0)
        module.immunity_acquired[uids] = imm_values
        return

    def step(self):
        # Only proceed if still within the time window
        cur_year = self.t.now('year')
        if not (self.start_year <= cur_year <= self.end_year):
            # But do keep updating immunity for those already vaccinated
            vaccinated_now = self.vaccinated.uids
            if len(vaccinated_now):
                self.update_acquired_immunity(vaccinated_now)
                # Then update overall susceptibility
                self.sim.diseases.typhoid.rel_sus[vaccinated_now] = 1.0 - self.sim.diseases.typhoid.immunity_acquired[vaccinated_now]
            return

        # Decrement time to booster
        self.t_to_booster[self.t_to_booster > 0.0] -= self.sim.pars.dt

        # Figure out which year index in self.prob to use
        # For routine delivery, we do the same logic as parent class
        idxes = sc.findinds(self.timepoints, self.t.ti)
        if not len(idxes):
            # Nothing to do
            return
        idx = idxes[0]
        coverage = self.prob[idx]

        # First dose
        is_eligible = self.check_eligibility(self.sim)
        unvaccinated = is_eligible & (~self.vaccinated)
        self.coverage_dist.set(p=coverage)
        new_accept = self.coverage_dist.filter(unvaccinated)
        if len(new_accept):
            self.vaccinated[new_accept]      = True
            self.t_vaccinated[new_accept]    = self.t.now('year')
            self.a_vaccinated[new_accept]    = self.sim.people.age[new_accept]
            self.n_doses[new_accept]         = 1
            self.t_to_booster[new_accept]    = self.dose_interval

        # Booster
        booster_cov = self.booster_prob[idx]
        if booster_cov > 0.0:
            # Agents with exactly 1 dose, time to booster
            booster_eligible = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
            self.coverage_dist.set(p=booster_cov)
            new_boost = self.coverage_dist.filter(booster_eligible)
            if len(new_boost):
                self.t_vaccinated[new_boost] = self.t.now('year')
                self.a_vaccinated[new_boost] = self.sim.people.age[new_boost]
                self.t_to_booster[new_boost] = np.inf
                self.n_doses[new_boost]     += 1

        # Update acquired immunity
        vaccinated_now = self.vaccinated.uids
        if len(vaccinated_now):
            self.update_acquired_immunity(vaccinated_now)
            self.sim.diseases.typhoid.rel_sus[vaccinated_now] = 1.0 - self.sim.diseases.typhoid.immunity_acquired[vaccinated_now]

        # If debug, store
        if self.debug:
            self.results.immunity[idx,:] = self.sim.diseases.typhoid.immunity_acquired[:]
        return


class blocking_vaccine(ss.Product):
    """
    Acquisition-blocking vaccine that modifies the effective
    'susceptibility level' of the agent.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=1.0
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        If efficacy=0.8, agent's chance of infection is reduced
        by 0.8 (like a leaky approach).
        """
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A (leaky or all-or-nothing) prophylactic vaccine that modifies
    each agent's rel_sus factor to reduce infection probability.

    Args:
        efficacy (float): Efficacy in [0,1]
        leaky (bool): If True, each exposure is partially blocked;
                      else interpret efficacy as the fraction fully protected.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            # Each agent's susceptibility is multiplied by (1 - efficacy)
            people.typhoid.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # Probability that vaccine confers total protection to each person
            takes = np.random.binomial(n=1, p=1.0 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] *= takes
        return
