
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., a campaign that finds eligible people) and also products.
"""
import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


__all__ = [
    # Diagnostics
    'base_test',
    # Treatments
    'acute_treatment',
    'infection_clearence',
    'vaccination_with_waning',
    # Environmental interventions
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
    # Non-treatment adjustments
    'behavioral_change',
    # Products
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]


#---------------------------------------------------------------------
# TREATMENTS
#---------------------------------------------------------------------
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects, expected to use an "infectiousness_redux"
    product. Reduces the infectiousness level for agents in the acute stage.

    The workflow:
      1. Find new candidates who are acute and seeking treatment today.
      2. Decide who actually receives treatment.
      3. Administer product to those who are newly treated.
      4. Track how many agents were treated.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        # Probability distribution for coverage
        self.prob = sc.promotetoarray(prob)
        self.coverage_dist = ss.bernoulli(p=self.prob)

        self.eligibility = eligibility
        self._parse_product(product)

        # Track who was treated
        self.define_states(
            ss.State('treated', default=False, label='Treated acute typhoid')
        )

    def init_pre(self, sim):
        super().init_pre(sim)
        # Define results for tracking
        self.define_results(
            ss.Result('n_treated', shape=self.t.npts, timevec=self.t.timevec, dtype=int,
                      label="Number Treated (acute)")
        )

    def step(self):
        sim = self.sim
        ti = self.ti

        # Find newly eligible
        new_candidates = self.get_eligible()
        # Coverage
        receive_uids = self.coverage_dist.filter(new_candidates)

        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results.n_treated[ti] = newly_treated

    def get_eligible(self):
        """
        Identify newly eligible patients: who are in the acute stage
        and seeking treatment today.
        """
        # If the user supplies an eligibility function, they can override
        if callable(self.eligibility):
            return self.eligibility(self.sim)

        ty = self.sim.diseases.typhoid
        # People who are acute
        acute_uids = ty.acute.uids
        # People scheduled to seek treatment today
        seeks_treatment = (ty.ti_seek_trtment == self.ti).true()
        new_candidates = acute_uids & seeks_treatment
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection entirely (prepatent, acute,
    subclinical, chronic).

    Expected to use an "infectiousness_clearence" product, which drives
    the shedding down each timestep.

    The workflow:
      1. Find new patients (i.e. infected) who aren't yet on clearance, plus those
         already receiving it.
      2. Administer product on them each step.
      3. If the product has cleared their infection (infectiousness < 0), switch
         them to recovered.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)

        self.define_states(
            ss.State('treated', default=False, label='Clearing infection')
        )

    def init_pre(self, sim):
        super().init_pre(sim)
        self.define_results(
            ss.Result('n_treated', shape=self.t.npts, timevec=self.t.timevec, dtype=int,
                      label="Treated (all forms)"),
            ss.Result('n_started_tr', shape=self.t.npts, timevec=self.t.timevec, dtype=int,
                      label="Started Clearance"),
        )

    def step(self):
        sim = self.sim
        ti = self.ti
        ty = sim.diseases.typhoid

        new_patients, old_patients = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results.n_started_tr[ti] = newly_treated
        self.results.n_treated[ti] = all_treated

        # Check for clearance
        treated = new_patients | old_patients
        cleared_uids = treated & (ty.infectiousness < 0)
        if cleared_uids.any():
            self.clear_infection(cleared_uids)

    def clear_infection(self, cleared_uids):
        """
        Reset states for these cleared individuals.
        """
        sim = self.sim
        ty = sim.diseases.typhoid
        # Infectiousness
        ty.infectiousness[cleared_uids] = 0.0
        # Reset states
        for state in ["prepatent", "acute", "subclinical", "chronic"]:
            ty.statesdict[state][cleared_uids] = False
        # Reset times
        for tvar in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
            ty.statesdict[tvar][cleared_uids] = np.nan
        # Switch to recovered
        ty.statesdict["recovered"][cleared_uids] = True
        ty.statesdict["ti_recovered"][cleared_uids] = self.ti
        ty.statesdict["ti_susceptible"][cleared_uids] = self.ti + 1
        # Update disease results
        ty.update_results()

    def get_eligible(self):
        """
        Get infected patients, split into new vs. old.
        """
        ty = self.sim.diseases.typhoid
        infected_uids = ty.infected.uids

        under_treatment = self.treated.true()
        untreated = ~under_treatment

        old_patients = infected_uids & under_treatment
        new_patients = infected_uids & untreated
        return new_patients, old_patients


#---------------------------------------------------------------------
# DIAGNOSTICS
#---------------------------------------------------------------------
class base_test(ss.Intervention):
    """
    A diagnostic test, by default for chronic carriers, but can be used for
    others. Once tested, an agent doesn't get tested again by default.

    Args:
        prob_t (float): Probability of testing an eligible agent
        prob_tp (float): Probability that an infected agent tests positive
        eligibility: Indices or a callable returning UIDs
        eligibility_kwargs: Extra kwargs for the eligibility function
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs

        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)

        # States: tested & positive
        self.define_states(
            ss.State('tested', default=False),
            ss.State('positive', default=False),
            ss.FloatArr('ti_tested'),
            ss.FloatArr('ti_positive')
        )

    def init_pre(self, sim):
        super().init_pre(sim)
        self.define_results(
            ss.Result('new_tested',   shape=self.t.npts, timevec=self.t.timevec, dtype=int,   label="New Tested"),
            ss.Result('new_positive', shape=self.t.npts, timevec=self.t.timevec, dtype=int,   label="New Positive"),
            ss.Result('positivity',   shape=self.t.npts, timevec=self.t.timevec, dtype=float, label="Positivity"),
        )

        # Default: test chronic carriers only, once
        if self.eligibility is None:
            self.eligibility = self.check_eligibility

    def step(self):
        sim = self.sim
        ti = self.ti

        self.check_still_positive()  # If no longer infected, reset

        eligible_uids = self._get_eligible()

        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        tested_count = len(tested_uids)

        # Among tested, find infected
        ty = sim.diseases.typhoid
        infected_tested = tested_uids & ty.infected.uids
        # Probability actual test positivity
        tested_pos_uids = self.test_dist.filter(infected_tested)

        # Update states
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = ti
        self.ti_positive[tested_pos_uids] = ti

        # Store results
        self.results.new_tested[ti] = tested_count
        pos_count = len(tested_pos_uids)
        self.results.new_positive[ti] = pos_count
        self.results.positivity[ti] = sc.safedivide(pos_count, tested_count)

    def check_still_positive(self):
        """ Reset positivity if no longer infected """
        sim = self.sim
        ty = sim.diseases.typhoid
        not_infected = ~ty.infected
        self.positive[not_infected.uids] = False

    def check_eligibility(self):
        """ Default: test chronic carriers if not tested yet """
        sim = self.sim
        ty = sim.diseases.typhoid
        chronic_uids = ty.chronic.uids
        not_tested = ~self.tested
        return chronic_uids & not_tested

    def _get_eligible(self):
        """ Call the user-supplied function or array for eligibility """
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(self.sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(self.sim)
        else:
            return ss.uids(self.eligibility)


#---------------------------------------------------------------------
# ENVIRONMENTAL INTERVENTIONS
#---------------------------------------------------------------------
class WASH(ss.Intervention):
    """
    Base class for Wash-like environmental interventions. Typically modifies an
    attribute of the environment or the disease parameters over time, based on a
    "pattern" describing the efficacy or coverage as a function of time.

    Derived classes override which attribute to target.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy
        self.efficacy = 0.0
        self.end = None
        self.ti_local = 0  # local time index
        self.time = None

        # We'll store the baseline or reference value of the parameter
        self.target_baseline = None
        self.target_attr_path = None

        self.define_results(
            ss.Result('efficacy',       scale=False, dtype=float),
            ss.Result('effective_value', scale=False, dtype=float),
        )

    def init_pre(self, sim):
        super().init_pre(sim)

        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.dur

        npts = self.t.npts
        self.time = np.linspace(0, self.dur, npts)  # "time" for pattern usage

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            # Turn it into a Pattern
            self.efficacy_pattern = Pattern("efficacy_const", pars={'efficacy': self.efficacy_pattern})

    def step(self):
        sim = self.sim
        ti = self.ti
        year = self.t.now('year')

        # By default, store the baseline if needed
        if self.target_baseline is not None:
            self.results.effective_value[ti] = self.target_baseline

        # Apply only after start
        if year >= self.start and self.ti_local < len(self.time):
            # Evaluate efficacy
            self.efficacy = self.efficacy_pattern(self.time[self.ti_local])
            self.ti_local += 1

            # Actually update the target
            # (Derived classes override how this is done)
            self._apply_target_value()

        # Store results
        self.results.efficacy[ti] = self.efficacy

    def _apply_target_value(self):
        """ Set the target parameter to (1.0 - efficacy)*baseline, if applicable. """
        pass


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions that reduce shedding of CFUs into the environment,
    by scaling the shedding_rate parameter.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        # Path to e.g. sim.demographics.environmentalpool.pars.transmission.shedding_rate
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars',
                                 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)

    def _get_target_baseline(self, sim):
        attr = sim
        for part in self.target_attr_path[:-1]:
            attr = getattr(attr, part)
        last_key = self.target_attr_path[-1]
        val = getattr(attr, last_key)
        return val

    def _apply_target_value(self):
        sim = self.sim
        attr = sim
        for part in self.target_attr_path[:-1]:
            attr = getattr(attr, part)
        last_key = self.target_attr_path[-1]

        new_val = (1.0 - self.efficacy)*self.target_baseline
        setattr(attr, last_key, new_val)
        self.results.effective_value[self.ti] = new_val


class environmental_exposure_reduction(WASH):
    """
    Modulates the exposure->environment contact rate, e.g. lam in exposure2env_rate.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'diseases', 'typhoid', 'pars', 'transmission',
            'exposure2env_rate', 'lam'
        ]
        self.target_baseline = self._get_target_baseline(sim)

    def _get_target_baseline(self, sim):
        attr = sim
        for part in self.target_attr_path[:-1]:
            attr = getattr(attr, part)
        last_key = self.target_attr_path[-1]
        val = getattr(attr, last_key)
        return val

    def _apply_target_value(self):
        sim = self.sim
        attr = sim
        for part in self.target_attr_path[:-1]:
            attr = getattr(attr, part)
        last_key = self.target_attr_path[-1]

        new_val = (1.0 - self.efficacy)*self.target_baseline
        setattr(attr, last_key, new_val)
        self.results.effective_value[self.ti] = new_val


class environmental_trapezoidal_modulation(WASH):
    """
    Modulates relative environmental transmission by a trapezoidal or other pattern.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)

    def step(self):
        sim = self.sim
        ti = self.ti
        year = self.t.now('year')
        if self.target_baseline is not None:
            self.results.effective_value[ti] = self.target_baseline

        if year >= self.start and self.ti_local < len(self.time):
            time_days = year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti_local += 1

            # Set directly
            self._apply_target_value()
        self.results.efficacy[ti] = self.efficacy

    def _apply_target_value(self):
        sim = self.sim
        attr = sim
        for part in self.target_attr_path[:-1]:
            attr = getattr(attr, part)
        last_key = self.target_attr_path[-1]
        new_val = self.efficacy * self.target_baseline
        setattr(attr, last_key, new_val)
        self.results.effective_value[self.ti] = new_val


class environmental_cleanup(WASH):
    """
    Modifies the environment's CFU concentration array, e.g., applying a cleanup factor
    each step to cfu_conc. Instead of a single parameter, it might be an array in time.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']

    def step(self):
        ti = self.ti
        sim = self.sim
        year = self.t.now('year')

        if year >= self.start and self.ti_local < len(self.time):
            efficacy = self.efficacy_pattern(self.time[self.ti_local])
            self.ti_local += 1

            # Get current CFU for this time step
            idx = ti - 1
            if idx >= 0:
                envpool = sim.demographics['environmentalpool'].sv.cfu_conc
                val = envpool[idx]
                # apply cleaning
                new_val = (1.0 - efficacy)*val
                envpool[idx] = new_val

            self.results.efficacy[ti] = efficacy

        # Nothing else to do
        self.results.effective_value[ti] = 0.0


class behavioral_change(WASH):
    """
    WASH or behavior changes that reduce dose or partial susceptibility.
    E.g. handwashing, water hygiene. Typically modifies the 'rel_sus' parameter
    on the disease to mitigate infection risk.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)

    def step(self):
        ti = self.ti
        sim = self.sim
        year = self.t.now('year')

        if year >= self.start and self.ti_local < len(self.time):
            efficacy = self.efficacy_pattern(self.time[self.ti_local])
            self.ti_local += 1

            new_val = (1.0 - efficacy)*self.target_baseline

            # Set new value
            attr = sim
            for part in self.target_attr_path[:-1]:
                attr = getattr(attr, part)
            last_key = self.target_attr_path[-1]
            setattr(attr, last_key, new_val)

            self.results.efficacy[ti] = efficacy
            self.results.effective_value[ti] = new_val
        else:
            self.results.efficacy[ti] = 0.0
            self.results.effective_value[ti] = self.target_baseline


class environmental_seasonality(ss.Intervention):
    """
    Adds seasonal CFU to the environment. Each step, we add a quantity from
    a user-supplied pattern to the environmental CFU reservoir.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.ti_local = 0
        self.time = None

        self.define_results(
            ss.Result('seasonal_cfu', scale=False, dtype=float,
                      label="Seasonal CFU contribution")
        )

    def init_pre(self, sim):
        super().init_pre(sim)

        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.dur

        self.time = np.linspace(0, self.dur, self.t.npts)

    def step(self):
        sim = self.sim
        ti = self.ti
        year = self.t.now('year')

        if year >= self.start and self.ti_local < len(self.time):
            seasonal_cfu = self.pattern(self.time[self.ti_local])
            self.ti_local += 1

            envmod = sim.demographics['environmentalpool']
            cfu_arr = envmod.sv.cfu_conc
            vol = envmod.pars.volume

            idx = ti - 1
            if idx >= 0 and idx < len(cfu_arr):
                old_val = cfu_arr[idx] * vol
                cfu_arr[idx] = (old_val + seasonal_cfu) / vol

            self.results.seasonal_cfu[ti] = seasonal_cfu
        else:
            self.results.seasonal_cfu[ti] = 0.0


#---------------------------------------------------------------------
# PRODUCTS
#---------------------------------------------------------------------
class infectiousness_redux(ss.Product):
    """
    A product that reduces the infectiousness of an agent's acute infection.
    By default, multiplier=0.5 => halving the shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier


class infectiousness_clearence(ss.Product):
    """
    A product that gradually clears infectiousness, by removing a fraction of
    the CFUs each day.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(clearence_rate=0.2)  # fraction of CFUs cleared per day
        self.update_pars(pars, **kwargs)

    def step(self):
        # A product can optionally do something each step. For example,
        # if we wanted a dynamic approach. But typically administer() is enough.
        pass

    def administer(self, sim, uids):
        # The fraction cleared each day depends on dt
        dt = sim.t.dt
        daily_rate = self.pars.clearence_rate / day2year
        fraction_cleared = daily_rate * dt
        # Infectiousness is reduced by fraction_cleared * current_infectiousness
        cfu = sim.people.typhoid.infectiousness[uids]
        reduce_amount = cfu * fraction_cleared
        sim.people.typhoid.infectiousness[uids] -= reduce_amount


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An example routine vaccination with a two-dose schedule.
    Once an agent receives a vaccination, we compute immunity. Over time, that
    immunity may wane. This is partially disease-specific and might rely on
    the disease's imm_ functions.

    Example: agent receives a first dose, sets n_doses=1, we schedule
    a booster via dose_interval. Then if the agent is still alive at that time,
    we attempt to apply a second dose with coverage=booster_prob.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None,
                 debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)

        self.debug = debug

        self.define_states(
            ss.State('vaccinated',   default=False),
            ss.FloatArr('t_vaccinated', default=np.nan),
            ss.FloatArr('a_vaccinated', default=np.nan),
            ss.FloatArr('t_to_booster', default=np.nan),
            ss.FloatArr('n_doses',      default=0.0),
        )

        if self.debug:
            self.define_results(
                ss.Result('immunity', shape=0)  # We'll resize in init_pre()
            )

    def init_pre(self, sim):
        super().init_pre(sim)
        dt = sim.t.dt

        # Make booster prob same length as prob
        self.booster_prob = self.booster_prob * np.ones_like(self.prob)

        if self.debug:
            # For storing immunity for each agent over time
            shape = (sim.t.npts, sim.pars.n_agents)
            self.define_results(
                ss.Result('immunity', shape=shape, dtype=float, auto_plot=False,
                          label="Acquired Immunity"),
            )

    def step(self):
        sim = self.sim
        ti = self.ti
        ty = sim.diseases.typhoid
        dt = self.sim.t.dt

        # First, decrement timers for boosters
        to_boost = self.t_to_booster.values
        valid = to_boost > 0
        to_boost[valid] -= dt
        self.t_to_booster.values = to_boost

        # Probability for first dose
        idx = sc.findinds(self.timepoints, ti)
        if len(idx):
            i_dose = idx[0]
            coverage = self.prob[i_dose]
            booster_prob = self.booster_prob[i_dose]
        else:
            coverage = 0.0
            booster_prob = 0.0

        # First dose
        # Eligible by age, not yet vaccinated
        is_eligible = self.check_eligibility()

        newly_eligible = is_eligible & (~self.vaccinated)
        self.coverage_dist.set(p=coverage)
        new_accept = self.coverage_dist.filter(newly_eligible)

        if len(new_accept):
            self.vaccinated[new_accept] = True
            self.t_vaccinated[new_accept] = self.t.now('year')
            self.a_vaccinated[new_accept] = sim.people.age[new_accept]
            self.n_doses[new_accept] = 1
            self.t_to_booster[new_accept] = self.dose_interval

        # Booster
        if booster_prob > 0:
            is_eligible_boost = (self.vaccinated) & (self.n_doses == 1) & (
                self.t_to_booster <= 0.0
            )
            self.coverage_dist.set(p=booster_prob)
            new_boost = self.coverage_dist.filter(is_eligible_boost)
            if len(new_boost):
                self.t_vaccinated[new_boost] = self.t.now('year')
                self.a_vaccinated[new_boost] = sim.people.age[new_boost]
                self.t_to_booster[new_boost] = np.inf
                self.n_doses[new_boost] += 1

        # Update acquired immunity
        vax_uids = self.vaccinated.true()
        if len(vax_uids):
            self.update_acquired_immunity(vax_uids)

        # Also update rel_sus for these individuals
        ty.rel_sus[vax_uids] = 1.0 - ty.immunity_acquired[vax_uids]

        # Debug: store immunity
        if self.debug:
            self.results.immunity.values[ti, :] = ty.immunity_acquired.values

    def update_acquired_immunity(self, uids):
        """
        For each agent, compute the current immunity level based on time since
        vaccination, using the disease's imm_* functions for e.g. peak, fixed, waning.
        """
        sim = self.sim
        ty = sim.diseases.typhoid

        vacc_time = self.t_vaccinated[uids]
        vacc_age = self.a_vaccinated[uids]

        # For each agent, get the maximum immunity
        max_i = ty.imm_peak(vacc_age)
        fixed_i = ty.imm_fixed_dur(vacc_age)
        decay_i = ty.imm_waning_time(vacc_age)

        now_yr = self.t.now('year')
        # "box_exponential(t, t0, box, decay)" => modifies from [t0..t0+box] and then exponentially decays
        new_i = np.clip(
            max_i * tyum.box_exponential(now_yr, vacc_time, fixed_i, decay_i),
            a_min=0.0,
            a_max=1.0
        )
        ty.immunity_acquired[uids] = new_i

    def check_eligibility(self):
        """
        By default, check age boundaries from self.age_pars. Return UIDs.
        """
        sim = self.sim
        min_a = self.age_pars.min_age
        max_a = self.age_pars.max_age

        return (sim.people.age >= min_a) & (sim.people.age < max_a)


#---------------------------------------------------------------------
# A "blocking" vaccine and a more general "typhoid_vaccine"
#---------------------------------------------------------------------
class blocking_vaccine(ss.Product):
    """
    Simplifies "efficacy" to directly reduce the probability of infection.
    If "leaky=False", each vaccination is all-or-nothing with probability=efficacy.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        # For each agent, reduce "susceptibility" by efficacy*immunity
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]


class typhoid_vaccine(ss.Vx):
    """
    A more specialized vaccine object for Typhoid with a "leaky" or "all-or-nothing"
    approach.

    If leaky=True, we multiply rel_sus by (1-efficacy).
    If leaky=False, with probability=efficacy, we set rel_sus to zero (fully protected),
    else no effect.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        ty = people.typhoid
        if self.pars.leaky:
            ty.rel_sus[uids] *= (1.0 - self.pars.efficacy)
        else:
            # Probability that vaccine "takes" => the rest remain unchanged
            took = np.random.binomial(1, 1.0 - self.pars.efficacy, len(uids))
            took = took.astype(bool)
            # For those for whom it "takes", set rel_sus=0
            final_uids = uids[took]
            ty.rel_sus[final_uids] = 0.0
