"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., a campaign that finds eligible people) and also products.
"""
import numpy as np
import sciris as sc
import starsim as ss

# Local imports from the typhoid package (not part of the core starsim library)
# Preserving references for functionality, but these modules must be available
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
    # Interventions applied to the environment or environmental transmission
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
    # Interventions that change agents' properties
    'behavioral_change',
    # Products
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine',
]


# =============================================================================
# Treatments
# =============================================================================
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects, typically reducing or blocking their
    infectiousness (shedding).

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction in the agent's shedding during the
    acute stage of infection.

    Mechanics of this treatment:
    1. Find new candidates: acute agents who become eligible for treatment today.
    2. Use probability coverage_dist to determine which candidates accept treatment.
    3. Administer product (if accepted).
    4. Track how many receive treatment.

    The decision to end treatment is governed by whether an agent leaves the
    acute stage; at that point, the agent is no longer considered relevant for
    this acute treatment.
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
        self.results += ss.Result(
            name=self.name, label='n_treated', shape=sim.npts, dtype=int,
        )  # Count how many received treatment on each step
        return

    def apply(self, sim):
        # Identify newly eligible individuals
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)

        # Administer the product
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        # Store results
        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. By default, these are
        individuals in the acute stage who have a scheduled time for seeking
        treatment that matches the current time index.

        If a custom eligibility function was provided, use that instead.
        """
        if self.eligibility is not None and callable(self.eligibility):
            return self.eligibility(sim)

        # Otherwise, by default, treat agents who are acute and whose
        # ti_seek_trtmnt matches this timestep
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection (all stages). This is
    expected to use the "infectiousness_clearence" product, promoting the
    removal of pathogens from infected individuals.

    Mechanics of this intervention:
    1. Identify infected individuals not yet on this treatment,
       and those already on treatment.
    2. Administer the product to both new and continuing patients.
    3. If an individual's infectiousness is driven below 0, reset them to
       the recovered state.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Store how many individuals are under treatment, and how many newly started
        self.results += ss.Result(self.name, 'n_treated',       sim.npts, dtype=int, label="Under treatment")
        self.results += ss.Result(self.name, 'n_started_tr',    sim.npts, dtype=int, label="Newly started treatment")
        return

    def apply(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)

        # Administer product
        if len(new_patients):
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        # Track how many started
        newly_treated = len(new_patients)
        all_treated   = newly_treated + len(under_treatment)
        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti]    = all_treated

        # Check for anyone who is now cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect(
            (sim.people.typhoid.infectiousness < 0).uids
        )
        if len(cleared_uids):
            # Reset states
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for tstate in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[tstate][cleared_uids] = np.nan

            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1

            # Update any counters
            sim.people.typhoid.update_results()
        return

    def get_eligible(self, sim):
        """
        Get infected individuals not on this treatment, plus those already under
        treatment (to continue).
        """
        if self.eligibility is not None and callable(self.eligibility):
            # If a custom function was provided, delegate
            return self.eligibility(sim)

        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# =============================================================================
# Diagnostics
# =============================================================================
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier and test them.

    Args:
        prob_t (float): Probability that an eligible agent is tested
        prob_tp (float): Probability that a tested infected agent receives a positive diagnosis (true positive rate)
        eligibility (callable or uids): By default, test newly discovered chronic carriers
        eligibility_kwargs (dict): Additional parameters if the eligibility is a function
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs

        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist     = ss.bernoulli(p=self.prob_tp)

        self.tested    = ss.BoolArr('tested', default=False)
        self.positive  = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Create some results
        self.results += ss.Result(self.name, 'new_positive', shape=sim.npts, dtype=int,   label="New Positive")
        self.results += ss.Result(self.name, 'new_tested',   shape=sim.npts, dtype=int,   label="New Tested")
        self.results += ss.Result(self.name, 'positivity',   shape=sim.npts, dtype=float, label="Positivity")
        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        return

    def apply(self, sim):
        # Remove positivity from those no longer infected
        self.check_still_positive(sim)

        # Filter who is eligible
        eligible_uids = self._eligibility(sim)

        # Decide who is tested
        self.coverage_dist.set(p=self.prob_t)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Among those tested, see who is actually positive
        infected_uids = sim.people.typhoid.infected.uids
        real_pos_uids = tested_uids.intersect(infected_uids)
        self.test_dist.set(p=self.prob_tp)
        tested_pos_uids = self.test_dist.filter(real_pos_uids)

        # Update states
        self.tested[tested_uids]    = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids]    = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        # Update results
        new_tested    = len(tested_uids)
        new_positive  = len(tested_pos_uids)
        self.results['new_tested'][sim.ti]   = new_tested
        self.results['new_positive'][sim.ti] = new_positive
        self.results['positivity'][sim.ti]   = sc.safedivide(new_positive, new_tested)
        return tested_uids

    def check_still_positive(self, sim):
        """
        If they're no longer infected, they can't be test-positive anymore.
        """
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def default_eligibility(self, sim):
        """
        Default eligibility: test chronic carriers who haven't been tested yet.
        """
        chronic_uids = sim.people.typhoid.chronic.uids
        chronic_not_tested = chronic_uids[~self.tested[chronic_uids]]
        return chronic_not_tested

    def _eligibility(self, sim):
        """
        If an eligibility function was provided, use that; otherwise the default.
        If the eligibility is an array of UIDs, return them directly.
        """
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        elif isinstance(self.eligibility, ss.uids):
            return self.eligibility
        else:
            return sc.promotetoarray(self.eligibility)


# =============================================================================
# Environmental interventions
# =============================================================================
class WASH(ss.Intervention):
    """
    Environmental or behavioral-based intervention template.

    Typically used to reduce or modify transmission factors such as shedding,
    exposure frequency, or contamination in the environment.

    Args:
        start_year (float): When the intervention begins
        dur (float): Duration over which the intervention is applied
        efficacy (float or Pattern): The effectiveness or temporal pattern thereof
    """
    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy  # (temporal) pattern of efficacy
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)

        # If none provided, use the sim time as default
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = (sim.pars.stop - sim.pars.start)

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'efficacy',        shape=sim.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value', shape=sim.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or temporal pattern specified for WASH-based intervention.')
        if sc.isnumber(self.efficacy_pattern):
            # Convert to pattern
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self, sim):
        """
        Convenience function to get the baseline (pre-intervention) value
        of the target attribute to be modified.
        """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val

    def _get_attr(self, sim):
        """
        Convenience function to walk the attribute path and return the final object
        so that we can set the final attribute's value if needed.
        """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return attr

    def _set_value(self, sim, key, val):
        """
        Assigns val to the attribute key at the final step of the attribute path.
        """
        obj = self._get_attr(sim)
        setattr(obj, key, val)
        return

    def apply(self, sim):
        """
        Actual application of the intervention, i.e. set or multiply the
        targeted attribute by an efficacy factor, as the sim time steps forward.
        """
        # By default, do nothing if not in the time window
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.t.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_val = (1.0 - self.efficacy) * self.target_baseline
            self._set_value(sim, self.target_attr_path[-1], effective_val)
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = effective_val
            self.ti += 1
        return


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions (e.g., latrines, sewage disposal).
    The targeted parameter is the "shedding_rate."
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces frequency of exposure due to changes in environment or behavior
    (dietary changes, health inspections, etc.). The targeted parameter is
    the "exposure2env_rate.lam".
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Modulates (usually reduces) relative environmental transmission via a trapezoidal
    pattern, e.g., based on a rainy season pattern, seasonal flooding, etc.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        self.results['effective_value'][sim.ti] = self.target_baseline
        self.efficacy = 0.0
        if sim.t.year >= self.start and len(self.time):
            time_days = sim.t.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            effective_val = self.efficacy * self.target_baseline
            self._set_value(sim, self.target_attr_path[-1], effective_val)
            self.results['efficacy'][sim.ti] = self.efficacy
            self.results['effective_value'][sim.ti] = effective_val
            self.time = self.time[1:]
            self.ti += 1


class environmental_cleanup(WASH):
    """
    Reduces the CFU concentration in the environment. The environment must
    store the cfu_conc array or timeseries. On each step, we multiply
    cfu_conc by (1 - efficacy).
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def apply(self, sim):
        if sim.t.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]

            # We assume the environment's cfu_conc is an array, one entry per time index
            idx = sim.ti - 1
            attr = self._get_attr(sim)
            val = attr.cfu_conc[idx]
            new_val = (1.0 - efficacy) * val
            attr.cfu_conc[idx] = new_val
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1


class behavioral_change(WASH):
    """
    Simulates a reduction in dose or exposure due to behavior (e.g., washing
    vegetables, improved hygiene). Typically, set by adjusting rel_sus.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        if sim.t.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - efficacy) * self.target_baseline
            self._set_value(sim, self.target_attr_path[-1], new_val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1


class environmental_seasonality(ss.Intervention):
    """
    Add a time-varying quantity of CFUs into the environment, e.g. from
    seasonal flooding or rainfall.

    Args:
        start_year (float): when it starts
        dur       (float): how long it continues
        seasonal_pattern (Pattern): a function returning how many CFUs to add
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
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = (sim.pars.stop - sim.pars.start)

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'seasonal_cfu', shape=len(self.time), dtype=float, label="Seasonal CFUs")
        return

    def apply(self, sim):
        if sim.t.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            envpool = sim.demographics['environmentalpool']
            idx = sim.ti - 1

            # Update cfu_conc in environment
            old_val = envpool.sv.cfu_conc[idx] * envpool.pars.volume
            envpool.sv.cfu_conc[idx] = (old_val + seasonal_cfu)/envpool.pars.volume

            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1


# =============================================================================
# Products
# =============================================================================
class infectiousness_redux(ss.Product):
    """
    Reduces infectiousness by multiplying an agent's typhoid.infectiousness
    by a certain factor.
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
    Gradually clears infection by removing pathogens from the agent
    at each timestep. If an agent's infectiousness goes below zero,
    it is considered effectively cleared.
    """
    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction cleared per day
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def administer(self, sim, uids):
        # fraction cleared = clearence_rate/day2year * dt
        fraction = (self.pars.clearence_rate / day2year) * sim.dt
        clearence = sim.people.typhoid.infectiousness[uids] * fraction
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A routine delivery vaccination intervention that includes a booster dose
    and immunity waning. After vaccination, the agent's acquired immunity is updated
    based on a function that includes a peak, a fixed plateau, and an exponential decay.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        """
        Args:
            booster_prob (float): Probability of receiving a booster (conditional on having received first dose)
            dose_interval (float): Interval (in years) between first dose and booster
            age_pars (dict): E.g. min_age, max_age
            prob (float/array): Probability of vaccination on each year in "years" or between start_year/end_year
            annual_prob (bool): Whether prob is annual or per-timestep
        """
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0.0)
        self.eligibility = self.age_eligibility

        self.vaccinated    = ss.BoolArr('vaccinated')
        self.t_vaccinated  = ss.FloatArr('t_vaccinated',  default=np.nan)
        self.a_vaccinated  = ss.FloatArr('a_vaccinated',  default=np.nan)
        self.t_to_booster  = ss.FloatArr('t_to_booster',  default=np.nan)
        self.n_doses       = ss.FloatArr('n_doses',       default=0)
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.debug:
            self.results += ss.Result(self.name, 'immunity', shape=(sim.t.npts, sim.pars.n_agents), dtype=float)
        return

    def age_eligibility(self, sim):
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', 999)
        is_eligible = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_eligible

    def apply(self, sim):
        vaccinated_now = self.vaccinated.uids  # track
        if sim.t.year >= self.start_year and sim.t.year <= self.end_year:
            # Decrement booster counters
            self.t_to_booster[self.t_to_booster > 0] -= sim.t.dt
            ti = sc.findinds(self.timepoints, sim.ti)[0]

            # Probability coverage for first dose
            p_coverage = self.prob[ti]
            is_eligible_age = self.check_eligibility(sim)
            is_eligible_not_vax = is_eligible_age & ~self.vaccinated
            self.coverage_dist.set(p=p_coverage)
            new_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_uids):
                self.vaccinated[new_uids]    = True
                self.n_doses[new_uids]       = 1
                self.t_vaccinated[new_uids]  = sim.t.year
                self.a_vaccinated[new_uids]  = sim.people.age[new_uids]
                self.t_to_booster[new_uids]  = self.dose_interval

            # Probability coverage for booster
            booster_prob = self.booster_prob[ti]
            if booster_prob > 0:
                is_eligible_booster = self.vaccinated & (self.n_doses == 1) & (self.t_to_booster <= 0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                if len(new_booster_uids):
                    self.n_doses[new_booster_uids] += 1
                    self.t_vaccinated[new_booster_uids] = sim.t.year
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.t_to_booster[new_booster_uids] = np.inf

            vaccinated_now = self.vaccinated.uids

        # Update immunity
        self.update_acquired_immunity(sim, vaccinated_now)
        # Convert from immunity to rel_sus
        sim.diseases.typhoid.rel_sus[vaccinated_now] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_now]

        # If debugging, store the immunity array
        if self.debug:
            sim_disease = sim.diseases.typhoid
            ti2 = sim.ti
            self.results['immunity'][ti2, :] = sim_disease.immunity_acquired[:]
        return self.vaccinated.uids

    def update_acquired_immunity(self, sim, uids):
        """
        After vaccination, an agent's acquired immunity is updated by a function of age
        and time since vaccination. In this example:
            max_immunity = imm_peak(age)
            fixed_immunity = imm_fixed_dur(age)
            decay ~ imm_waning_time(age)

        The function in `tyum.box_exponential` gives a piecewise function:
            0...peak...plateau...decay
        """
        module = sim.diseases.typhoid
        tvest = self.t_vaccinated[uids]
        avest = self.a_vaccinated[uids]

        max_immunity    = module.imm_peak(avest)
        fixed_immunity  = module.imm_fixed_dur(avest)
        decay           = module.imm_waning_time(avest)

        t_now = sim.t.year
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(t_now, tvest, fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )
        return


class blocking_vaccine(ss.Product):
    """
    A "leaky" or "all-or-nothing" vaccine that modifies susceptibility (rel_sus).

    If leaky=True, each exposure is multiplied by (1-efficacy).
    If leaky=False, there's a probability=efficacy that the vaccine confers full
    protection (susceptibility=0).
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
            # Probability that the vaccine is fully protective
            # -> if it "takes," set rel_sus=0
            # Possibly: partial protection if it fails
            full_protect = np.random.binomial(n=1, p=self.pars.efficacy, size=len(uids))
            sus_update   = 1.0 - full_protect
            people.typhoid.rel_sus[uids] *= sus_update
        return


class typhoid_vaccine(ss.Product):
    """
    Generic typhoid vaccine that modifies susceptibility. For simplicity,
    implemented similarly to a blocking vaccine, but with optional usage of
    leaky or all-or-nothing approaches.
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
            # Probability that the vaccine is fully protective
            full_protect = np.random.binomial(n=1, p=self.pars.efficacy, size=len(uids))
            sus_update   = 1.0 - full_protect
            people.typhoid.rel_sus[uids] *= sus_update
        return