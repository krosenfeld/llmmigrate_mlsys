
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

    This intervention uses the "infectiousness_redux" product to effectively reduce or block shedding
    by decreasing an agent's infectiousness level.

    **Mechanics:**
    1. Identify candidate agents: acute, untreated, and seeking treatment today.
    2. Determine who accepts treatment based on probability.
    3. Administer treatment to selected candidates.
    4. Record the number of treatments administered.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated', default=False)
        self.results = ss.Results(module=self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, scale=True, label='Number Treated Today')
        )
        self.initialized = True
        return

    def apply(self, sim):
        """Apply treatment to eligible acute agents."""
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
        Identify eligible agents for treatment:
        - Must be in the acute stage.
        - Must seek treatment today.
        """
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.ti
        seeks_treatment = seeks_treatment.uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection across all stages:
    prepatent, acute, subclinical, chronic.

    This intervention uses the "infectiousness_clearence" product to reduce or block shedding
    by decreasing an agent's infectiousness level at each timestep.
    
    **Mechanics:**
    1. Identify candidate agents: currently infected and either new or under treatment.
    2. Administer treatment to both new and existing candidates.
    3. Reset infectiousness and infected states if cleared.
    4. Record the number of treatments administered and started.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated', default=False)
        self.results = ss.Results(module=self.name)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('n_treated', dtype=int, scale=True, label='Total Treated Today'),
            ss.Result('n_started_tr', dtype=int, scale=True, label='New Treatments Started Today')
        )
        self.initialized = True
        return

    def apply(self, sim):
        """Apply clearence treatment to eligible infected agents."""
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Reset infectiousness and infected states if cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect(sim.people.typhoid.infectiousness < 0)
        if cleared_uids:
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical",
                          "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Identify eligible agents for clearence treatment:
        - Must be currently infected.
        - Either newly infected or already under treatment.
        """
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = sim.people.infection_clearence.treated.uids
        untreated = ~sim.people.infection_clearence.treated
        untreated = untreated.uids
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    Diagnostic test for identifying chronic Typhoid carriers.

    **Parameters:**
        prob_t (float/array): Probability of eligible individuals being tested.
        prob_tp (float/array): Probability that a tested infected individual tests positive (true positive rate).
        eligibility (array/callable): Indices or a callable that returns eligible indices for testing.
        eligibility_kwargs (dict): Additional keyword arguments for the eligibility callable.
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
        self.ti_tested = ss.FloatArr('ti_tested', default=np.nan)
        self.ti_positive = ss.FloatArr('ti_positive', default=np.nan)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results.define_results(
            ss.Result('new_positive', dtype=int, scale=True, label='New Positive Tests Today'),
            ss.Result('new_tested', dtype=int, scale=True, label='New Tests Administered Today'),
            ss.Result('positivity', dtype=float, scale=False, label='Test Positivity Rate')
        )
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def apply(self, sim):
        """Conduct diagnostic testing on eligible individuals."""
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = tested_uids.intersect(infected_uids)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti
        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(len(tested_pos_uids), len(tested_uids))
        return tested_uids

    def check_still_positive(self, sim):
        """Reset positive tests for individuals no longer infected."""
        cleared_uids = ~sim.people.typhoid.infected.uids
        self.positive[cleared_uids] = False
        return

    def check_eligibility(self, sim):
        """Default eligibility: chronic infected individuals not yet tested."""
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
        """Determine eligibility based on provided eligibility criteria."""
        if callable(self.eligibility):
            if self.eligibility_kwargs:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            return self.eligibility
    


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    Environmental intervention targeting factors in transmission such as shedding rate,
    CFU dose, and exposure frequency.

    **Parameters:**
        start_year (float): Year to start the intervention.
        dur (float): Duration of the intervention in years.
        efficacy (callable/array/float): Temporal pattern of efficacy over the intervention period.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # Temporal pattern of efficacy
        self.efficacy = 0.0                # Current efficacy value
        self.end = None
        self.time = None
        self.ti = 0  # Time index relative to the start of the intervention
        self.target_baseline = None  # Baseline value of the targeted transmission factor
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        """Initialize intervention parameters before the simulation starts."""
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.dur

        # Define the time vector for the efficacy pattern
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results.define_results(
            ss.Result('efficacy', dtype=float, scale=False, label='Intervention Efficacy'),
            ss.Result('effective_value', dtype=float, scale=False, label='Effective Transmission Factor')
        )

        if self.efficacy_pattern is None:
            raise ValueError('Efficacy pattern must be specified for WASH intervention.')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        return

    def _get_target_baseline(self, sim):
        """Retrieve the baseline value of the targeted transmission factor."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val

    def _get_target_val_arr(self, sim, idx):
        """Retrieve target value from an array attribute."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)[idx]
        return val

    def _set_target_val_par(self, sim, val):
        """Set target value for the transmission factor."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    def _set_target_val_arr(self, sim, idx, val):
        """Set target value in an array attribute."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        getattr(attr, target_attr)[idx] = val
        return

    def apply(self, sim):
        """Apply the intervention's efficacy to the targeted transmission factor."""
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_effective_val = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_val_par(sim, new_effective_val)
            self._update_results(sim)
            self.ti += 1
        return

    def _update_results(self, sim):
        """Update the recorded results based on the latest efficacy."""
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = (1.0 - self.efficacy) * self.target_baseline
        return


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        """Initialize shedding reduction parameters."""
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        """Apply shedding reduction efficacy."""
        super().apply(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the frequency of exposure to the environment due to interventions like dietary changes,
    crop irrigation, and health inspections of food vendors.
    Efficacy for this intervention is a multiplier on the number of exposures.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        """Initialize environmental exposure reduction parameters."""
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        """Apply environmental exposure reduction efficacy."""
        super().apply(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Modulates the relative exposure to the environment using a trapezoidal efficacy pattern
    due to interventions such as crop irrigation and health inspections of food vendors.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        """Initialize environmental trapezoidal modulation parameters."""
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        """Apply trapezoidal modulation efficacy."""
        self.efficacy = 0.0
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            current_val = self._get_target_val_arr(sim, sim.ti - 1)
            new_val = efficacy * current_val
            self._set_target_val_arr(sim, sim.ti - 1, new_val)
            self.results['efficacy'][sim.ti] = efficacy
            self.ti += 1
        return

    def _update_results(self, sim):
        """Update the recorded results based on the latest efficacy."""
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = self.efficacy * self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    Simulates environmental cleanup interventions that reduce the concentration of CFUs in the environment.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        """Initialize environmental cleanup parameters."""
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        """Apply environmental cleanup efficacy."""
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            current_cfu = sim.demographics.environmentalpool.sv.cfu_conc[sim.ti - 1]
            # Apply efficacy as a reduction factor to CFUs
            simulated_cfu = (1.0 - efficacy) * current_cfu
            sim.demographics.environmentalpool.sv.cfu_conc[sim.ti - 1] = simulated_cfu
            self.results['effective_value'][sim.ti] = simulated_cfu
            self.results['efficacy'][sim.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates behavioral changes that reduce the dose received by individuals, such as washing vegetables or handwashing.
    Efficacy for this intervention is a multiplier on the dose.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        """Initialize behavioral change parameters."""
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        """Apply behavioral change efficacy."""
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_rel_sus = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, new_rel_sus)
            self.results['efficacy'][sim.ti] = efficacy
            self.results['effective_value'][sim.ti] = new_rel_sus
            self.ti += 1
        return


# Environmental modulation
class environmental_seasonality(ss.Intervention):
    """
    Seasonal modulation of CFUs in the environment due to factors like crop irrigation and health inspections.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern  # Temporal pattern of seasonal CFUs
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = ss.Results(module=self.name)
        return

    def init_pre(self, sim):
        """Initialize environmental seasonality parameters."""
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.dur

        # Define the time vector for the seasonal pattern
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results.define_results(
            ss.Result('seasonal_cfu', dtype=float, scale=False, label='Seasonal CFUs Added Today')
        )
        self.initialized = True
        return

    def apply(self, sim):
        """Apply seasonal CFU additions to the environment."""
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            environmental_pool = sim.demographics.environmentalpool
            environmental_pool.sv.cfu_conc[sim.ti - 1] += seasonal_cfu / environmental_pool.pars.volume
            self.results['seasonal_cfu'][sim.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Product to reduce infectiousness based on treatment.

    **Parameters:**
        multiplier (float): Factor by which to multiply infectiousness (0 <= multiplier <= 1).
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply infectiousness reduction to specified individuals.

        Args:
            people (People): The people object from the simulation.
            uids (uids): Indices of individuals to treat.
        """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Product to clear infectiousness over time based on treatment.

    **Parameters:**
        clearence_rate (float): Fraction of infectiousness CFUs cleared per day.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        """Initialize clearence product."""
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        """
        Apply infectiousness clearence to specified individuals.

        Args:
            sim (Sim): The simulation object.
            uids (uids): Indices of individuals to treat.
        """
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.pars.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class blocking_vaccine(ss.Product):
    """
    Acquisition blocking vaccine that modifies susceptibility levels.

    **Parameters:**
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): If True, efficacy acts as a continuous multiplier. If False, efficacy represents the probability of complete protection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Administer the blocking vaccine to specified individuals.

        Args:
            people (People): The people object from the simulation.
            uids (uids): Indices of individuals to vaccinate.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            protection = ss.bernoulli(p=1 - self.pars.efficacy).rvs(uids)
            people.typhoid.rel_sus[uids] *= protection
        return


class typhoid_vaccine(ss.Vx):
    """
    Typhoid vaccine intervention affecting infection probability.

    **Parameters:**
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1).
        leaky (bool): If True, the vaccine reduces susceptibility multiplicatively. If False, it provides complete protection with a certain probability.
    """

    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Administer the typhoid vaccine to specified individuals.

        Args:
            people (People): The people object from the simulation.
            uids (uids): Indices of individuals to vaccinate.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            protection = ss.bernoulli(p=1 - self.pars.efficacy).rvs(uids)
            people.typhoid.rel_sus[uids] *= protection
        return
