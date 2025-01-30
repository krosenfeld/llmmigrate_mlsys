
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
__all__  = ['BaseTest']
# Treatments applied to people
__all__ += ['AcuteTreatment', 'InfectionClearance', 'VaccinationWithWaning']
# Interventions applied to the environment or environmental transmission
__all__ += ['SheddingReduction', 'EnvironmentalCleanup', 'EnvironmentalExposureReduction',
            'EnvironmentalSeasonality', 'EnvironmentalTrapezoidalModulation']
# Interventions that are not treatments but change some of the agents' properties
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
            'TyphoidVaccine']


# -- Treatments
class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This uses the "InfectiousnessRedux" product, reducing an agent's infectiousness level.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.distributions.Bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results = ss.ndict()
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.results[self.name] = {
            'n_treated': ss.Result('n_treated', sim.npts, dtype=int)
        }
        self.initialized = True
    
    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results[self.name]['n_treated'][sim.ti] = newly_treated
    
    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep, including new and ongoing cases.
        """
        # TODO: incorporate self.eligibility criteria
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = sim.people.typhoid.ti_seek_trtmnt == sim.ti
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection across all stages.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.results[self.name] = {
            'n_treated': ss.Result('n_treated', sim.npts, dtype=int),
            'n_started_tr': ss.Result('n_started_tr', sim.npts, dtype=int)
        }
        self.initialized = True
    
    def apply(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim.people, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim.people, under_treatment)

        self.results[self.name]['n_started_tr'][sim.ti] = newly_treated
        self.results[self.name]['n_treated'][sim.ti] = all_treated

        treated = new_patients.cat(under_treatment)
        cleared_uids = treated.intersect(sim.people.typhoid.infectiousness < 0)
        if cleared_uids:
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", 
                          "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1
            sim.people.typhoid.update_results()
    
    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep, including new and ongoing cases.
        """
        # TODO: incorporate self.eligibility criteria
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = self.treated.uids
        untreated = ~self.treated
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class BaseTest(ss.Intervention):
    """
    Diagnostic test for chronic typhoid carriers.

    Args:
         prob_t             (float): Probability of eligible people being tested.
         prob_tp            (float): Probability of a true positive result.
         eligibility        (callable or array): Eligibility criteria.
         eligibility_kwargs (dict): Additional arguments for eligibility callable.
         kwargs             (dict): Additional arguments for Intervention.
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.distributions.Bernoulli(p=self.prob_t)
        self.test_dist = ss.distributions.Bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.results[self.name] = {
            'new_positive': ss.Result('new_positive', sim.npts, dtype=int),
            'new_tested': ss.Result('new_tested', sim.npts, dtype=int),
            'positivity': ss.Result('positivity', sim.npts, dtype=float)
        }
        self.eligibility = self.eligibility or self.check_eligibility
        self.initialized = True
    
    def apply(self, sim):
        self.check_still_positive(sim)
        eligible_uids = self._determine_eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = infected_uids.intersect(tested_uids)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti
        self.results[self.name]['new_tested'][sim.ti] = len(tested_uids)
        self.results[self.name]['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results[self.name]['positivity'][sim.ti] = sc.safe_divide(
            self.results[self.name]['new_positive'][sim.ti],
            self.results[self.name]['new_tested'][sim.ti]
        )
        return tested_uids
    
    def check_still_positive(self, sim):
        """
        Reset positive status if no longer infected.
        """
        non_infected_uids = ~sim.people.typhoid.infected
        self.positive[non_infected_uids] = False
    
    def check_eligibility(self, sim):
        """Default eligibility: chronic carriers not yet tested."""
        chronic_uids = sim.people.typhoid.chronic & ~self.tested
        return chronic_uids.uids
    
    def _determine_eligibility(self, sim):
        if callable(self.eligibility):
            return self.eligibility(sim, **(self.eligibility_kwargs or {}))
        elif isinstance(self.eligibility, ss.UidSet):
            return self.eligibility
        else:
            return self.eligibility


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    Environmental intervention targeting factors in transmission.

    Parameters can impact:
     - Shedding into the environment.
     - CFU dose in the environment.
     - Frequency of exposures.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.start = self.start or sim.pars['start']
        self.dur = self.dur or (sim.pars['end'] - sim.pars['start'])
        self.time = sc.arange(0, self.dur, sim.dt)
        self.results[self.name] = {
            'efficacy': ss.Result('efficacy', sim.npts, dtype=float),
            'effective_value': ss.Result('effective_value', sim.npts, dtype=float)
        }
        if not self.efficacy_pattern:
            raise ValueError('Efficacy pattern must be specified')
        if isinstance(self.efficacy_pattern, (int, float)):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        self.initialized = True
    
    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)
    
    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
    
    def apply(self, sim):
        self.results[self.name]['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_val = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_val)
            self._update_results(sim)
            self.ti += 1
    
    def _update_results(self, sim):
        self.results[self.name]['efficacy'][sim.ti] = self.efficacy
        self.results[self.name]['effective_value'][sim.ti] = (1.0 - self.efficacy) * self.target_baseline


class SheddingReduction(WASH):
    """
    Simulates sanitation interventions reducing daily shedding amounts.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True
    
    def apply(self, sim):
        super().apply(sim)


class EnvironmentalExposureReduction(WASH):
    """
    Reduces frequency of environmental exposure due to interventions like dietary changes.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True
    
    def apply(self, sim):
        super().apply(sim)


class EnvironmentalTrapezoidalModulation(WASH):
    """
    Modulates relative exposure to the environment based on a trapezoidal pattern.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True
    
    def apply(self, sim):
        super().apply(sim)
        self.efficacy = 0.0
        self.results[self.name]['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            effective_val = self.efficacy * self.target_baseline
            self._set_target_val_par(sim, effective_val)
            self._update_results(sim)
            self.ti += 1


class EnvironmentalCleanup(WASH):
    """
    Cleans up the environment by reducing CFU concentration.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.initialized = True
    
    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            current_val = self._get_target_baseline(sim)[sim.ti-1]
            reduced_val = (1.0 - efficacy) * current_val
            self._set_target_val_par(sim, reduced_val)
            self.results[self.name]['efficacy'][self.ti] = efficacy
            self.ti += 1


class BehavioralChange(WASH):
    """
    Simulates behavioral changes reducing exposure amounts, such as handwashing.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        self.initialized = True
    
    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            effective_val = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, effective_val)
            self.results[self.name]['efficacy'][self.ti] = efficacy
            self.ti += 1


# Environmental modulation
class EnvironmentalSeasonality(ss.Intervention):
    """
    Modulates environmental CFUs based on seasonal patterns.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.time = None
        self.ti = 0
        self.results = ss.ndict()
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.start = self.start or sim.pars['start']
        self.dur = self.dur or (sim.pars['end'] - sim.pars['start'])
        self.time = sc.arange(0, self.dur, sim.dt)
        self.results[self.name] = {
            'seasonal_cfu': ss.Result('seasonal_cfu', sim.npts, dtype=float)
        }
        self.initialized = True
    
    def apply(self, sim):
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            env_pool = sim.demographics.environmentalpool
            current_cfu = env_pool.sv.cfu_conc[sim.ti-1] * env_pool.pars.volume
            env_pool.sv.cfu_conc[sim.ti-1] = (current_cfu + seasonal_cfu) / env_pool.pars.volume
            self.results[self.name]['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1


# -- Products
class InfectiousnessRedux(ss.Product):
    """
    Reduces infectiousness when administered to acute cases.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.pars = sc.mergedicts({'multiplier': 0.5}, pars)
    
    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier


class InfectiousnessClearance(ss.Product):
    """
    Continually reduces infectiousness over time.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.pars = sc.mergedicts({'clearance_rate': 0.2}, pars)
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
    
    def administer(self, sim, uids):
        clearance = sim.people.typhoid.infectiousness[uids] * (self.pars.clearance_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearance


class VaccinationWithWaning(ss.RoutineDelivery):
    """
    Handles vaccination with waning immunity.

    Args:
         prob           (float/arr): Probability of eligible population getting vaccinated.
         annual_prob    (bool)     : Whether prob is annual or per-timestep probability.
         booster_prob   (float)    : Probability of receiving a booster dose.
         dose_interval  (float)    : Years between first dose and booster.
         age_pars       (dict)     : Age range for eligibility.
         label          (str)      : Strategy name.
         kwargs         (dict)     : Additional arguments for RoutineDelivery.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars or {})
        self.coverage_dist = ss.distributions.Bernoulli(p=0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
    
    def init_pre(self, sim):
        super().init_pre(sim)
        self.booster_prob = np.full_like(self.prob, self.booster_prob, dtype=float)
        if self.debug:
            self.results[self.name] = {
                'immunity': ss.Result('immunity', (sim.npts, sim.n_agents), dtype=float)
            }
        self.initialized = True
    
    def age_eligibility(self, sim):
        eligible = (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
        return eligible
    
    def update_acquired_immunity(self, sim, uids):
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        immunity = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay),
            a_min=0.0,
            a_max=1.0
        )
        module.immunity_acquired[uids] = immunity
    
    def apply(self, sim):
        if sim.year < self.start_year or sim.year > self.end_year:
            return

        self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt
        ti = self.ti.index(sim.ti)
        prob = self.prob[ti]
        is_eligible = self.eligibility(sim)
        is_eligible_not_vax = is_eligible & ~self.vaccinated
        self.coverage_dist.set(p=prob)
        new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
        if new_accept_uids:
            self.vaccinated[new_accept_uids] = True
            self.t_vaccinated[new_accept_uids] = sim.year
            self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
            self.n_doses[new_accept_uids] = 1
            self.t_to_booster[new_accept_uids] = self.dose_interval
        
        booster_prob = self.booster_prob[ti]
        if booster_prob > 0.0:
            is_eligible_booster = (
                self.vaccinated &
                (self.n_doses == 1) &
                (self.t_to_booster <= 0.0)
            )
            self.coverage_dist.set(p=booster_prob)
            new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
            if new_booster_uids:
                self.t_vaccinated[new_booster_uids] = sim.year
                self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf
                self.n_doses[new_booster_uids] += 1

        vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            self.results[self.name]['immunity'][ti, :] = sim.diseases.typhoid.immunity_acquired[:]


class BlockingVaccine(ss.Product):
    """
    Acquisition Blocking vaccine modifying susceptibility.

    Reduces susceptibility based on vaccine efficacy and acquired immunity.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.pars = sc.mergedicts({'efficacy': 1.0}, pars)
    
    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]


class TyphoidVaccine(ss.Vx):
    """
    Vaccine product affecting infection probability.

    Args:
        efficacy (float): Vaccine efficacy (0 <= efficacy <= 1).
        leaky (bool): If True, reduces susceptibility multiplicatively; otherwise, provides all-or-nothing protection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.pars = sc.mergedicts({
            'efficacy': 0.9,
            'leaky': True
        }, pars)
    
    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            protection = np.random.binomial(1, 1 - self.pars.efficacy, size=len(uids))
            people.typhoid.rel_sus[uids] *= protection
