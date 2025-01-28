
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (eg, campaign that finds eligible people) and also products.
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
__all__ = ['BaseTest']
# Treatments applied to people
__all__ += ['AcuteTreatment', 'InfectionClearance', 'VaccinationWithWaning']
# Interventions applied to the environment or environmental transmission
__all__ += ['SheddingReduction', 'EnvironmentalCleanup', 'EnvironmentalExposureReduction',
            'EnvironmentalSeasonality', 'EnvironmentalTrapezoidalModulation']
# Interventions that are not treatments but change some of the agents properties
__all__ += ['BehavioralChange']
# Products
__all__ += ['InfectiousnessRedux', 'InfectiousnessClearance', 'BlockingVaccine',
            'TyphoidVaccine']

# -- Treatments
class AcuteTreatment(ss.Intervention):
    """Treat acute (symptomatic) subjects."""
    
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.Bernoulli(p=self.prob)
        self.treated = ss.BoolArray('treated')
        self.results = ss.ResultContainer()
    
    def initialize(self, sim):
        super().initialize(sim)
        self.results += ss.Result(name=self.name, var='n_treated', npts=sim.npts, dtype=int)
    
    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.t] = newly_treated
    
    def get_eligible(self, sim):
        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = sim.people.typhoid.ti_seek_treatment == sim.t
        return acute_uids & seeks_treatment


class InfectionClearance(ss.Intervention):
    """Clears an infected individual's Typhoid infection."""
    
    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArray('treated')
    
    def initialize(self, sim):
        super().initialize(sim)
        self.results += ss.Result(name=self.name, var='n_treated', npts=sim.npts, dtype=int)
        self.results += ss.Result(name=self.name, var='n_started_tr', npts=sim.npts, dtype=int)
    
    def apply(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if under_treatment:
            self.product.administer(sim, under_treatment)

        self.results['n_started_tr'][sim.t] = newly_treated
        self.results['n_treated'][sim.t] = all_treated

        treated = ss.UidSet(new_patients | under_treatment)
        cleared_uids = treated & sim.people.typhoid.infectiousness < 0
        if cleared_uids:
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for state in ["ti_prepatent", "ti_acute", "ti_seek_treatment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.t
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.t + 1
            sim.people.typhoid.update_results()

    def get_eligible(self, sim):
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = sim.people.infection_clearance.treated.uids
        untreated = ~sim.people.infection_clearance.treated.uids
        old_patients = infected_uids & under_treatment
        new_patients = infected_uids & untreated
        return new_patients, old_patients


# -- Diagnostics
class BaseTest(ss.Intervention):
    """Find who is a chronic typhoid carrier."""
    
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.Bernoulli(p=self.prob_t)
        self.test_dist = ss.Bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArray('tested', default=False)
        self.positive = ss.BoolArray('positive', default=False)
        self.ti_tested = ss.FloatArray('ti_tested')
        self.ti_positive = ss.FloatArray('ti_positive')
    
    def initialize(self, sim):
        super().initialize(sim)
        self.results += ss.Result(name=self.name, var='new_positive', npts=sim.npts, dtype=int)
        self.results += ss.Result(name=self.name, var='new_tested', npts=sim.npts, dtype=int)
        self.results += ss.Result(name=self.name, var='positivity', npts=sim.npts, dtype=float)
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
    
    def apply(self, sim):
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = infected_uids & tested_uids
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.t
        self.ti_positive[tested_pos_uids] = sim.t
        self.results['new_tested'][sim.t] = len(tested_uids)
        self.results['new_positive'][sim.t] = len(tested_pos_uids)
        self.results['positivity'][sim.t] = sc.safedivide(self.results['new_positive'][sim.t], self.results['new_tested'][sim.t])
    
    def check_still_positive(self, sim):
        infected_uids = ~sim.people.typhoid.infected.uids
        self.positive[infected_uids] = False
    
    def check_eligibility(self, sim):
        return sim.people.typhoid.chronic & ~self.tested.uids

    def _eligibility(self, sim):
        if callable(self.eligibility) and self.eligibility_kwargs:
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif callable(self.eligibility):
            return self.eligibility(sim)
        else:
            return self.eligibility


# -- Environmental interventions
class WashIntervention(ss.Intervention):
    """An environmental intervention that targets transmission factors."""
    
    def __init__(self, start_year=None, dur=None, efficacy=None, **kwargs):
        super().__init__(**kwargs)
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
    
    def initialize(self, sim):
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']
        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.results += ss.Result(name=self.name, var='efficacy', npts=sim.npts, dtype=float)
        self.results += ss.Result(name=self.name, var='effective_value', npts=sim.npts, dtype=float)
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
    
    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return getattr(attr, self.target_attr_path[-1])
    
    def _get_target_val_arr(self, sim, idx):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return getattr(attr, self.target_attr_path[-1])[idx]
    
    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
    
    def _set_target_val_arr(self, sim, idx, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        getattr(attr, self.target_attr_path[-1])[idx] = val
    
    def apply(self, sim):
        self.results['effective_value'][sim.t] = self.target_baseline
        if sim.year >= self.start and self.time:
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            self._set_target_val_par(sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results(sim)
            self.ti += 1
    
    def _update_results(self, sim):
        self.results['efficacy'][sim.t] = self.efficacy
        self.results['effective_value'][sim.t] = (1.0 - self.efficacy) * self.target_baseline


class SheddingReduction(WashIntervention):
    """Simulates sanitation interventions such as latrines and sewage disposal."""
    
    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = super()._get_target_baseline(sim)


class EnvironmentalExposureReduction(WashIntervention):
    """Results in a reduction in frequency of exposure due to interventions."""
    
    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = super()._get_target_baseline(sim)


class EnvironmentalTrapezoidalModulation(WashIntervention):
    """Results in a reduction of the relative exposure to the environment."""
    
    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = super()._get_target_baseline(sim)
    
    def apply(self, sim):
        self.efficacy = 0.0
        self.results['effective_value'][sim.t] = self.target_baseline
        if sim.year >= self.start and self.time:
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        self._set_target_val_par(sim, self.efficacy * self.target_baseline)
        self._update_results(sim)
    
    def _update_results(self, sim):
        self.results['efficacy'][sim.t] = self.efficacy
        self.results['effective_value'][sim.t] = self.efficacy * self.target_baseline


class EnvironmentalCleanup(WashIntervention):
    """Environmental cleanup intervention targeting CFU concentration."""
    
    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
    
    def apply(self, sim):
        if sim.year >= self.start and self.time:
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = super()._get_target_val_arr(sim, sim.t - 1)
            r_val = (1.0 - efficacy) * val
            super()._set_target_val_arr(sim, sim.t - 1, r_val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1


class BehavioralChange(WashIntervention):
    """Simulates reduction in exposure amount due to behavioral changes."""
    
    def initialize(self, sim):
        super().initialize(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
    
    def apply(self, sim):
        if sim.year >= self.start and self.time:
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = super()._get_target_baseline(sim)
            super()._set_target_val_par(sim, (1.0 - efficacy) * val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1


# Environmental modulation
class EnvironmentalSeasonality(ss.Intervention):
    """Use the mechanism of interventions to increase the number of CFUs in the environment."""
    
    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, **kwargs):
        super().__init__(**kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.end_day = None
        self.time = None
        self.ti = 0
        self.results = ss.ResultContainer()
    
    def initialize(self, sim):
        if self.start is None:
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['end'] - sim.pars['start']
        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.results += ss.Result(name=self.name, var='seasonal_cfu', npts=len(self.time), dtype=float)
    
    def apply(self, sim):
        if sim.year >= self.start and self.time:
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            val = (sim.demographics['environmentalpool'].sv.cfu_conc[sim.t - 1] *
                   sim.demographics['environmentalpool'].pars.volume)
            sim.demographics['environmentalpool'].sv.cfu_conc[sim.t - 1] = (val + seasonal_cfu) / sim.demographics['environmentalpool'].pars.volume
            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1


# -- Products
class InfectiousnessRedux(ss.Product):
    """Reduction in infectiousness applied to acute cases."""
    
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
    
    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier


class InfectiousnessClearance(ss.Product):
    """Clears infectiousness in individuals."""
    
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(clearance_rate=0.2)
        self.update_pars(pars, **kwargs)
    
    def initialize(self, sim):
        super().initialize(sim)
    
    def administer(self, sim, uids):
        clearance = sim.people.typhoid.infectiousness[uids] * (self.pars.clearance_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearance


class VaccinationWithWaning(ss.RoutineDelivery):
    """Vaccination intervention with waning immunity."""
    
    def __init__(self, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(**kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Parameters(age_pars)
        self.coverage_dist = ss.Bernoulli(p=0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArray('vaccinated')
        self.t_vaccinated = ss.FloatArray('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArray('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArray('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArray('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ResultContainer()
    
    def initialize(self, sim):
        super().initialize(sim)
        self.booster_prob *= np.ones(len(self.prob))
        if self.debug:
            self.results += ss.Result(name=self.name, var='immunity', shape=(sim.npts, sim.pars["n_agents"]), dtype=float)
    
    def age_eligibility(self, sim):
        return (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)
    
    def update_acquired_immunity(self, sim, uids):
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]
        a_vaccinated = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        module.immunity_acquired[uids] = np.clip(max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay), a_min=0.0, a_max=1.0)
    
    def apply(self, sim):
        vaccinated_uids = self.vaccinated.uids
        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt
            ti = sc.findinds(self.timepoints, sim.t)[0]
            prob = self.prob[ti]
            is_eligible = self.check_eligibility(sim)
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
                is_eligible_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                self.t_vaccinated[new_booster_uids] = sim.year
                self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf
                self.n_doses[new_booster_uids] += 1

            vaccinated_uids = self.vaccinated.uids
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            self.results["immunity"][ti, :] = sim.diseases.typhoid.immunity_acquired[:]


class BlockingVaccine(ss.Product):
    """An Acquisition Blocking vaccine."""
    
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
    
    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]


class TyphoidVaccine(ss.Vaccine):
    """Create a vaccine product affecting the probability of infection."""
    
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
    
    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
