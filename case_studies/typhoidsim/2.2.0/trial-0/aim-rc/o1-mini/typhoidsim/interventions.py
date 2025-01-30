
"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the interventions (e.g., campaigns that find eligible people) and also products.
"""
import numpy as np

import sciris as sc
import starsim as ss
import typhoidsim

from .patterns import Pattern
from .defaults import day2year, days_per_year
from . import utils_math as tyum


# Define exported classes
__all__ = [
    'BaseTest',
    'AcuteTreatment',
    'InfectionClearance',
    'VaccinationWithWaning',
    'SheddingReduction',
    'EnvironmentalCleanup',
    'EnvironmentalExposureReduction',
    'EnvironmentalSeasonality',
    'EnvironmentalTrapezoidalModulation',
    'BehavioralChange',
    'InfectiousnessRedux',
    'InfectiousnessClearance',
    'BlockingVaccine',
    'TyphoidVaccine',
]


# -- Treatments

class AcuteTreatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This intervention uses the "infectiousness_redux" product, which results in an
    effective reduction or blocking in shedding by reducing an agent's infectiousness level.
    """
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        self.results += ss.Result('n_treated', dtype=int, scale=True, label='Number Treated')
        self.results += ss.Result('n_started_tr', dtype=int, scale=True, label='Number Started Treatment')
        self.initialized = True
        return

    def step(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.t.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep. This includes new patients
        and persists old patients under treatment.
        """
        acute_uids = sim.people.typhoid.acute.uids
        current_year = sim.t.now('year')
        seeks_treatment_condition = (sim.people.typhoid.ti_seek_trtmnt == current_year)
        seeks_treatment_uids = sim.people.typhoid.ti_seek_trtmnt[seeks_treatment_condition].uids
        new_candidates = acute_uids.intersect(seeks_treatment_uids)
        return new_candidates


class InfectionClearance(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. This intervention clears
    Typhoid infections of all types (prepatent, acute, subclinical, chronic).
    """
    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        self.results += ss.Result('n_treated', dtype=int, scale=True, label='Were Treated')
        self.results += ss.Result('n_started_tr', dtype=int, scale=True, label='Started Treatment')
        self.initialized = True
        return

    def step(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if len(new_patients):
            self.product.administer(sim.people, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim.people, under_treatment)

        self.results['n_started_tr'][sim.t.ti] = newly_treated
        self.results['n_treated'][sim.t.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated_uids = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated_uids.intersect(sim.people.typhoid.infectiousness < 0)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset time-related states
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment",
                          "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Set recovered state and when this agent becomes susceptible
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.t.now('year')
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.t.now('year') + 1

            # Update results post-clearance
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        infected_uids = sim.people.typhoid.infected.uids

        # Identify those under treatment and those not under treatment
        under_treatment = sim.people.infection_clearance.treated.uids
        untreated = ~sim.people.infection_clearance.treated.uids

        # Identify old patients and new patients
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


class BaseTest(ss.Intervention):
    """
    Diagnostic test to identify chronic Typhoid carriers.

    Args:
         prob_t               (float/array): Probability of eligible people being selected to receive a test
         prob_tp              (float/array): Probability of tested infected individuals receiving a positive diagnosis (true positive)
         eligibility          (array/callable): Indices or a callable that returns indices of eligible individuals
         eligibility_kwargs   (dict): Keyword arguments passed to eligibility callable, if applicable
         kwargs               (dict): Additional parameters passed to ss.Intervention
    """
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)    # Probability of being tested
        self.prob_tp = sc.promotetoarray(prob_tp)  # Given that a person is tested, probability of testing positive
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)
        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')
        self.results += ss.Result('new_positive', dtype=int, scale=True, label="New Positive")
        self.results += ss.Result('new_tested', dtype=int, scale=True, label="New Tested")
        self.results += ss.Result('positivity', dtype=float, scale=False, label="Positivity")

        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self, sim):
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Identify who tested positive
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = infected_uids.intersect(tested_uids)

        # Determine test outcomes
        tested_pos_uids = self.test_dist.filter(are_pos_uids)
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.t.now('year')
        self.ti_positive[tested_pos_uids] = sim.t.now('year')

        # Update results
        self.results['new_tested'][sim.t.ti] = len(tested_uids)
        self.results['new_positive'][sim.t.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.t.ti] = sc.safedivide(len(tested_pos_uids), len(tested_uids))
        return tested_uids

    def check_still_positive(self, sim):
        """
        Ensure that only currently infected individuals remain positive.
        """
        infected_uids = (~sim.people.typhoid.infected).uids
        self.positive[infected_uids] = False
        return

    def check_eligibility(self, sim):
        """
        Default eligibility: do not test the same person more than once.
        """
        chronic_uids = sim.people.typhoid.chronic.uids.intersect(~self.tested.uids)
        return chronic_uids

    def _eligibility(self, sim):
        """
        Determine eligibility based on callable or predefined criteria.
        """
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif callable(self.eligibility) and self.eligibility_kwargs is None:
            return self.eligibility(sim)
        else:
            return self.eligibility


# -- Vaccination Interventions

class VaccinationWithWaning(ss.Intervention):
    """
    Intervention that handles vaccination with waning immunity over time.

    Args:
         prob               (float/array): Probability of eligible population getting vaccinated each timestep
         annual_prob        (bool): Whether `prob` is interpreted as an annual probability (default=True)
         booster_prob       (float/array): Probability of receiving a booster dose after the initial dose
         dose_interval      (float): Interval in years between the initial dose and the booster dose
         age_pars           (dict): Dictionary with `min_age` and `max_age` to determine the eligible age group
         label              (str): Name of the vaccination strategy
         debug              (bool): If True, tracks immunity levels for debugging
         kwargs             (dict): Additional parameters passed to ss.Intervention
    """
    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval  # Interval in years between initial dose and booster
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)  # Placeholder for initial vaccination coverage
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('ti_vaccinated', default=np.nan)  # Time of vaccination
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)  # Age at vaccination
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)  # Time until booster is needed
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result('immunity', shape=(sim.npts, sim.pars["n_agents"]), dtype=float, label="Acquired Immunity")
        return

    def apply(self, sim):
        """
        Deliver vaccinations by finding eligible individuals, determining who accepts,
        and applying the vaccine. Handles booster doses based on coverage.
        """
        vaccinated_uids = self.vaccinated.uids
        current_year = sim.t.now('year')

        # Check if within the vaccination period
        if self.start <= current_year <= self.end and len(self.time):
            # Update booster timers
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt

            # Determine vaccination coverage for this timestep
            ti = sc.findinds(self.timepoints, sim.t.ti)[0]
            prob = self.prob[ti]
            is_eligible = self.check_eligibility(sim)  # Eligibility based on age

            # Identify individuals eligible for initial vaccination
            is_eligible_not_vax = is_eligible & ~self.vaccinated
            self.coverage_dist.set(p=self.prob_t)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                # Update vaccination states
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = current_year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Identify individuals eligible for booster vaccination
            booster_prob = self.booster_prob[ti]
            if booster_prob > 0.0:
                is_eligible_booster = self.vaccinated & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                if len(new_booster_uids):
                    self.t_vaccinated[new_booster_uids] = current_year
                    self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                    self.t_to_booster[new_booster_uids] = np.inf  # Reset booster timer
                    self.n_doses[new_booster_uids] += 1

            # Update immunity based on doses received
            vaccinated_uids = self.vaccinated.uids
            self.update_acquired_immunity(sim, vaccinated_uids)

            # Debugging: Track immunity levels if enabled
            if self.debug:
                self.results["immunity"][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
            return self.vaccinated.uids

    def update_acquired_immunity(self, sim, uids):
        """
        Update the acquired immunity for vaccinated individuals, considering waning immunity.
        """
        module = sim.diseases.typhoid
        t_vaccinated = self.t_vaccinated[uids]  # Time of vaccination (years)
        a_vaccinated = self.a_vaccinated[uids]  # Age at vaccination
        max_immunity = module.imm_peak(a_vaccinated)
        fixed_immunity = module.imm_fixed_dur(a_vaccinated)
        decay = module.imm_waning_time(a_vaccinated)
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vaccinated, fixed_immunity, decay),
            a_min=0.0,
            a_max=1.0
        )
        return


# -- Environmental Interventions

class SheddingReduction(ss.Intervention):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self, sim):
        """
        Apply the shedding reduction by modifying the environmental shedding rate
        based on the intervention's efficacy.
        """
        super().step(sim)
        return

    def update_results(self, sim):
        """
        Update the results with the current efficacy and effective shedding rate.
        """
        super().update_results(sim)
        return


class EnvironmentalExposureReduction(ss.Intervention):
    """
    Reduces the frequency of environmental exposures due to interventions such as
    dietary changes, crop irrigation, health inspections of food vendors.

    Efficacy for this intervention is a multiplier on the number of exposures.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self, sim):
        """
        Apply the exposure reduction by modifying the exposure rate based on efficacy.
        """
        super().step(sim)
        return


class EnvironmentalTrapezoidalModulation(ss.Intervention):
    """
    Applies a trapezoidal modulation to the environmental exposure rates, allowing for
    gradual increases and decreases in intervention efficacy over time.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self, sim):
        """
        Apply trapezoidal modulation by adjusting the relative transmission rate based
        on the efficacy pattern.
        """
        super().step(sim)
        return


class EnvironmentalCleanup(ss.Intervention):
    """
    Cleans up the environment by reducing the concentration of CFUs.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        self.initialized = True
        return

    def step(self, sim):
        """
        Reduce the environmental CFU concentration based on the intervention's efficacy.
        """
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            env_pool = sim.demographics['environmentalpool']
            current_cfu = env_pool.sv.cfu_conc[sim.t.ti - 1]
            # Assume cleanup reduces CFU by seasonal_cfu
            env_pool.sv.cfu_conc[sim.t.ti - 1] = max(current_cfu - seasonal_cfu, 0.0)
            self.results['seasonal_cfu'][sim.t.ti] = seasonal_cfu
            self.ti += 1
        return


class BehavioralChange(ss.Intervention):
    """
    Simulates reduction in exposure amount due to behavioral changes such as washing vegetables or handwashing.
    Efficacy for this intervention is a multiplier on the dose, reducing each
    agent's relative susceptibility.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self, sim):
        """
        Apply behavioral changes by modifying relative susceptibility based on efficacy.
        """
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            target_value = (1.0 - efficacy) * self.target_baseline
            self._set_target_val_par(sim, target_value)
            self.results['efficacy'][sim.t.ti] = efficacy
            self.results['effective_value'][sim.t.ti] = target_value
            self.ti += 1
        return


# -- Immunity Products

class InfectiousnessRedux(ss.Product):
    """
    Reduction in infectiousness. This product is applied to acute cases only
    and results in a reduction or blocking in shedding.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        Apply the infectiousness reduction to specified individuals.
        """
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class InfectiousnessClearance(ss.Product):
    """
    Reduction in infectiousness through clearance. This product is applied to acute cases
    and results in a gradual reduction of infectiousness over time.
    """
    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # Fraction of infectiousness CFUs per day that are cleared
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        """
        Apply infectiousness clearance to specified individuals based on the clearance rate and timestep.
        """
        clearence = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class BlockingVaccine(ss.Product):
    """
    An Acquisition Blocking vaccine that impacts the overall probability of infection after exposure,
    by modifying the 'susceptibility level' state (typhoid.immunity). If the immunity level is 0, then
    the agent can't acquire an infection; if the level is 1.0, it can acquire the infection.
    
    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1)
        leaky (bool): Whether the vaccine is leaky (True) or binary (False)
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
        Apply the vaccine to the specified individuals, adjusting their relative susceptibility.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Implement binary protection; some receive full protection, others none.
            vaccine_efficiency = self.pars.efficacy
            protection = self.rng.bernoulli(p=vaccine_efficiency, size=len(uids))
            people.typhoid.rel_sus[uids] *= (1 - protection)
        return


class TyphoidVaccine(ss.Product):
    """
    Vaccine product that affects the probability of Typhoid infection.

    The vaccine can be either "leaky", where everyone who receives the vaccine
    receives the same amount of protection (specified by the efficacy parameter),
    or binary, where the efficacy is the probability that the vaccine "takes",
    resulting in 100% protection for some individuals and 0% for others.

    Args:
        efficacy (float): Efficacy of the vaccine (0 <= efficacy <= 1)
        leaky (bool): Whether the vaccine is leaky (True) or binary (False)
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
        Apply the vaccine to the specified individuals, adjusting their relative susceptibility.
        """
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Implement binary protection; some receive full protection, others none.
            vaccine_efficiency = self.pars.efficacy
            protection = self.rng.bernoulli(p=vaccine_efficiency, size=len(uids))
            people.typhoid.rel_sus[uids] *= (1 - protection)
        return
