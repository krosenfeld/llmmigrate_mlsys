"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., a campaign that finds eligible people) and also products.
"""
import numpy as np
import sciris as sc
import starsim as ss

# Preserving these imports in case they exist in your codebase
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
    # Interventions that alter agent properties
    'behavioral_change',
    # Products
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine'
]


# -----------------------------------------------------------------------------
# TREATMENTS
# -----------------------------------------------------------------------------
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction (or blockage) in shedding, by reducing
    an agent's infectiousness level once they seek/receive treatment.

    Mechanically:
    1. Identify new candidates: acute agents who are untreated and who seek
       treatment today.
    2. Decide who actually receives treatment (acceptors).
    3. Apply product to new acceptors.
    4. Count how many people receive treatment.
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

    def step(self):
        sim = self.sim
        new_candidates = self.get_eligible(sim)
        # Decide who receives treatment
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)

        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Find agents who are in the acute stage and who seek treatment today.
        """
        # If no custom eligibility was set, just pick those who are in
        # the acute stage and have a "seek treatment" time = now
        if self.eligibility is not None:
            return self.eligibility(sim)

        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection entirely, using
    e.g. the "infectiousness_clearence" product.

    Mechanics:
    1. Identify infected agents (various states).
    2. Among them, identify who is already under this "clearence" treatment vs. new.
    3. Use the product each timestep to reduce infectiousness until it tips below 0.
    4. Once infection is cleared, reset the agent states accordingly.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'n_treated',      sim.t.npts, dtype=int, label="Treated this step")
        self.results += ss.Result(self.name, 'n_started_tr',   sim.t.npts, dtype=int, label="Began treatment this step")
        return

    def step(self):
        sim = self.sim
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        # Store how many got treated
        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check if cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Infectiousness => 0
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Clear out infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset times
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Mark recovered
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1

            # Force a re-count
            sim.people.typhoid.update_results()

        return

    def get_eligible(self, sim):
        """
        Identify infected patients who might be new or ongoing treatment. 
        """
        # If a custom eligibility is supplied, just use that
        if self.eligibility is not None:
            return self.eligibility(sim), ss.uids()

        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -----------------------------------------------------------------------------
# DIAGNOSTICS
# -----------------------------------------------------------------------------
class base_test(ss.Intervention):
    """
    By default, test chronic carriers at a given probability. True positive rate
    is specified by prob_tp.

    - prob_t: Probability of a person being tested if eligible
    - prob_tp: Probability of testing positive conditional on actually being infected
    - eligibility: Optionally provide a function or mask specifying custom eligibility

    Results stored: new_tested, new_positive, positivity 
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

    def step(self):
        sim = self.sim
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
        self.results['positivity'][sim.ti] = sc.safedivide(
            self.results['new_positive'][sim.ti], 
            self.results['new_tested'][sim.ti]
        )
        return

    def check_still_positive(self, sim):
        """
        If someone is no longer infected, clear their test-positivity.
        """
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def default_eligibility(self, sim):
        """
        Default: test any chronic carriers that haven't been tested yet.
        """
        carriers = (sim.people.typhoid.chronic & ~self.tested).uids
        return carriers

    def _eligibility(self, sim):
        """
        If a custom function or array-based eligibility is provided, use that
        instead of the default.
        """
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif callable(self.eligibility) and self.eligibility_kwargs is None:
            return self.eligibility(sim)
        else:
            # Assume it is an array or mask
            return self.eligibility


# -----------------------------------------------------------------------------
# ENVIRONMENTAL INTERVENTIONS (WASH subclasses)
# -----------------------------------------------------------------------------
class WASH(ss.Intervention):
    """
    An environmental intervention that modifies a target parameter (e.g. shedding rate,
    CFU dose, or exposure frequency) according to an efficacy pattern, over a set
    time interval.

    start: start time in simulation years
    dur  : duration (years)
    efficacy_pattern: typically a function or distribution specifying how
                      the efficacy evolves with time
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None
        return

    def init_pre(self, sim):
        super().init_pre(sim)

        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'efficacy',       sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value', sim.t.npts, dtype=float)

        # Convert a numeric "efficacy" to a Pattern if needed
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy object/pattern specified for WASH')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        return

    def step(self):
        sim = self.sim
        # By default, just store the baseline in results
        if self.target_baseline is not None:
            self.results['effective_value'][sim.ti] = self.target_baseline

        # If we're within the active period, update
        if sim.year >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # 1.0 - efficacy => fraction of baseline
            self._set_target_val_par(sim, (1.0 - self.efficacy) * self.target_baseline)
            self._update_results(sim)
            self.ti += 1

        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.ti] = self.efficacy
        self.results['effective_value'][sim.ti] = (1.0 - self.efficacy) * self.target_baseline

    # Helpers to get/set the attribute
    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        return getattr(attr, final_attr)

    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        setattr(attr, final_attr, val)


class shedding_reduction(WASH):
    """
    Simulates sanitation improvements that reduce shedding. For example,
    latrines or sewage disposal reducing how much pathogen is shed into the environment.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the frequency of exposures with the environment (e.g. safer food
    handling, changes to water supply).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Modulates environment's transmissibility with a trapezoidal or similar pattern
    function, e.g. capturing seasonal rainfall or flooding patterns. In each step,
    sets environment's relative transmissibility to baseline * pattern_value.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        self.efficacy = 0.0
        self.results['effective_value'][sim.ti] = self.target_baseline
        if sim.year >= self.start and len(self.time):
            time_days = sim.year * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        self._set_target_val_par(sim, self.efficacy * self.target_baseline)
        self._update_results(sim)


class environmental_cleanup(WASH):
    """
    Cleans up the environment by reducing the CFU concentration. Each day it
    multiplies the CFU levels by (1 - efficacy), so that the final level is
    presumably lower.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            idx = sim.ti - 1
            if idx >= 0 and idx < len(sim.demographics.environmentalpool.sv.cfu_conc):
                val = sim.demographics.environmentalpool.sv.cfu_conc[idx]
                sim.demographics.environmentalpool.sv.cfu_conc[idx] = (1.0 - efficacy) * val
                self.results['efficacy'][self.ti] = efficacy
            self.ti += 1


class behavioral_change(WASH):
    """
    Reduces exposure amount/dose from personal behavioral changes: hand washing,
    cooking methods, etc. Mechanistically, we treat that as a reduction in
    the disease's relative susceptibility.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = self._get_target_baseline(sim)
            self._set_target_val_par(sim, (1.0 - efficacy) * val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1


class environmental_seasonality(ss.Intervention):
    """
    Directly adds seasonal CFU to the environment, e.g. from seasonal changes
    in rainfall or flooding that flush additional pathogen into water.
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
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)

        self.results += ss.Result(self.name, 'seasonal_cfu', len(self.time), dtype=float)
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            idx = sim.ti - 1
            if idx >= 0 and idx < len(sim.demographics['environmentalpool'].sv.cfu_conc):
                vol = sim.demographics['environmentalpool'].pars.volume
                prev_cfu = sim.demographics['environmentalpool'].sv.cfu_conc[idx] * vol
                sim.demographics['environmentalpool'].sv.cfu_conc[idx] = (prev_cfu + seasonal_cfu) / vol

            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1


# -----------------------------------------------------------------------------
# PRODUCTS
# -----------------------------------------------------------------------------
class infectiousness_redux(ss.Product):
    """
    Reduces an individual's infectiousness by multiplying it by a factor <1.0.
    Typically used for acute cases.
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
    Lowers an individual's infectiousness CFU by a certain fraction each day,
    eventually clearing them entirely.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.initialized = True
        return

    def administer(self, sim, uids):
        decay = (self.pars.clearence_rate / day2year) * sim.t.dt
        clearence = sim.people.typhoid.infectiousness[uids] * decay
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A routine-delivery vaccination with possible booster. The vaccine
    confers an acquired immunity in sim.diseases.typhoid.immunity_acquired[], 
    which then decays or "wanes" over time.

    Ties in with the disease's immunity function to compute actual effect
    on susceptibility (1.0 - immunity).
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        dt = sim.pars.dt
        self.booster_prob = self.booster_prob * np.ones(shape=len(self.prob))

        if self.debug:
            self.results += ss.Result(self.name, 'immunity',
                                      shape=(sim.t.npts, sim.pars.n_agents),
                                      dtype=float)
        return

    def step(self):
        sim = self.sim
        dt = sim.pars.dt
        vaccinated_uids = self.vaccinated.uids

        # If we're within coverage times
        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= dt
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[ti] if ti < len(self.prob) else 0.0
            booster_prob = self.booster_prob[ti] if ti < len(self.booster_prob) else 0.0

            # FIRST DOSE
            is_eligible = self.check_eligibility(sim)
            is_eligible_not_vax = is_eligible & (~self.vaccinated)
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # BOOSTER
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
            idx = sc.findinds(self.timepoints, sim.ti)[0]
            if idx < sim.t.npts:
                self.results["immunity"][idx, :] = sim.diseases.typhoid.immunity_acquired[:]
        return

    def age_eligibility(self, sim):
        return (sim.people.age >= self.age_pars.min_age) & (sim.people.age < self.age_pars.max_age)

    def update_acquired_immunity(self, sim, uids):
        """
        Let the vaccine feed into the disease's immunity calculation, which
        may have peak immunity, fixed durations, or decay times, etc.
        """
        module = sim.diseases.typhoid
        t_vacc = self.t_vaccinated[uids]
        a_vacc = self.a_vaccinated[uids]

        # e.g. peak immunity depends on age of vaccination, etc.
        max_immunity = module.imm_peak(a_vacc)
        fixed_immunity = module.imm_fixed_dur(a_vacc)
        decay = module.imm_waning_time(a_vacc)

        # Compute final fraction
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vacc, fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )


class blocking_vaccine(ss.Product):
    """
    A simple prophylactic vaccine that reduces infection probability 
    by adjusting 'rel_sus' among vaccinees upon administration.
    If "leaky=True," we multiply susceptibility by (1 - efficacy), 
    otherwise each vaccinated agent either gains 100% or 0% protection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # "Takes" or not, for each agent
            takes = np.random.binomial(n=1, p=(1 - self.pars.efficacy), size=len(uids))
            people.typhoid.rel_sus[uids] *= takes
        return


class typhoid_vaccine(ss.Vx):
    """
    Another version of a prophylactic vaccine example, to illustrate
    effect on 'rel_sus' in a single step. 
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.pars.efficacy
        else:
            # Probability that the vaccine "takes" fully
            takes = np.random.binomial(n=1, p=(1 - self.pars.efficacy), size=len(uids))
            people.typhoid.rel_sus[uids] *= takes
        return
