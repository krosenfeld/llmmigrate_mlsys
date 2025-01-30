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

    Basic mechanics:
      1. Identify new and old candidates for treatment
      2. Filter who accepts treatment
      3. Apply product to newly treated
      4. Update results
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
        # Create results
        self.define_results(
            ss.Result('n_treated', dtype=int, scale=True, label='Number treated')
        )
        return

    def step(self):
        sim = self.sim
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True
        self.results.n_treated[sim.ti] = newly_treated
        return

    def get_eligible(self):
        sim = self.sim
        # TODO: if self.eligibility is set, use that to refine
        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        return acute_uids.intersect(seeks_treatment)


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection (all states).

    Expected to use the "infectiousness_clearence" product, which
    reduces infection shedding each step until it reaches 0.

    Basic mechanics:
      1. Identify new patients and those already "under treatment"
      2. Apply product
      3. If infectiousness < 0, forcibly reset to 0 and set recovered states
      4. Update results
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
        self.define_results(
            ss.Result('n_treated',     dtype=int, scale=True, label='Treated (all)'),
            ss.Result('n_started_tr',  dtype=int, scale=True, label='Started treatment'),
        )
        return

    def step(self):
        sim = self.sim
        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated   = newly_treated + len(under_treatment)

        # Administer to new and old
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        # Update results
        self.results.n_started_tr[sim.ti] = newly_treated
        self.results.n_treated[sim.ti] = all_treated

        # Check if infectiousness was cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)

        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False

            # Reset scheduling times
            for state in ["ti_prepatent", "ti_acute", "ti_seek_trtment", "ti_subclinical", "ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan

            # Mark as recovered
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1

            # Update immediate results if needed
            sim.people.typhoid.update_results()

        return

    def get_eligible(self):
        sim = self.sim
        # infected people
        infected_uids  = (sim.people.typhoid.infected).uids
        under_treatment = self.treated.uids.intersect(infected_uids)
        untreated       = infected_uids.remove(under_treatment)

        return untreated, under_treatment


# -- Diagnostics
class base_test(ss.Intervention):
    """
    Default testing, e.g. for chronic carriers.

    Args:
        prob_t (float): Probability of being tested among eligible
        prob_tp (float): Probability that infected is true positive
        eligibility: indices/callable for who is eligible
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
        self.define_results(
            ss.Result('new_positive', dtype=int,   label='New Positive'),
            ss.Result('new_tested',   dtype=int,   label='New Tested'),
            ss.Result('positivity',   dtype=float, label='Positivity'),
        )

        if self.eligibility is None:
            self.eligibility = self._default_eligibility
        return

    def step(self):
        sim = self.sim
        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = (sim.people.typhoid.infected).uids
        are_pos_uids = infected_uids.intersect(tested_uids)
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results.new_tested[sim.ti] = len(tested_uids)
        self.results.new_positive[sim.ti] = len(tested_pos_uids)
        self.results.positivity[sim.ti] = sc.safedivide(self.results.new_positive[sim.ti], self.results.new_tested[sim.ti])
        return tested_uids

    def check_still_positive(self):
        sim = self.sim
        # If no longer infected, reset positive
        no_longer_infected = (~sim.people.typhoid.infected).uids
        self.positive[no_longer_infected] = False
        return

    def _default_eligibility(self):
        sim = self.sim
        # By default, test chronic only, who haven't been tested
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        sim = self.sim
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif callable(self.eligibility):
            return self.eligibility(sim)
        else:
            return self.eligibility


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    An environmental intervention class that modifies parameters over time.
    Subclasses typically define which parameter is changed.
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
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # If not specified, default to entire sim range
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.define_results(
            ss.Result('efficacy',        dtype=float, label='Efficacy'),
            ss.Result('effective_value', dtype=float, label='Effective Value'),
        )
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy pattern provided')

        if sc.isnumber(self.efficacy_pattern):
            # Convert to a Pattern with constant efficacy
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})

        return

    def step(self):
        sim = self.sim
        if sim.year < self.start or not len(self.time):
            # No effect yet
            if self.target_baseline is not None:
                self.results.effective_value[sim.ti] = self.target_baseline
            return

        # Evaluate pattern
        self.efficacy = self.efficacy_pattern(self.time[0])
        self.time = self.time[1:]
        # By default, we do nothing beyond storing the efficacy/effective_value,
        # actual parameter setting is done by subclasses
        self.results.efficacy[sim.ti] = self.efficacy
        if self.target_baseline is not None:
            self.results.effective_value[sim.ti] = (1.0 - self.efficacy)*self.target_baseline
        self.ti += 1
        return

    def _get_target_baseline(self):
        # Navigate into sim
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return getattr(attr, self.target_attr_path[-1])

    def _set_target_val_par(self, val):
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
        return


class shedding_reduction(WASH):
    """
    E.g. sanitation latrines, modifies shedding rate
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        super().step()
        # If our pattern is active, set the new value
        if (self.sim.year >= self.start) and (self.target_baseline is not None) and len(self.time) < (self.dur/self.sim.pars.dt + 1):
            new_val = (1.0 - self.efficacy)*self.target_baseline
            self._set_target_val_par(new_val)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces the frequency of exposures, e.g. from improved water/living conditions
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        super().step()
        if (self.sim.year >= self.start) and (self.target_baseline is not None) and len(self.time) < (self.dur/self.sim.pars.dt + 1):
            new_val = (1.0 - self.efficacy)*self.target_baseline
            self._set_target_val_par(new_val)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Adjust environment's rel_trans in a trapezoidal or sinusoidal pattern
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        if sim.year < self.start or not len(self.time):
            self.results.effective_value[sim.ti] = self.target_baseline
            return

        # Evaluate pattern in days
        time_days = sim.year * days_per_year
        self.efficacy = self.efficacy_pattern(time_days)
        self.results.efficacy[sim.ti] = self.efficacy
        if self.target_baseline is not None:
            new_val = self.efficacy * self.target_baseline
            self._set_target_val_par(new_val)
            self.results.effective_value[sim.ti] = new_val
        self.ti += 1
        return


class environmental_cleanup(WASH):
    """
    Example: cleaning environment at each time step
    modifies the environment's cfu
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
            # decrease cfu_conc
            idx = sim.ti - 1
            if idx >= 0 and idx < len(sim.demographics.environmentalpool.sv.cfu_conc):
                val = sim.demographics.environmentalpool.sv.cfu_conc[idx]
                sim.demographics.environmentalpool.sv.cfu_conc[idx] = (1.0 - efficacy)*val
                self.results.efficacy[self.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Example: changes behavior to reduce an individual's relative susceptibility
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        self.target_baseline = self._get_target_baseline()
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            if self.target_baseline is not None:
                new_val = (1.0 - efficacy)*self.target_baseline
                self._set_target_val_par(new_val)
            self.results.efficacy[self.ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Increases environment CFUs each step, e.g. for seasonal patterns.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern
        self.end_day = None
        self.time = None
        self.ti = 0
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.define_results(
            ss.Result('seasonal_cfu', dtype=float, scale=True, label='Seasonal CFUs')
        )
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            idx = sim.ti - 1
            env = sim.demographics.environmentalpool
            if idx >= 0 and idx < len(env.sv.cfu_conc):
                conc = env.sv.cfu_conc[idx]*env.pars.volume
                env.sv.cfu_conc[idx] = (conc + seasonal_cfu)/env.pars.volume
            self.results.seasonal_cfu[self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Simple product that multiplies acute infectiousness by "multiplier".
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Gradually clears infection each step.

    Infectiousness is reduced by clearence_rate per day of the current value.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(clearence_rate=0.2)  # fraction per day
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def administer(self, sim, uids):
        # clearance in fraction/day, scaled by step
        factor = (self.pars.clearence_rate / day2year)*sim.pars.dt
        clearence = sim.people.typhoid.infectiousness[uids]*factor
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    An intervention that handles a vaccination with waning immunity.
    Possibly with a booster dose.

    Args:
        prob (array): coverage
        booster_prob (float): coverage for booster
        dose_interval (float): time between first and booster
        age_pars (dict): min_age, max_age
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob  = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)  # placeholder
        self.eligibility = self.age_eligibility
        self.vaccinated  = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses      = ss.FloatArr('n_doses')
        self.debug = debug
        if self.debug:
            self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.debug:
            self.define_results(
                ss.Result('immunity', shape=(sim.npts, sim.pars.n_agents), dtype=float, scale=False, label='Acquired Immunity')
            )
        return

    def age_eligibility(self):
        sim = self.sim
        return ((sim.people.age >= self.age_pars.min_age) &
                (sim.people.age <  self.age_pars.max_age))

    def update_acquired_immunity(self, uids):
        sim = self.sim
        module = sim.diseases.typhoid
        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]

        max_imm = module.imm_peak(a_vax)
        fix_imm = module.imm_fixed_dur(a_vax)
        decay   = module.imm_waning_time(a_vax)

        # box_exponential for partial decay
        # sim.year is a float year
        module.immunity_acquired[uids] = np.clip(
            max_imm*tyum.box_exponential(sim.year, t_vax, fix_imm, decay),
            a_min=0.0, a_max=1.0
        )
        return

    def step(self):
        sim = self.sim
        if sim.year < self.start_year or sim.year > self.end_year:
            # Just keep updating immunity for the vaccinated
            self.update_acquired_immunity(self.vaccinated.uids)
            sim.diseases.typhoid.rel_sus[self.vaccinated.uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[self.vaccinated.uids]
            return

        # Timestep coverage
        ti = sc.findinds(self.timepoints, sim.ti)[0]
        prob  = self.prob[ti]
        bprob = self.booster_prob[ti] if len(self.booster_prob) else 0.0

        # People who might be newly vaccinated
        is_eligible = self.check_eligibility()
        is_eligible_not_vax = is_eligible & ~self.vaccinated
        self.coverage_dist.set(p=prob)
        new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
        if len(new_accept_uids):
            self.vaccinated[new_accept_uids]   = True
            self.t_vaccinated[new_accept_uids] = sim.year
            self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
            self.n_doses[new_accept_uids]      = 1
            self.t_to_booster[new_accept_uids] = self.dose_interval

        # Then handle boosters
        if bprob > 0.0:
            # Decrement timers
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.pars.dt
            can_boost = self.vaccinated & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
            self.coverage_dist.set(p=bprob)
            new_booster = self.coverage_dist.filter(can_boost.uids)
            if len(new_booster):
                self.t_vaccinated[new_booster] = sim.year
                self.a_vaccinated[new_booster] = sim.people.age[new_booster]
                self.n_doses[new_booster]     += 1
                self.t_to_booster[new_booster] = np.inf

        # Update immunity
        self.update_acquired_immunity(self.vaccinated.uids)
        sim.diseases.typhoid.rel_sus[self.vaccinated.uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[self.vaccinated.uids]

        # Debug results
        if self.debug:
            self.results.immunity[ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return


class blocking_vaccine(ss.Product):
    """
    A blocking vaccine: modifies agent's susceptibility
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        # reduce the "susceptibility" by efficacy
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A leaky or take-based vaccine.

    If leaky=True, reduce rel_sus by efficacy fraction each time
    If leaky=False, there's a probability efficacy that the vaccine is 100% effective
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.define_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # "take" approach
            taken = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= taken
        return