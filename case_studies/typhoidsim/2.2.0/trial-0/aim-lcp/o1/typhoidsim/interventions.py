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
__all__ += [
    'shedding_reduction',
    'environmental_cleanup',
    'environmental_exposure_reduction',
    'environmental_seasonality',
    'environmental_trapezoidal_modulation',
]
# Interventions that are not treatments but change some of the agents properties
__all__ += ['behavioral_change']
# Products
__all__ += [
    'infectiousness_redux',
    'infectiousness_clearence',
    'blocking_vaccine',
    'typhoid_vaccine'
]


# -- Treatments
class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    This is expected to use the "infectiousness_redux" product, which
    results in an effective reduction or blocking in shedding, by reducing
    an agent's infectiousness level.

    Mechanics of this treatment:
      1. Identify new candidates on each step (acute and seeking treatment).
      2. Some fraction (prob) will accept treatment.
      3. The product is administered to them, reducing Infectiousness.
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
        # Instead of sim.npts, use sim.t.npts
        self.results += ss.Result(self.name, 'n_treated',
                                  shape=sim.t.npts, dtype=int)
        self.initialized = True
        return

    def apply(self, sim):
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
        Get candidates for treatment on this timestep. By default, we treat new
        acute who are seeking treatment on this exact day.
        """
        # If a custom eligibility is provided, use that
        if self.eligibility is not None:
            return self.eligibility(sim)

        # Default approach
        # - Agents in acute stage
        # - Who decide to seek treatment on this day
        acute_uids = (sim.people.typhoid.acute).uids
        # Compare to sim.t.ti
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.t.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection entirely (any stage).

    This is expected to use the "infectiousness_clearence" product,
    which reduces Infectiousness each step until cleared.

    The basic mechanics:
        - Identify infected people each step.
        - Administer the product to them.
        - Once Infectiousness < 0, we forcibly reset them to susceptible.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(self.name, 'n_treated',
                                  shape=sim.t.npts, dtype=int, label="Treated")   # total receiving treatment this step
        self.results += ss.Result(self.name, 'n_started_tr',
                                  shape=sim.t.npts, dtype=int, label="Newly started")  # new patients started on treatment
        self.initialized = True
        return

    def apply(self, sim):
        new_patients, old_patients = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results['n_started_tr'][sim.t.ti] = newly_treated
        self.results['n_treated'][sim.t.ti] = all_treated

        # If Infectiousness is below 0 => forcibly reset to susceptible
        # after applying the product
        treated = ss.uids.cat(new_patients, old_patients)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Fully reset infection states to susceptible
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for attr in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[attr][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.t.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.t.ti + 1
            # Recount or refresh results
            sim.people.typhoid.update_results()
        return

    def get_eligible(self, sim):
        """
        People who are infected are all given the product each step (in principle).
        If there's a separate eligibility function, use it.
        """
        if self.eligibility is not None:
            # If there's a custom eligibility, handle that
            infected_uids = self.eligibility(sim)
        else:
            infected_uids = (sim.people.typhoid.infected).uids

        # People already under treatment vs newly starting
        under_treatment = self.treated.uids
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids - old_patients
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, test people for chronic Typhoid carriers.

    Args:
         prob_t  (float) : probability of eligible people being selected to receive a test
         prob_tp (float) : probability a tested infected person is found positive
         eligibility (inds/callable) : indices or a callable returning indices
         kwargs (dict): passed to Intervention().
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
        self.results += ss.Result(self.name, 'new_positive',
                                  shape=sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'new_tested',
                                  shape=sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'positivity',
                                  shape=sim.t.npts, dtype=float)
        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        return

    def apply(self, sim):
        self._reset_negative_if_cured(sim)
        eligible_uids = self._get_eligibility(sim)

        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = (sim.people.typhoid.infected).uids
        possibly_pos_uids = tested_uids.intersect(infected_uids)
        tested_pos_uids = self.test_dist.filter(possibly_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.t.ti
        self.ti_positive[tested_pos_uids] = sim.t.ti

        self.results['new_tested'][sim.t.ti] = len(tested_uids)
        self.results['new_positive'][sim.t.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.t.ti] = sc.safedivide(
            self.results['new_positive'][sim.t.ti],
            self.results['new_tested'][sim.t.ti]
        )
        return tested_uids

    def _reset_negative_if_cured(self, sim):
        """ If they're no longer infected, set them to negative. """
        # All non-infected
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def default_eligibility(self, sim):
        """ By default, only test chronic carriers who haven't been tested yet """
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _get_eligibility(self, sim):
        """ If eligibility is a callable, call it with optional kwargs, else assume array of UIDs """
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
    An environmental intervention that modulates a parameter related to Typhoid
    transmission (e.g. shedding rate, CFU, exposure frequency).

    The "efficacy_pattern" can be a time-varying function (like a sinusoid).
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur   = dur
        self.efficacy_pattern = efficacy
        self.efficacy = None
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

        self.results += ss.Result(self.name, 'efficacy',
                                  shape=sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value',
                                  shape=sim.t.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self, sim):
        """ Resolve the attribute location from sim dynamically """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        val = getattr(attr, self.target_attr_path[-1])
        return val

    def _set_target_val_par(self, sim, val):
        """ Set the parameter in sim """
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
        return

    def apply(self, sim):
        """ On each step, figure out if we apply the WASH effect """
        # If we haven't started, or we've exhausted "time", keep the baseline
        self.results['effective_value'][sim.t.ti] = self.target_baseline
        if sim.t.now('year') >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - self.efficacy)*self.target_baseline
            self._set_target_val_par(sim, new_val)
            self._update_results(sim, new_val)
            self.ti += 1
        return

    def _update_results(self, sim, new_val):
        self.results['efficacy'][sim.t.ti] = self.efficacy
        self.results['effective_value'][sim.t.ti] = new_val
        return


class shedding_reduction(WASH):
    """
    Interventions such as latrines/sewage disposal, reduce shedding into environment.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Example path:  sim.demographics.environmentalpool.pars.transmission.shedding_rate
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'pars',
            'transmission',
            'shedding_rate'
        ]
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    Interventions such as improved hygiene, reduce frequency of exposure
    to environment (lambda in the Poisson).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # For example: sim.diseases.typhoid.pars.transmission.exposure2env_rate.lam
        self.target_attr_path = [
            'diseases',
            'typhoid',
            'pars',
            'transmission',
            'exposure2env_rate',
            'lam'
        ]
        self.target_baseline = self._get_target_baseline(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Another environment-based approach, e.g. modulating environment's rel_trans.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # e.g. sim.demographics.environmentalpool.pars.transmission.rel_trans
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'pars',
            'transmission',
            'rel_trans'
        ]
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        self.efficacy = 0.0
        self.results['effective_value'][sim.t.ti] = self.target_baseline
        if sim.t.now('year') >= self.start and len(self.time):
            time_days = sim.t.now('year') * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        new_val = self.efficacy * self.target_baseline
        self._set_target_val_par(sim, new_val)
        self._update_results(sim, new_val)
        return

    def _update_results(self, sim, new_val):
        self.results['efficacy'][sim.t.ti] = self.efficacy
        self.results['effective_value'][sim.t.ti] = new_val
        return


class environmental_cleanup(WASH):
    """
    Example: cleanup event, modifies the cfu_conc array in the environment.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # e.g. sim.demographics.environmentalpool.sv.cfu_conc
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # This attribute is presumably an array: sim.demographics.environmentalpool.sv.cfu_conc
            arr = sim.demographics.environmentalpool.sv.cfu_conc
            # For the "current" step, we do sim.t.ti-1 if it references the prior index
            idx = int(sim.t.ti - 1)
            if idx >= 0 and idx < len(arr):
                old_val = arr[idx]
                new_val = (1.0 - efficacy)*old_val
                arr[idx] = new_val
                self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    For instance: changes the population's relative susceptibility (rel_sus).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.start and len(self.time):
            efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = self.target_baseline
            new_val = (1.0 - efficacy)*val
            self._set_target_val_par(sim, new_val)
            self.results['efficacy'][sim.t.ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Example: seasonal addition of CFUs into environment each day.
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
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)

        self.results += ss.Result(self.name, 'seasonal_cfu',
                                  shape=sim.t.npts, dtype=float)
        self.initialized = True
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]

            # Pull out environment states, e.g. cfu_conc
            idx = int(sim.t.ti - 1)
            if idx >= 0:
                envpool = sim.demographics['environmentalpool']
                cfu_arr = envpool.sv.cfu_conc
                if idx < len(cfu_arr):
                    total_cfu = cfu_arr[idx]*envpool.pars.volume
                    total_cfu += seasonal_cfu
                    cfu_arr[idx] = total_cfu / envpool.pars.volume

            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduces Infectiousness by a multiplier each time it's administered.
    e.g. used for acute treatment partially blocking shedding.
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
    Stepwise clearance of Infectiousness:
    Infectiousness(t+1) = Infectiousness(t) - ( Infectiousness(t)*clearence_rate/days * dt )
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
        # dt in starsim is sim.t.dt
        dt = sim.t.dt
        # fraction cleared on each step
        fraction = (self.pars.clearence_rate/day2year)*dt
        clearence = sim.people.typhoid.infectiousness[uids] * fraction
        sim.people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A vaccination with possible booster and with a time-varying immunity (waning).
    By default, it sets the acquired immunity in sim.diseases.typhoid.immunity_acquired[uids].

    Args:
        booster_prob (float): probability of booster
        dose_interval (float): time between 1st dose and booster
        age_pars (dict): e.g. {min_age=5, max_age=15}
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None,
                 label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0.0)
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
        dt = sim.t.dt
        # Make coverage arrays match length of prob array if needed
        self.booster_prob = self.booster_prob * np.ones(shape=len(self.prob))
        if self.debug:
            # store per-person immunity in sim.t.npts x n_agents shape
            self.results += ss.Result(self.name, 'immunity',
                                      shape=(sim.t.npts, sim.pars.n_agents),
                                      dtype=float)
        return

    def age_eligibility(self, sim):
        """
        By default, only allow min_age <= age < max_age
        """
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', 999)
        is_eligible = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        """
        The user can define how immunity is updated after vaccination.
        By default, we use imm_peak, imm_fixed_dur, imm_waning_time from the typhoid disease module.
        """
        module = sim.diseases.typhoid
        # time of vaccination
        t_vax = self.t_vaccinated[uids]
        # age at vaccination
        a_vax = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vax)
        fixed_immunity = module.imm_fixed_dur(a_vax)
        decay = module.imm_waning_time(a_vax)

        # example box+exponential approach
        sim_year = sim.t.now('year')
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(
                sim_year, t_vax, fixed_immunity, decay
            ),
            a_min=0.0,
            a_max=1.0
        )
        return

    def apply(self, sim):
        vaccinated_uids = self.vaccinated.uids
        current_year = sim.t.now('year')
        if (current_year >= self.start_year) and (current_year <= self.end_year):
            # Decrement booster counters
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.t.dt
            idx = sc.findinds(self.timepoints, sim.t.ti)[0]
            prob = self.prob[idx]  # fraction who will get the first dose

            # 1) People who are never vaccinated
            is_eligible = self.check_eligibility(sim)
            is_eligible_not_vax = is_eligible & (~self.vaccinated)

            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                # They get the first dose
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = current_year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # 2) Booster
            booster_p = self.booster_prob[idx]
            if booster_p > 0.0:
                under_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_p)
                booster_uids = self.coverage_dist.filter(under_booster)
                self.t_vaccinated[booster_uids] = current_year
                self.a_vaccinated[booster_uids] = sim.people.age[booster_uids]
                self.t_to_booster[booster_uids] = np.inf
                self.n_doses[booster_uids] += 1

            vaccinated_uids = self.vaccinated.uids
        # Update acquired immunity
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        # optionally store personal immunity if debugging
        if self.debug:
            self.results["immunity"][idx, :] = sim.diseases.typhoid.immunity_acquired[:]
        return vaccinated_uids


class blocking_vaccine(ss.Product):
    """
    A blocking vaccine: each dose either partially or fully protects from infection.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        """
        If the vaccine is administered, reduce typhoid.susceptibility
        by the specified efficacy fraction for each dose.
        """
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A Typhoid vaccine that modifies rel_sus.

    If leaky = True => each infected exposure is multiplied by (1-efficacy).
    If leaky = False => with probability efficacy, the person is fully protected.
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
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Probability "efficacy" that the vaccine takes => fully protected
            # the rest remain at original rel_sus
            draws = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            # if draws=1 => not protected
            # if draws=0 => fully protected => rel_sus=0
            people.typhoid.rel_sus[uids] *= draws
        return