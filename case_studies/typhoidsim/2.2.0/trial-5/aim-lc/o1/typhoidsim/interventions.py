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
    results in an effective reduction or blocking in shedding by reducing
    an agent's infectiousness level during the acute stage.

    Basic step mechanics:
      1. Find newly eligible acute patients who are seeking treatment today.
      2. Decide who among them actually receives treatment.
      3. Apply the product to reduce infectiousness.
      4. Track how many were treated.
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
        self.results += ss.Result(self.name, 'n_treated', sim.t.npts, dtype=int)  # # treated (newly started) each step
        return

    def step(self):
        sim = self.sim
        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(receive_uids)
            self.treated[receive_uids] = True
        self.results['n_treated'][sim.ti] = newly_treated
        return

    def get_eligible(self):
        """
        Get newly eligible acute agents seeking treatment on this timestep.
        If a custom eligibility function was provided, use that; otherwise,
        default to acute agents whose ti_seek_trtmnt == current ti.
        """
        sim = self.sim
        if self.eligibility:
            return self.eligibility(sim)  # or some custom logic
        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears all Typhoid infection states in an infected individual.

    This is expected to use the "infectiousness_clearence" product, which
    reduces infectiousness step by step, eventually clearing it to zero.
    This product also triggers a transition out of the infected states
    once cleared.

    Basic step mechanics:
      1. Identify newly infected patients who start the clearance regimen
         and those already under clearance.
      2. Apply the clearance product (reducing infectiousness).
      3. If infectiousness goes below 0, reset the agent to recovered.
      4. Track daily counts:
         - n_started_tr: new patients starting clearance
         - n_treated: total under clearance on this step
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
                                  sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'n_started_tr',
                                  sim.t.npts, dtype=int)
        return

    def step(self):
        sim = self.sim
        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(new_patients)
            self.treated[new_patients] = True
        if len(under_treatment):
            self.product.administer(under_treatment)

        self.results['n_started_tr'][sim.ti] = newly_treated
        self.results['n_treated'][sim.ti] = all_treated

        # Check if infectiousness was cleared this step
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Infectiousness reset
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            # Infectious states reset
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
               sim.people.typhoid.statesdict[state][cleared_uids] = False
            for time_state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[time_state][cleared_uids] = np.nan
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.ti + 1

            # Re-count
            sim.people.typhoid.update_results()
        return

    def get_eligible(self):
        """
        Get newly infected patients to start clearance,
        plus those who already started clearance but remain infected.
        """
        sim = self.sim
        infected_uids = (sim.people.typhoid.infected).uids
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier and test them once.

    Args:
        prob_t (float): Probability of being tested
        prob_tp (float): Probability of a test returning true positive given infection
        eligibility (callable/array): Indices or a function returning them
        eligibility_kwargs (dict): Passed to eligibility function if it's callable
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
        self.results += ss.Result(self.name, 'new_tested', sim.t.npts, dtype=int)
        self.results += ss.Result(self.name, 'positivity', sim.t.npts, dtype=float)

        if self.eligibility is None:
            self.eligibility = self.default_eligibility
        return

    def step(self):
        sim = self.sim
        self.check_still_positive()
        eligible_uids = self._eligibility()
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = (sim.people.typhoid.infected).uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.ti
        self.ti_positive[tested_pos_uids] = sim.ti

        self.results['new_tested'][sim.ti] = len(tested_uids)
        self.results['new_positive'][sim.ti] = len(tested_pos_uids)
        self.results['positivity'][sim.ti] = sc.safedivide(self.results['new_positive'][sim.ti],
                                                           self.results['new_tested'][sim.ti])
        return tested_uids

    def check_still_positive(self):
        """
        People no longer infected cannot remain flagged as positive
        """
        sim = self.sim
        cleared_uids = (~sim.people.typhoid.infected).uids
        self.positive[cleared_uids] = False
        return

    def default_eligibility(self):
        """
        Simple default eligibility: untested chronic carriers
        """
        sim = self.sim
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self):
        sim = self.sim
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
    Base class for Water, Sanitation & Hygiene (WASH) interventions.
    Typically modifies some environmental parameter or factor over time.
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
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['stop'] - sim.pars['start']

        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'efficacy', sim.t.npts, dtype=float)
        self.results += ss.Result(self.name, 'effective_value', sim.t.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy pattern specified.')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def step(self):
        sim = self.sim
        # By default, do nothing except track the baseline
        if sim.year < self.start or not len(self.time):
            if self.target_baseline is not None:
                self.results['effective_value'][sim.ti] = self.target_baseline
            return
        # If active, update
        self.efficacy = self.efficacy_pattern(self.time[0])
        self.time = self.time[1:]
        # Placeholder: must be implemented in subclass
        self._update_results(sim)
        self.ti += 1
        return

    def _update_results(self, sim):
        self.results['efficacy'][sim.ti] = self.efficacy
        if self.target_baseline is not None:
            self.results['effective_value'][sim.ti] = (1.0 - self.efficacy) * self.target_baseline
        return

    def _get_target_baseline(self, sim):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        val = getattr(attr, final_attr)
        return val

    def _set_target_val_par(self, sim, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        setattr(attr, final_attr, val)
        return

    def _get_target_val_arr(self, sim, idx):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        val = getattr(attr, final_attr[idx])
        return val

    def _set_target_val_arr(self, sim, idx, val):
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        final_attr = self.target_attr_path[-1]
        final_attr[idx] = val
        return


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions that reduce daily shedding from infected individuals.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        super().step()
        if sim.year >= self.start and len(self.time):
            # Adjust the shedding rate
            self._set_target_val_par(sim, (1.0 - self.efficacy)*self.target_baseline)
        return


class environmental_exposure_reduction(WASH):
    """
    Reduces frequency of exposure to contaminated environment.
    E.g. dietary changes, inspections, or other interventions that reduce
    # of exposures per day.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        super().step()
        if sim.year >= self.start and len(self.time):
            self._set_target_val_par(sim, (1.0 - self.efficacy)*self.target_baseline)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Reduces or modifies the environment's relative transmissibility
    based on a trapezoidal or other pattern function.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        self.target_baseline = self._get_target_baseline(sim)
        return

    def step(self):
        sim = self.sim
        if sim.year < self.start or not len(self.time):
            self.results['effective_value'][sim.ti] = self.target_baseline
            return

        time_days = sim.year * days_per_year
        self.efficacy = self.efficacy_pattern(time_days)
        self.ti += 1
        self._set_target_val_par(sim, self.efficacy * self.target_baseline)
        self._update_results(sim)
        return


class environmental_cleanup(WASH):
    """
    Reduces CFU_conc in environment by some fraction each day,
    representing improved waste disposal or other environmental measures.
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
            prev_val = self._get_target_val_arr(sim, sim.ti-1)
            new_val = (1.0 - efficacy) * prev_val
            self._set_target_val_arr(sim, sim.ti-1, new_val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    A prototypical intervention modeling personal/household behaviors
    that reduce exposure or dose (e.g. washing vegetables/hands).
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
            val = self.target_baseline
            self._set_target_val_par(sim, (1.0 - efficacy)*val)
            self.results['efficacy'][self.ti] = efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Simple add-on to environment to increase cfu_conc each step
    to simulate a seasonal pattern, e.g. monsoons or hot seasons.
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
            self.start = sim.pars['start']
        if self.dur is None:
            self.dur = sim.pars['stop'] - sim.pars['start']
        self.time = sc.inclusiverange(0, self.dur, sim.t.dt)
        self.results += ss.Result(self.name, 'seasonal_cfu',
                                  len(self.time), dtype=float)
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]
            val = (sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] *
                   sim.demographics['environmentalpool'].pars.volume)
            sim.demographics['environmentalpool'].sv.cfu_conc[sim.ti-1] = (val + seasonal_cfu) / \
                sim.demographics['environmentalpool'].pars.volume
            self.results['seasonal_cfu'][self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    A product that multiplies an infected person's infectiousness by 'multiplier'.
    Typically used for partial therapies or short antibiotic courses that reduce
    but do not fully clear Typhoid shedding.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, uids):
        sim = self.sim
        people = sim.people
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Gradually clears CFUs from an infected person's shedding
    based on a daily clearance rate.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction of CFUs per day
        self.update_pars(pars, **kwargs)
        return

    def administer(self, uids):
        sim = self.sim
        people = sim.people
        # estimate how many CFUs are cleared in one time step
        rate = self.pars.clearence_rate / day2year
        clearence = people.typhoid.infectiousness[uids] * rate * sim.t.dt
        people.typhoid.infectiousness[uids] -= clearence
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A vaccination intervention that includes booster doses and waning immunity.

    Uses the sim's disease model to handle immunity, applying a function of age
    and time since vaccination to compute acquired immunity.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.debug = debug

        self.coverage_dist = ss.bernoulli(p=0)
        self.eligibility = self.age_eligibility
        self.vaccinated = ss.BoolArr('vaccinated')
        self.t_vaccinated = ss.FloatArr('t_vaccinated', default=np.nan)
        self.a_vaccinated = ss.FloatArr('a_vaccinated', default=np.nan)
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        self.n_doses = ss.FloatArr('n_doses')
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

    def age_eligibility(self):
        sim = self.sim
        # Default logic: age-based
        return ((sim.people.age >= self.age_pars.min_age) &
                (sim.people.age < self.age_pars.max_age))

    def update_acquired_immunity(self, uids):
        sim = self.sim
        module = sim.diseases.typhoid
        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]
        max_immunity = module.imm_peak(a_vax)
        fixed_immunity = module.imm_fixed_dur(a_vax)
        decay = module.imm_waning_time(a_vax)
        module.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vax, fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )
        return

    def step(self):
        sim = self.sim
        vaccinated_uids = self.vaccinated.uids
        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.t.dt
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[ti]
            is_eligible = self.check_eligibility()

            # First dose
            is_eligible_not_vax = (is_eligible) & (~self.vaccinated)
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Booster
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

        # Update acquired immunity
        self.update_acquired_immunity(vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = \
            1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            self.results["immunity"][ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return


class blocking_vaccine(ss.Product):
    """
    An acquisition-blocking vaccine that reduces the probability of infection
    after exposure by modifying rel_sus.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, uids):
        sim = self.sim
        people = sim.people
        # Reduce rel_sus by efficacy
        people.typhoid.rel_sus[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A "leaky" or "all-or-nothing" vaccine that shifts rel_sus.

    For a leaky vaccine, every vaccinated person has partial immunity
    (multiplied by (1 - efficacy)).
    For an all-or-nothing vaccine, each vaccinated person is either fully
    protected (with probability efficacy) or not at all.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(
            efficacy=0.9,
            leaky=True
        )
        self.update_pars(pars, **kwargs)
        return

    def administer(self, uids):
        sim = self.sim
        people = sim.people
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Probability 1-efficacy that no protection is conferred
            mask = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= mask
        return
