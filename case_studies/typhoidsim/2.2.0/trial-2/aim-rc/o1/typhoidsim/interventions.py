"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., campaign that finds eligible people) and also products.
"""

import numpy as np
import sciris as sc
import starsim as ss  # Updated import for starsim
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

    Mechanics:
      - Find new candidates (acute, untreated, seeking treatment today).
      - Assign coverage (some fraction) to see who actually gets treated.
      - Mark them as treated and administer the product (which usually reduces infectiousness).
      - Track how many were treated each timestep.
    """

    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.eligibility = eligibility
        self._parse_product(product)
        self.coverage_dist = ss.bernoulli(p=self.prob)
        self.treated = ss.BoolArr('treated')
        # Create results for how many are treated per timestep
        self.define_results(
            ss.Result(name='n_treated', dtype=int, scale=True, label='Newly treated')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def step(self):
        sim = self.sim
        ti = sim.ti

        new_candidates = self.get_eligible()
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results.n_treated[ti] = newly_treated
        return

    def get_eligible(self):
        sim = self.sim
        # If an eligibility function is provided, use it
        if callable(self.eligibility):
            return self.eligibility(sim)

        # By default: any agent in acute stage who is scheduled to seek treatment today
        acute_uids = (sim.people.typhoid.acute).uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears an individual's Typhoid infection entirely. Applied to all infected types
    (prepatent, acute, subclinical, chronic).

    Mechanics:
      - Identify any newly or previously treated infected people each step.
      - Administer product, which reduces infectiousness over time or instantly.
      - If states are cleared, reset those states and mark them as recovered.
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')

        # Results: how many total were treated, how many newly started treatment
        self.define_results(
            ss.Result(name='n_treated',      dtype=int, scale=True, label='All treated'),
            ss.Result(name='n_started_tr',   dtype=int, scale=True, label='New treatments'),
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def step(self):
        sim = self.sim
        ti = sim.ti

        # Determine who is eligible
        new_patients, old_patients = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(old_patients)

        # Administer product
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        if len(old_patients):
            self.product.administer(sim, old_patients)

        self.results.n_started_tr[ti] = newly_treated
        self.results.n_treated[ti] = all_treated

        # Check if infectiousness was cleared
        # "Cleared" is indicated by negative or zero infectiousness
        all_uids = ss.uids.cat(new_patients, old_patients)
        cleared_uids = all_uids.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset:
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            for tstate in ["ti_prepatent", "ti_acute", "ti_seek_trtment",
                           "ti_subclinical","ti_chronic", "ti_dead"]:
                sim.people.typhoid.statesdict[tstate][cleared_uids] = np.nan

            # Mark recovered, schedule new susceptible time
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = ti + 1
            sim.people.typhoid.update_results()
        return

    def get_eligible(self):
        sim = self.sim
        # If an eligibility function is provided, use it
        if callable(self.eligibility):
            infected_uids = self.eligibility(sim)
        else:
            infected_uids = (sim.people.typhoid.infected).uids

        under_treatment = (self.treated).uids
        untreated = (~self.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier and test them.

    Args:
         prob_t (float): probability of being tested
         prob_tp (float): probability of true positives among infected
         eligibility (callable or array): who is eligible
         eligibility_kwargs (dict): optional kwargs for eligibility
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t  = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        self.coverage_dist = ss.bernoulli(p=self.prob_t)
        self.test_dist = ss.bernoulli(p=self.prob_tp)

        self.tested = ss.BoolArr('tested', default=False)
        self.positive = ss.BoolArr('positive', default=False)
        self.ti_tested = ss.FloatArr('ti_tested')
        self.ti_positive = ss.FloatArr('ti_positive')

        self.define_results(
            ss.Result(name='new_tested',   dtype=int,   scale=True, label='Tested'),
            ss.Result(name='new_positive', dtype=int,   scale=True, label='Tested positive'),
            ss.Result(name='positivity',   dtype=float, scale=False,label='Positivity'),
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # If no eligibility function is provided, define the default
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        sim = self.sim
        ti = sim.ti

        self.check_still_positive()
        eligible_uids = self._eligibility()

        # Decide who gets tested
        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)
        tested_uids = self.coverage_dist.filter(eligible_uids)

        # Among tested, see who is infected
        infected_uids = (sim.people.typhoid.infected).uids
        infected_tested = tested_uids.intersect(infected_uids)
        tested_pos_uids = self.test_dist.filter(infected_tested)

        # Update states
        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = ti
        self.ti_positive[tested_pos_uids] = ti

        # Update results
        n_tested = len(tested_uids)
        n_pos = len(tested_pos_uids)
        self.results.new_tested[ti]   = n_tested
        self.results.new_positive[ti] = n_pos
        self.results.positivity[ti]   = sc.safedivide(n_pos, n_tested)
        return

    def check_still_positive(self):
        # Reset positivity if no longer infected
        sim = self.sim
        not_infected = (~sim.people.typhoid.infected).uids
        self.positive[not_infected] = False
        return

    def check_eligibility(self, sim):
        """ Default: do not test the same person more than once, only test chronic carriers. """
        chronic_uids = sim.people.typhoid.chronic & ~self.tested
        return chronic_uids.uids

    def _eligibility(self):
        sim = self.sim
        if callable(self.eligibility):
            if self.eligibility_kwargs is not None:
                return self.eligibility(sim, **self.eligibility_kwargs)
            else:
                return self.eligibility(sim)
        else:
            # If eligibility was passed as an array or None
            return sc.promotetoarray(self.eligibility)


# -- Environmental interventions
class WASH(ss.Intervention):
    """
    An environmental intervention base class for adjusting environment-related parameters
    (like shedding rates, exposure rates, or CFU concentration).
    Often used for improvements in sanitation, water hygiene, etc.
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        # efficacy_pattern can be a scalar or something like a Pattern() object
        self.efficacy_pattern = efficacy
        self.efficacy = 0.0
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None

        # We'll store "efficacy" and "effective_value" in the results
        self.define_results(
            ss.Result(name='efficacy', dtype=float, scale=False, label='Efficacy'),
            ss.Result(name='effective_value', dtype=float, scale=False, label='Effective parameter'),
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Convert sim times to years
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        # Construct a local "time array" from 0..dur (the coverage window)
        # Each sim timestep is dt
        steps = int(np.round(self.dur/sim.pars.dt, 0)) + 1
        self.time = np.arange(steps)*sim.pars.dt
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            # Convert to a trivial pattern
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self):
        """Get the original value from the sim's attribute path."""
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        return getattr(attr, self.target_attr_path[-1])

    def _set_target_value(self, val):
        """Set the updated value in the sim's attribute path."""
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        setattr(attr, self.target_attr_path[-1], val)
        return

    def step(self):
        sim = self.sim
        ti = sim.ti
        syear = sim.t.now('year')

        if ti==0 and self.target_baseline is None:
            self.target_baseline = self._get_target_baseline()

        # If outside the start time, do nothing
        if syear < self.start or not len(self.time):
            self.results.efficacy[ti] = self.efficacy
            self.results.effective_value[ti] = self.target_baseline
            return

        # If within the coverage period
        idx = min(len(self.time)-1, ti)  # clamp to avoid out-of-bounds
        self.efficacy = float(self.efficacy_pattern(self.time[idx]))
        val = (1.0 - self.efficacy)*self.target_baseline
        self._set_target_value(val)

        # Store results
        self.results.efficacy[ti] = self.efficacy
        self.results.effective_value[ti] = val
        return


class shedding_reduction(WASH):
    """ Reduces daily shedding amounts. Target is something like:
        sim.demographics.environmentalpool.pars.transmission.shedding_rate
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_pre(self, sim):
        super().init_pre(sim)
        # E.g., "sim.demographics.environmentalpool.pars.transmission.shedding_rate"
        # We'll store that in target_attr_path
        self.target_attr_path = [
            'demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate'
        ]
        return


class environmental_exposure_reduction(WASH):
    """ Reduces the frequency of exposures to the environment. """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'diseases','typhoid','pars','transmission','exposure2env_rate','lam'
        ]
        return


class environmental_trapezoidal_modulation(WASH):
    """ Example: modifies a baseline 'rel_trans' with a shape function or pattern. """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'demographics','environmentalpool','pars','transmission','rel_trans'
        ]
        return

    def step(self):
        sim = self.sim
        ti = sim.ti
        syear = sim.t.now('year')

        if ti == 0 and self.target_baseline is None:
            self.target_baseline = self._get_target_baseline()

        # If not in coverage window, do nothing
        if syear < self.start or not len(self.time):
            self.results.efficacy[ti] = 0.0
            self.results.effective_value[ti] = self.target_baseline
            return

        # else
        idx = min(len(self.time)-1, ti)
        # The difference from standard WASH is: we store the pattern as a direct multiplier
        eff = float(self.efficacy_pattern(syear * days_per_year))
        self.efficacy = eff
        val = eff * self.target_baseline
        self._set_target_value(val)

        self.results.efficacy[ti] = self.efficacy
        self.results.effective_value[ti] = val
        return


class environmental_cleanup(WASH):
    """
    Periodically remove CFUs from the environment's state variable array,
    e.g. sim.demographics.environmentalpool.sv.cfu_conc[ti].
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_pre(self, sim):
        super().init_pre(sim)
        # We'll store "demographics.environmentalpool.sv.cfu_conc"
        # but that's an array. We'll override step() logic to handle indexing.
        self.target_attr_path = [
            'demographics','environmentalpool','sv','cfu_conc'
        ]
        return

    def step(self):
        sim = self.sim
        ti = sim.ti
        syear = sim.t.now('year')

        if syear < self.start or not len(self.time):
            return

        idx = min(len(self.time)-1, ti)
        eff = float(self.efficacy_pattern(self.time[idx]))
        # get old value from "cfu_conc[ti]"
        cfu_values = sim.demographics.environmentalpool.sv.cfu_conc
        if ti<1 or ti>=len(cfu_values):
            return

        old_val = cfu_values[ti-1]
        new_val = (1.0 - eff)*old_val
        cfu_values[ti-1] = new_val

        self.results.efficacy[ti] = eff
        self.ti += 1
        return


class behavioral_change(WASH):
    """ Examples: reduce each agent's rel_sus or rel_trans. """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_pre(self, sim):
        super().init_pre(sim)
        # E.g. this is where we store "diseases.typhoid.rel_sus"
        self.target_attr_path = [
            'diseases','typhoid','rel_sus'
        ]
        return

    def step(self):
        sim = self.sim
        ti = sim.ti
        syear = sim.t.now('year')

        if ti == 0 and self.target_baseline is None:
            self.target_baseline = self._get_target_baseline()

        if syear < self.start or not len(self.time):
            self.results.efficacy[ti] = 0.0
            self.results.effective_value[ti] = self.target_baseline
            return

        idx = min(len(self.time)-1, ti)
        eff = float(self.efficacy_pattern(self.time[idx]))
        val = (1.0 - eff)*self.target_baseline
        self._set_target_value(val)

        self.results.efficacy[ti] = eff
        self.results.effective_value[ti] = val
        self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Increase or modify CFU levels over time with a seasonal pattern.
    Typically modifies cfu_conc in the environment.
    """

    def __init__(self, start_year=None, dur=None, seasonal_pattern=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.pattern = seasonal_pattern  # function or pattern returning increments
        self.time = None
        self.ti = 0
        self.define_results(
            ss.Result(name='seasonal_cfu', dtype=float, scale=False, label='Seasonal CFUs')
        )
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        steps = int(abs(self.dur/sim.pars.dt)) + 1
        self.time = np.arange(steps)*sim.pars.dt
        return

    def step(self):
        sim = self.sim
        ti = sim.ti
        if ti >= len(self.time):
            return
        syear = sim.t.now('year')
        if syear < self.start:
            return

        # Actually add CFUs
        cfu_inc = self.pattern(self.time[ti])
        envpool = sim.demographics['environmentalpool']
        old_val = envpool.sv.cfu_conc[ti-1] * envpool.pars.volume if ti>0 else 0.0
        new_conc = (old_val + cfu_inc)/envpool.pars.volume
        if ti>0:
            envpool.sv.cfu_conc[ti-1] = new_conc

        self.results.seasonal_cfu[ti] = cfu_inc
        self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduce agent's infectiousness by a multiplier, e.g. 50%.
    Typically for "acute" cases only.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(multiplier=0.5)
        self.update_pars(pars, **kwargs)

    def administer(self, people, uids):
        people.typhoid.infectiousness[uids] *= self.pars.multiplier
        return


class infectiousness_clearence(ss.Product):
    """
    Partially or fully clears an agent’s infectiousness each timestep, e.g. 20% per day.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(clearence_rate=0.2)  # fraction per day
        self.update_pars(pars, **kwargs)
        return

    def administer(self, sim, uids):
        # see how many CFUs are cleared per step
        clear_amt = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.pars.dt
        sim.people.typhoid.infectiousness[uids] -= clear_amt
        return


class vaccination_with_waning(ss.routine_vx):
    """
    A vaccination intervention that also updates acquired immunity with a custom logic.

    Useful if you want to embed a disease-specific immunity response that decays over time.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.debug = debug

        # Additional states
        self.t_to_booster = ss.FloatArr('t_to_booster', default=np.nan)
        if self.debug:
            self.define_results(
                ss.Result(name='immunity', dtype=float, shape=(self.t.npts, self.sim.pars.n_agents), label='Acq. Immunity')
            )
        return

    def check_eligibility(self):
        """
        Overwrite routine_vx's default method. This checks age-based eligibility for first dose.
        """
        sim = self.sim
        min_age = self.age_pars.min_age
        max_age = self.age_pars.max_age
        if min_age is None: min_age = 0
        if max_age is None: max_age = np.inf
        is_eligible = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_eligible.uids

    def step(self):
        sim = self.sim
        ti = sim.ti
        year = sim.t.now('year')

        if year>=self.start_year and year<= self.end_year:
            # manage boosters
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.t.dt
            coverage_idx = sc.findinds(self.timepoints, ti)
            if len(coverage_idx):
                coverage_step = coverage_idx[0]
                prob = self.prob[coverage_step]
                is_eligible = self.check_eligibility()
                not_yet_vacc = ~self.vaccinated
                new_candidates = is_eligible.intersect(not_yet_vacc.uids)
                self.coverage_dist.set(p=prob)
                new_accept = self.coverage_dist.filter(new_candidates)
                # first dose
                if len(new_accept):
                    self.vaccinated[new_accept] = True
                    self.t_vaccinated[new_accept] = year
                    self.a_vaccinated[new_accept] = sim.people.age[new_accept]
                    self.n_doses[new_accept] = 1
                    self.t_to_booster[new_accept] = self.dose_interval

                # boosters
                boostprob = self.booster_prob[coverage_step]
                if boostprob>0.0:
                    booster_candidates = (self.vaccinated) & (self.n_doses==1) & (self.t_to_booster<=0.0)
                    self.coverage_dist.set(p=boostprob)
                    booster_accept = self.coverage_dist.filter(booster_candidates)
                    if len(booster_accept):
                        self.t_vaccinated[booster_accept] = year
                        self.a_vaccinated[booster_accept] = sim.people.age[booster_accept]
                        self.t_to_booster[booster_accept] = np.inf
                        self.n_doses[booster_accept] += 1

        # update acquired immunity
        vaccinated_uids = (self.vaccinated).uids
        self._update_acquired_immunity(vaccinated_uids)

        # apply to rel_sus
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        # if debug, store
        if self.debug:
            self.results.immunity[ti, :] = sim.diseases.typhoid.immunity_acquired.raw
        return

    def _update_acquired_immunity(self, uids):
        """
        Disease-specific logic that updates immunity from a vaccine:
        immunity = peak * box_exponential(t, t_vaccine, fixed_dur, decay)
        """
        sim = self.sim
        module = sim.diseases.typhoid
        tv = self.t_vaccinated[uids]
        av = self.a_vaccinated[uids]
        # We call user-defined functions from module
        peak_vals = module.imm_peak(av)
        fixed = module.imm_fixed_dur(av)
        decay = module.imm_waning_time(av)
        year = sim.t.now('year')
        # next line:
        module.immunity_acquired[uids] = np.clip(
            peak_vals * tyum.box_exponential(year, tv, fixed, decay),
            a_min=0.0, a_max=1.0
        )
        return


class blocking_vaccine(ss.Product):
    """
    A vaccine that reduces susceptibility to infection by a fraction.
    If leaky=True, everyone gets partial protection; if leaky=False, a fraction is fully protected, rest none.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            # Randomly assign portion as fully protected, others none
            mask = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= mask
        return


class typhoid_vaccine(ss.Vx):
    """
    Minimal example using ss.Vx. Here, we treat "efficacy" as partial blocking,
    and optionally "leaky" or not, etc.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_pars(efficacy=0.9, leaky=True)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            mask = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= mask
        return