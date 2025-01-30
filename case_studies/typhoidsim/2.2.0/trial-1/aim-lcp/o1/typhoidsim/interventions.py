"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (e.g., a campaign that finds eligible people) and also products.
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
    'shedding_reduction', 'environmental_cleanup', 'environmental_exposure_reduction',
    'environmental_seasonality', 'environmental_trapezoidal_modulation'
]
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

    For instance, Infectiousness is constant throughout the acute duration and is
    determined by TAI (Typhoid Acute Infectiousness). This is mediated by the
    product's treatment multiplier when an individual seeks treatment. For an
    agent who sought and received treatment, from treatment day to the end of
    the stage, its new infectiousness level is:
        I(Acute) = TAI * product treatment multiplier

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. new candidates: acute agents who are untreated and would
            seek treatment today
       - b. previous candidates: acute agents under treatment continue to
            be under treatment until they are no longer acute
    - 1. Of the ones that are eligible to 'seek' treatment today, decide who
         does and who doesn't receive treatment
    - 2. Treat new candidates
    - 3. Count how many people receive treatment today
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
        self.results += ss.Result(name='n_treated', shape=sim.npts, dtype=int)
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
        """
        Get candidates for treatment on this timestep (acute + scheduled for treatment).
        """
        sim = self.sim
        # Only agents in acute stage
        acute_uids = sim.people.typhoid.acute.uids
        # Those who would seek treatment today
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.ti).uids
        return acute_uids.intersect(seeks_treatment)


class infection_clearence(ss.Intervention):
    """
    Clears an infected individual's Typhoid infection. It will clear Typhoid
    infections of all types (prepatent, acute, subclinical, chronic).

    This is expected to use the "infectiousness_clearence" product, which
    gradually reduces the agent's infectiousness each timestep.

    The basic mechanics of this treatment are:
    - 0. Find candidate agents:
       - a. new candidates: all infected agents not yet under this product
       - b. old candidates: people already under the product but still infected
    - 1. Apply the product to both sets
    - 2. If infection is fully cleared, set agent to recovered
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(name='n_treated', shape=sim.npts, dtype=int)
        self.results += ss.Result(name='n_started_tr', shape=sim.npts, dtype=int)
        return

    def step(self):
        sim = self.sim
        new_patients, under_treatment = self.get_eligible()
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        # Administer new product to new patients
        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True

        # Administer again for people who are still under treatment
        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results.n_started_tr[sim.ti] = newly_treated
        self.results.n_treated[sim.ti] = all_treated

        # Check if infectiousness was cleared in this timestep
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Reset infectiousness
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0

            # Reset infected states
            for state in [
                "prepatent",
                "acute",
                "subclinical",
                "chronic",
            ]:
                sim.people.typhoid[state][cleared_uids] = False

            # Reset time-based states
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid[state][cleared_uids] = np.nan

            # Set recovered
            sim.people.typhoid.recovered[cleared_uids] = True
            sim.people.typhoid.ti_recovered[cleared_uids] = sim.ti
            sim.people.typhoid.ti_susceptible[cleared_uids] = sim.ti + 1

            # Update disease results for those cleared
            sim.people.typhoid.update_results()

        return

    def get_eligible(self):
        """
        Get candidates for treatment on this timestep. This includes new infected
        patients and those still under treatment.
        """
        sim = self.sim
        infected_uids = sim.people.typhoid.infected.uids
        under_treatment = self.treated.uids
        untreated = (~self.treated).uids

        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


# -- Diagnostics
class base_test(ss.Intervention):
    """
    By default, find who is a chronic typhoid carrier.

    Args:
         prob_t        (float): Probability that eligible people (chronic) are tested
         prob_tp       (float): Probability that tested people who are infected receive a positive diagnosis
         eligibility   (inds/callable) : Indices OR callable that returns inds
         eligibility_kwargs (dict) : Passed to eligibility(sim, **eligibility_kwargs) if eligibility is callable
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
        self.results += ss.Result(name='new_positive', shape=sim.npts, dtype=int)
        self.results += ss.Result(name='new_tested', shape=sim.npts, dtype=int)
        self.results += ss.Result(name='positivity', shape=sim.npts, dtype=float)
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def step(self):
        sim = self.sim
        self.check_still_positive()

        eligible_uids = self._eligibility()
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

        self.results.new_tested[sim.ti] = len(tested_uids)
        self.results.new_positive[sim.ti] = len(tested_pos_uids)
        self.results.positivity[sim.ti] = sc.safedivide(self.results.new_positive[sim.ti],
                                                        self.results.new_tested[sim.ti])
        return

    def check_still_positive(self):
        """ If no longer infected, reset positivity """
        sim = self.sim
        now_uninfected = (~sim.people.typhoid.infected).uids
        self.positive[now_uninfected] = False
        return

    def check_eligibility(self):
        """ Default eligibility: do not test the same person more than once """
        sim = self.sim
        is_chronic = sim.people.typhoid.chronic
        chronic_uids = is_chronic & ~self.tested
        return chronic_uids.uids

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
    A base class for environmental interventions that reduce or modulate
    environment-based transmission factors (shedding, exposures, etc.).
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
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        # Create time array with sim.dt steps
        self.time = sc.inclusiverange(0, self.dur, sim.dt)

        self.results += ss.Result(name='efficacy', shape=sim.npts, dtype=float)
        self.results += ss.Result(name='effective_value', shape=sim.npts, dtype=float)

        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def step(self):
        """
        Update each time step. Subclasses should override to define how to
        actually apply changes to environment or transmission parameters.
        """
        sim = self.sim
        if self.target_baseline is None:
            # Attempt to fetch it once
            self.target_baseline = self._get_target_baseline()

        # Default: do nothing except record the baseline
        if self.results.effective_value is not None:
            self.results.effective_value[sim.ti] = self.target_baseline
        return

    def _get_target_baseline(self):
        """
        Retrieve the baseline from the sim using the attribute path.
        Subclasses can override or adjust as needed.
        """
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        val = getattr(attr, target_attr)
        return val

    def _get_target_val_arr(self, idx):
        """
        Get target value of an attribute that is an iterable (arraylike).
        """
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)[idx]

    def _set_target_val_par(self, val):
        """
        Set target attribute to the value 'val' (non-array).
        """
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    def _set_target_val_arr(self, idx, val):
        """
        Set target attribute array at index 'idx' to 'val'.
        """
        attr = self.sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        getattr(attr, target_attr)[idx] = val
        return


class shedding_reduction(WASH):
    """
    Simulates sanitation interventions such as latrines and sewage disposal.
    Efficacy for this intervention is a multiplier on the daily shedding amounts.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'shedding_rate']
        return

    def step(self):
        sim = self.sim
        super().step()

        # If the time is right, apply the efficacy
        if sim.year >= self.start and len(self.time):
            dt_efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - dt_efficacy) * self.target_baseline
            self._set_target_val_par(new_val)
            self.efficacy = dt_efficacy
            self.results.efficacy[sim.ti] = dt_efficacy
            self.results.effective_value[sim.ti] = new_val
            self.ti += 1
        return


class environmental_exposure_reduction(WASH):
    """
    Results in a reduction in frequency of exposure due to interventions such
    as dietary changes, crop irrigation, health inspections of food vendors.

    Efficacy for this intervention is a multiplier on #exposures (lam).
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'pars', 'transmission', 'exposure2env_rate', 'lam']
        return

    def step(self):
        sim = self.sim
        super().step()
        if sim.year >= self.start and len(self.time):
            dt_efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - dt_efficacy) * self.target_baseline
            self._set_target_val_par(new_val)
            self.efficacy = dt_efficacy
            self.results.efficacy[sim.ti] = dt_efficacy
            self.results.effective_value[sim.ti] = new_val
            self.ti += 1
        return


class environmental_trapezoidal_modulation(WASH):
    """
    Results in a modulating factor on environmental relative transmission.
    Example: a trapezoidal pattern over the year.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'pars', 'transmission', 'rel_trans']
        return

    def step(self):
        sim = self.sim
        super().step()
        if sim.year >= self.start and len(self.time):
            # Evaluate pattern using days
            time_days = sim.year * days_per_year
            dt_efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
            self.efficacy = dt_efficacy
            self._set_target_val_par(dt_efficacy * self.target_baseline)
            self.results.efficacy[sim.ti] = dt_efficacy
            self.results.effective_value[sim.ti] = dt_efficacy * self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    An intervention that lowers existing CFU concentration in the environment,
    e.g. large-scale disinfection or infrastructural cleanup.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['demographics', 'environmentalpool', 'sv', 'cfu_conc']
        return

    def step(self):
        sim = self.sim
        super().step()
        if sim.year >= self.start and len(self.time):
            dt_efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]

            # Lower the cfu_conc at index [sim.ti-1] by the efficacy fraction
            old_val = self._get_target_val_arr(sim.ti - 1)
            new_val = (1.0 - dt_efficacy) * old_val
            self._set_target_val_arr(sim.ti - 1, new_val)

            self.results.efficacy[self.ti] = dt_efficacy
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    Simulates a reduction in exposure amount that may be due to behavioral
    changes (washing vegetables, handwashing). Efficacy is a multiplier on the
    individual's relative susceptibility or dose.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = ['diseases', 'typhoid', 'rel_sus']
        return

    def step(self):
        sim = self.sim
        super().step()
        if sim.year >= self.start and len(self.time):
            dt_efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - dt_efficacy) * self.target_baseline
            self._set_target_val_par(new_val)
            self.results.efficacy[self.ti] = dt_efficacy
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Increases the CFU in the environment via a seasonal pattern.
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

        # Create time array from 0..dur with sim.dt steps
        self.time = sc.inclusiverange(0, self.dur, sim.dt)
        self.results += ss.Result(name='seasonal_cfu', shape=len(self.time), dtype=float)
        return

    def step(self):
        sim = self.sim
        if sim.year >= self.start and len(self.time):
            # Evaluate pattern
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]

            # Add to environment
            envpool = sim.demographics.environmentalpool
            val = envpool.sv.cfu_conc[sim.ti - 1] * envpool.pars.volume
            envpool.sv.cfu_conc[sim.ti - 1] = (val + seasonal_cfu) / envpool.pars.volume

            self.results.seasonal_cfu[self.ti] = seasonal_cfu
            self.ti += 1
        return


# -- Products
class infectiousness_redux(ss.Product):
    """
    Reduction in infectiousness for acute cases, e.g. partial antibiotic course.

    Multiplicative factor on typhoid.infectiousness.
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
    Gradual clearance of infectiousness. Each step, a fraction of infectiousness is reduced,
    i.e. an antibiotic that partially removes the agent's bacterial load daily.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(clearence_rate=0.2)  # fraction of CFUs cleared (per year)
        self.update_pars(pars, **kwargs)
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        return

    def administer(self, sim, uids):
        # Each step, reduce infectiousness
        clr = sim.people.typhoid.infectiousness[uids] * (self.pars.clearence_rate / day2year) * sim.dt
        sim.people.typhoid.infectiousness[uids] -= clr
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    Vaccination with waning immunity. By default, uses the existing immunity
    functions from the Typhoid disease module to calculate how immunity wanes
    over time. Example: imm_peak() for maximum immunity, imm_waning_time() for decay rates.
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None, age_pars=None, debug=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.label = label
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        self.age_pars = ss.Pars(age_pars)
        self.coverage_dist = ss.bernoulli(p=0)  # updated each step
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
            self.results += ss.Result(name='immunity', shape=(sim.npts, sim.pars.n_agents), dtype=float)
        return

    def age_eligibility(self):
        sim = self.sim
        min_age = self.age_pars.get('min_age', 0)
        max_age = self.age_pars.get('max_age', np.inf)
        return (sim.people.age >= min_age) & (sim.people.age < max_age)

    def step(self):
        sim = self.sim
        # vaccine step
        vaccinated_uids = self.vaccinated.uids

        if sim.year >= self.start_year and sim.year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.dt
            # Index into the time series probabilities
            tidx = sc.findinds(self.timepoints, sim.ti)[0]
            prob = self.prob[tidx]  # Probability of first dose
            # Age-based eligibility
            is_eligible_not_vax = self.eligibility() & (~self.vaccinated)
            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = sim.year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # Booster path
            booster_prob = self.booster_prob[tidx]
            if booster_prob > 0.0:
                is_eligible_booster = (self.vaccinated) & (self.n_doses == 1) & (self.t_to_booster <= 0.0)
                self.coverage_dist.set(p=booster_prob)
                new_booster_uids = self.coverage_dist.filter(is_eligible_booster)
                self.t_vaccinated[new_booster_uids] = sim.year
                self.a_vaccinated[new_booster_uids] = sim.people.age[new_booster_uids]
                self.t_to_booster[new_booster_uids] = np.inf
                self.n_doses[new_booster_uids] += 1

            vaccinated_uids = self.vaccinated.uids

        self.update_acquired_immunity(vaccinated_uids)
        # apply immunity to rel_sus (for Typhoid)
        imm = sim.diseases.typhoid.immunity_acquired
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - imm[vaccinated_uids]

        if self.debug:
            ti = sc.findinds(self.timepoints, sim.ti)[0]
            self.results.immunity[ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return

    def update_acquired_immunity(self, uids):
        sim = self.sim
        ty = sim.diseases.typhoid
        t_vax = self.t_vaccinated[uids]
        a_vax = self.a_vaccinated[uids]
        max_immunity = ty.imm_peak(a_vax)
        fixed_immunity = ty.imm_fixed_dur(a_vax)
        decay = ty.imm_waning_time(a_vax)
        ty.immunity_acquired[uids] = np.clip(
            max_immunity * tyum.box_exponential(sim.year, t_vax, fixed_immunity, decay),
            a_min=0.0, a_max=1.0
        )
        return


class blocking_vaccine(ss.Product):
    """
    An acquisition-blocking vaccine that modifies the individual's
    susceptibility after vaccination.
    """

    def __init__(self, pars=None, *args, **kwargs):
        super().__init__()
        self.default_pars(efficacy=1.0)
        self.update_pars(pars, **kwargs)
        return

    def administer(self, people, uids):
        # Leaky approach:
        people.typhoid.susceptibility[uids] -= self.pars.efficacy * people.typhoid.immunity[uids]
        return


class typhoid_vaccine(ss.Vx):
    """
    A vaccine product that can be 'leaky' or 'all-or-nothing', adjusting
    typhoid.rel_sus coverage in the population.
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
            # all-or-nothing: fraction of recipients get 100% protection
            # (1 - efficacy) fraction get no protection
            mask = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= mask
        return