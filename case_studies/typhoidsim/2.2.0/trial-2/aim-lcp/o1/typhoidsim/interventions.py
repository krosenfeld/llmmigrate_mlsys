"""
Define Typhoid-specific treatments and diagnostics (interventions). It includes
the intervention (eg, campaign that finds eligible people) and also products.
"""
import numpy as np
import sciris as sc
import starsim as ss
import typhoidsim  # May be used by the user externally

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


##############################################################################
# Treatments
##############################################################################


class acute_treatment(ss.Intervention):
    """
    Treat acute (symptomatic) subjects.

    Expects to use a "infectiousness_redux" product which results in an
    effective reduction or blocking in shedding by reducing an agent's
    infectiousness level.

    Implementation details:
      - find new or old acute patients
      - of new ones, filter coverage
      - apply product
      - store how many get treated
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
        # Create results with shape/timevec from the sim's time
        self.results += ss.Result(
            name='n_treated',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label="Number treated"
        )
        self.initialized = True
        return

    def apply(self, sim):
        new_candidates = self.get_eligible(sim)
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        if newly_treated:
            self.product.administer(sim.people, receive_uids)
            self.treated[receive_uids] = True

        self.results.n_treated[sim.t.ti] = newly_treated
        return

    def get_eligible(self, sim):
        """
        Get candidates for treatment on this timestep -- new acute agents
        who decided to seek treatment today.
        """
        # If no custom eligibility, default to all acute agents who haven't been treated yet
        # and have today's "ti_seek_trtmnt" matching the sim's time index
        # (ti_seek_trtmnt is the day/time for seeking treatment).
        if self.eligibility is not None:
            return self.eligibility(sim)

        acute_uids = sim.people.typhoid.acute.uids
        seeks_treatment = (sim.people.typhoid.ti_seek_trtmnt == sim.t.ti).uids
        new_candidates = acute_uids.intersect(seeks_treatment)
        return new_candidates


class infection_clearence(ss.Intervention):
    """
    Clears a Typhoid infection; used for e.g. acute or chronic carriers.

    Expects to use an "infectiousness_clearence" product that decreases
    infectiousness. If it becomes negative, this triggers a final "cure",
    resetting states.

    Implementation details:
      - find infected agents (any prepatent, acute, subclinical, chronic)
      - new or continuing patients receive the product
      - if product fully clears them, reset their infected states
    """

    def __init__(self, product=None, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.eligibility = eligibility
        self._parse_product(product)
        self.treated = ss.BoolArr('treated')
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        self.results += ss.Result(
            name='n_treated',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label="Total treated"
        )
        self.results += ss.Result(
            name='n_started_tr',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label="Newly treated"
        )
        self.initialized = True
        return

    def apply(self, sim):
        new_patients, under_treatment = self.get_eligible(sim)
        newly_treated = len(new_patients)
        all_treated = newly_treated + len(under_treatment)

        if newly_treated:
            self.product.administer(sim, new_patients)
            self.treated[new_patients] = True
        if len(under_treatment):
            self.product.administer(sim, under_treatment)

        self.results.n_started_tr[sim.t.ti] = newly_treated
        self.results.n_treated[sim.t.ti] = all_treated

        # Check if fully cleared
        treated = ss.uids.cat(new_patients, under_treatment)
        cleared_uids = treated.intersect((sim.people.typhoid.infectiousness < 0).uids)
        if len(cleared_uids):
            # Infectiousness is set to zero
            sim.people.typhoid.infectiousness[cleared_uids] = 0.0
            # Clear all infected states
            for state in ["prepatent", "acute", "subclinical", "chronic"]:
                sim.people.typhoid.statesdict[state][cleared_uids] = False
            # Reset times
            for state in [
                "ti_prepatent",
                "ti_acute",
                "ti_seek_trtment",  # only relevant if the agent was seeking
                "ti_subclinical",
                "ti_chronic",
                "ti_dead",
            ]:
                sim.people.typhoid.statesdict[state][cleared_uids] = np.nan
            # Set them to recovered
            sim.people.typhoid.statesdict["recovered"][cleared_uids] = True
            sim.people.typhoid.statesdict["ti_recovered"][cleared_uids] = sim.t.ti
            sim.people.typhoid.statesdict["ti_susceptible"][cleared_uids] = sim.t.ti + 1
            # Refresh disease result counts
            sim.people.typhoid.update_results()
        return

    def get_eligible(self, sim):
        """
        Return newly infected but untreated, plus ongoing infected under treatment.
        """
        if self.eligibility is not None:
            return self.eligibility(sim)

        infected_uids = (sim.people.typhoid.infected).uids
        under_treatment = (sim.people.infection_clearence.treated).uids
        untreated = (~sim.people.infection_clearence.treated).uids
        old_patients = infected_uids.intersect(under_treatment)
        new_patients = infected_uids.intersect(untreated)
        return new_patients, old_patients


##############################################################################
# Diagnostics
##############################################################################


class base_test(ss.Intervention):
    """
    Generic testing intervention.

    By default, it looks for chronic carriers (typhoid.chronic). Then it
    tests them with probability prob_t. If tested and they're infected,
    a test-dist with probability prob_tp is used to see if they're positive.

    Implementation details:
      - define coverage distribution, define test-dist
      - apply each day, for carriers, with coverage prob
      - if infected, test-dist decides if positive
      - store new_tested, new_positive, positivity
    """

    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None,
                 eligibility_kwargs=None, **kwargs):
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
        self.results += ss.Result(
            name='new_positive',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label="New positive"
        )
        self.results += ss.Result(
            name='new_tested',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=int,
            label="New tested"
        )
        self.results += ss.Result(
            name='positivity',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float,
            label="Positivity"
        )
        if self.eligibility is None:
            self.eligibility = self.check_eligibility
        return

    def apply(self, sim):
        self.check_still_positive(sim)
        eligible_uids = self._eligibility(sim)

        self.coverage_dist.set(p=self.prob_t)
        self.test_dist.set(p=self.prob_tp)

        tested_uids = self.coverage_dist.filter(eligible_uids)
        infected_uids = sim.people.typhoid.infected.uids
        are_pos_uids = ss.uids(np.intersect1d(infected_uids, tested_uids))
        tested_pos_uids = self.test_dist.filter(are_pos_uids)

        self.tested[tested_uids] = True
        self.positive[tested_pos_uids] = True
        self.ti_tested[tested_uids] = sim.t.ti
        self.ti_positive[tested_pos_uids] = sim.t.ti

        nt = len(tested_uids)
        np_ = len(tested_pos_uids)
        self.results.new_tested[sim.t.ti] = nt
        self.results.new_positive[sim.t.ti] = np_
        self.results.positivity[sim.t.ti] = sc.safedivide(np_, nt)
        return tested_uids

    def check_still_positive(self, sim):
        # If no longer infected, reset them to negative
        not_infected_uids = (~sim.people.typhoid.infected).uids
        self.positive[not_infected_uids] = False
        return

    def check_eligibility(self, sim):
        """By default, test chronic carriers exactly once"""
        chronic_uids = (sim.people.typhoid.chronic & ~self.tested).uids
        return chronic_uids

    def _eligibility(self, sim):
        if callable(self.eligibility) and self.eligibility_kwargs is not None:
            return self.eligibility(sim, **self.eligibility_kwargs)
        elif callable(self.eligibility) and self.eligibility_kwargs is None:
            return self.eligibility(sim)
        else:
            return self.eligibility


##############################################################################
# Environmental Interventions
##############################################################################


class WASH(ss.Intervention):
    """
    Base class for environmental interventions, e.g. sanitation, or
    any that modifies the environment/pool or a parameter used in
    environment-based transmission. Typically changes the associated
    environment param by a factor determined by patterns/time.

    Subclasses: see examples:
        - shedding_reduction
        - environmental_exposure_reduction
        - environmental_trapezoidal_modulation
        ...
    """

    def __init__(self, start_year=None, dur=None, efficacy=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start = start_year
        self.dur = dur
        self.efficacy_pattern = efficacy  # A pattern or numeric
        self.efficacy = None
        self.end = None
        self.time = None
        self.ti = 0
        self.target_baseline = None
        self.target_attr_path = None
        self.target_attr = None
        self.results = ss.ndict()
        return

    def init_pre(self, sim):
        super().init_pre(sim)
        # Instead of sim.pars['start'], use new sim.pars.start
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        # Build a time array
        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results += ss.Result(
            name='efficacy',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float
        )
        self.results += ss.Result(
            name='effective_value',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float
        )

        # Convert a number -> a pattern if needed
        if self.efficacy_pattern is None:
            raise ValueError('No efficacy value or pattern specified')
        if sc.isnumber(self.efficacy_pattern):
            self.efficacy_pattern = Pattern("efficacy", pars={'efficacy': self.efficacy_pattern})
        return

    def _get_target_baseline(self, sim):
        """Helper to fetch the baseline param from the sim."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        return getattr(attr, target_attr)

    def _set_target_val_par(self, sim, val):
        """Helper to set the final param in sim."""
        attr = sim
        for attr_name in self.target_attr_path[:-1]:
            attr = getattr(attr, attr_name)
        target_attr = self.target_attr_path[-1]
        setattr(attr, target_attr, val)
        return

    def apply(self, sim):
        # By default, do nothing except store the baseline
        self.results.effective_value[sim.t.ti] = self.target_baseline
        if sim.t.now('year') >= self.start and len(self.time):
            self.efficacy = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            new_val = (1.0 - self.efficacy) * self.target_baseline
            self._set_target_val_par(sim, new_val)
            self._update_results(sim)
            self.ti += 1
        return

    def _update_results(self, sim):
        self.results.efficacy[sim.t.ti] = self.efficacy
        self.results.effective_value[sim.t.ti] = (1.0 - self.efficacy) * self.target_baseline
        return


class shedding_reduction(WASH):
    """
    E.g. latrines or sewage disposal. Reduces daily shedding amounts.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'pars',
            'transmission',
            'shedding_rate'
        ]
        self.target_baseline = self._get_target_baseline(sim)
        return

    def apply(self, sim):
        super().apply(sim)
        return


class environmental_exposure_reduction(WASH):
    """
    E.g. reduce frequency of exposure. Modifies the lam param in
    exposure2env_rate.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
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

    def apply(self, sim):
        super().apply(sim)
        return


class environmental_trapezoidal_modulation(WASH):
    """
    E.g. changes rel_trans param in environment.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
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
        self.results.effective_value[sim.t.ti] = self.target_baseline
        if sim.t.now('year') >= self.start and len(self.time):
            time_days = sim.t.now('year') * days_per_year
            self.efficacy = self.efficacy_pattern(time_days)
            self.ti += 1
        new_val = self.efficacy * self.target_baseline
        self._set_target_val_par(sim, new_val)
        self._update_results(sim)
        return

    def _update_results(self, sim):
        self.results.efficacy[sim.t.ti] = self.efficacy
        self.results.effective_value[sim.t.ti] = self.efficacy * self.target_baseline
        return


class environmental_cleanup(WASH):
    """
    E.g. directly reduce CFU in environment by a proportion.
    """
    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'demographics',
            'environmentalpool',
            'sv',
            'cfu_conc'
        ]
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.start and len(self.time):
            eff = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            # We interpret cfu_conc at sim.t.ti-1
            # This line is more conceptual since
            # 'cfu_conc' might be an array.
            idx = sim.t.ti - 1
            if idx >= 0:
                attr = sim
                for attr_name in self.target_attr_path[:-1]:
                    attr = getattr(attr, attr_name)
                arr_name = self.target_attr_path[-1]
                val = getattr(attr, arr_name)[idx]
                new_val = (1.0 - eff) * val
                getattr(attr, arr_name)[idx] = new_val
            self.results.efficacy[self.ti] = eff
            self.ti += 1
        return


class behavioral_change(WASH):
    """
    E.g. handwashing reduces the agent's relative susceptibility.
    """

    def init_pre(self, sim):
        super().init_pre(sim)
        self.target_attr_path = [
            'diseases',
            'typhoid',
            'rel_sus'
        ]
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.start and len(self.time):
            eff = self.efficacy_pattern(self.time[0])
            self.time = self.time[1:]
            val = self._get_target_baseline(sim)
            self._set_target_val_par(sim, (1.0 - eff) * val)
            self.results.efficacy[self.ti] = eff
            self.ti += 1
        return


class environmental_seasonality(ss.Intervention):
    """
    Increases CFUs in environment by some pattern each day.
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
        # Instead of sim.pars['start'], do sim.pars.start
        if self.start is None:
            self.start = sim.pars.start
        if self.dur is None:
            self.dur = sim.pars.stop - sim.pars.start

        self.time = sc.inclusiverange(0, self.dur, sim.pars.dt)
        self.results += ss.Result(
            name='seasonal_cfu',
            shape=sim.t.npts,
            timevec=sim.t.timevec,
            dtype=float,
            label="Seasonal CFUs"
        )
        self.initialized = True
        return

    def apply(self, sim):
        if sim.t.now('year') >= self.start and len(self.time):
            seasonal_cfu = self.pattern(self.time[0])
            self.time = self.time[1:]

            envpool = sim.demographics['environmentalpool']
            idx = sim.t.ti - 1
            if idx >= 0:
                old_val = envpool.sv.cfu_conc[idx] * envpool.pars.volume
                envpool.sv.cfu_conc[idx] = (old_val + seasonal_cfu) / envpool.pars.volume

            self.results.seasonal_cfu[self.ti] = seasonal_cfu
            self.ti += 1
        return


##############################################################################
# Products
##############################################################################


class infectiousness_redux(ss.Product):
    """
    Simple product that multiplies (reduces) infectiousness by `multiplier`.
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
    Improves clearance of infectiousness by some fraction per day.
    If it goes negative, it triggers a final cure (handled externally).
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
        # daily fraction is scaled by dt
        rate = (self.pars.clearence_rate / day2year) * sim.pars.dt
        # Infectiousness can't go negative except as a signal
        c = sim.people.typhoid.infectiousness[uids]
        c -= c * rate
        sim.people.typhoid.infectiousness[uids] = c
        return


class vaccination_with_waning(ss.RoutineDelivery):
    """
    A routine vaccination strategy with possible boosters and age restrictions;
    if multiple doses, once the booster is given, a second immunization is set.
    The agent's acquired immunity is updated each step.

    By default, we modify the agent's `typhoid.immunity_acquired` and then
    define `rel_sus = 1 - immunity`.

    Implementation highlights:
     - years adjusted by parent class
     - only vaccinate once if not vaccinated
     - optionally give boosters
     - track partial or repeated doses
     - each day, update agent's acquired immunity by a user function
    """

    def __init__(self, *args, booster_prob=0.0, dose_interval=None, label=None,
                 age_pars=None, debug=False, **kwargs):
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
        # broadcast booster prob
        self.booster_prob = self.booster_prob * np.ones(shape=len(self.prob))

        if self.debug:
            self.results += ss.Result(
                name='immunity',
                shape=(sim.t.npts, sim.pars.n_agents),
                dtype=float,
                label="Acquired immunity over time"
            )
        return

    def age_eligibility(self, sim):
        min_age = self.age_pars.min_age
        max_age = self.age_pars.max_age
        is_eligible = (sim.people.age >= min_age) & (sim.people.age < max_age)
        return is_eligible

    def update_acquired_immunity(self, sim, uids):
        """
        Waning immunity is computed from time of vaccination.

        - imm_peak -> max immunity
        - imm_fixed_dur -> how long it remains at max
        - imm_waning_time -> time to decay from max to 0
        """
        module = sim.diseases.typhoid
        tv = self.t_vaccinated[uids]  # date of vaccination
        av = self.a_vaccinated[uids]  # age at vaccination
        # for older kids, possibly smaller or bigger effect
        max_imm = module.imm_peak(av)
        fixed_imm = module.imm_fixed_dur(av)
        decay = module.imm_waning_time(av)
        # box_exponential is some user-defined function
        cur_year = sim.t.now('year')
        module.immunity_acquired[uids] = np.clip(
            max_imm * tyum.box_exponential(cur_year, tv, fixed_imm, decay),
            a_min=0.0, a_max=1.0
        )
        return

    def apply(self, sim):
        vaccinated_uids = self.vaccinated.uids
        current_year = sim.t.now('year')

        if current_year >= self.start_year and current_year <= self.end_year:
            self.t_to_booster[self.t_to_booster > 0.0] -= sim.pars.dt
            ti = sc.findinds(self.timepoints, sim.t.ti)[0]  # pick correct coverage index
            prob = self.prob[ti]
            # 1) first doses
            is_eligible = self.check_eligibility(sim)
            not_yet_vax = ~self.vaccinated
            is_eligible_not_vax = (is_eligible) & (not_yet_vax)

            self.coverage_dist.set(p=prob)
            new_accept_uids = self.coverage_dist.filter(is_eligible_not_vax)
            if len(new_accept_uids):
                self.vaccinated[new_accept_uids] = True
                self.t_vaccinated[new_accept_uids] = current_year
                self.a_vaccinated[new_accept_uids] = sim.people.age[new_accept_uids]
                self.n_doses[new_accept_uids] = 1
                self.t_to_booster[new_accept_uids] = self.dose_interval

            # 2) boosters
            booster_prob = self.booster_prob[ti]
            if booster_prob > 0.0:
                is_eligible_booster = (
                    self.vaccinated &
                    (self.n_doses == 1) &
                    (self.t_to_booster <= 0.0)
                )
                self.coverage_dist.set(p=booster_prob)
                wanted_booster = self.coverage_dist.filter(is_eligible_booster)
                if len(wanted_booster):
                    self.t_vaccinated[wanted_booster] = current_year
                    self.a_vaccinated[wanted_booster] = sim.people.age[wanted_booster]
                    self.t_to_booster[wanted_booster] = np.inf
                    self.n_doses[wanted_booster] += 1

            vaccinated_uids = self.vaccinated.uids

        # 3) update immunity
        self.update_acquired_immunity(sim, vaccinated_uids)
        sim.diseases.typhoid.rel_sus[vaccinated_uids] = 1.0 - sim.diseases.typhoid.immunity_acquired[vaccinated_uids]

        if self.debug:
            # store immunity over time
            self.results.immunity[ti, :] = sim.diseases.typhoid.immunity_acquired[:]
        return vaccinated_uids


##############################################################################
# Example Vaccine Products
##############################################################################


class blocking_vaccine(ss.Product):
    """
    "Acquisition-blocking" vaccine.

    If leaky=True, reduce rel_sus by `efficacy` each time.
    If leaky=False, each agent has `efficacy` chance to become fully protected,
    i.e. sets rel_sus=0 for that agent.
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
            # prob that it "takes"
            took = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))  # already sub
            people.typhoid.rel_sus[uids] *= took
        return


class typhoid_vaccine(ss.Vx):
    """
    Another type of vaccine product for Typhoid. Similar approach. Demonstrates
    how "vx" might be used.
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
        # If leaky, multiply rel_sus by 1-efficacy
        # If all/nothing, random subset are fully protected
        if self.pars.leaky:
            people.typhoid.rel_sus[uids] *= (1 - self.pars.efficacy)
        else:
            took = np.random.binomial(1, 1 - self.pars.efficacy, len(uids))
            people.typhoid.rel_sus[uids] *= took
        return