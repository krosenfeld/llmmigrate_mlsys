
# Updated imports
import numpy as np
import sciris as sc 
import starsim as ss

# Base test class refactored example
class base_test(ss.Intervention):
    """Base diagnostic test class"""
    
    def __init__(self, prob_t=1.0, prob_tp=1.0, eligibility=None, eligibility_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.prob_t = sc.promotetoarray(prob_t)
        self.prob_tp = sc.promotetoarray(prob_tp)
        self.eligibility = eligibility
        self.eligibility_kwargs = eligibility_kwargs
        
        # Updated array handling
        self.tested = ss.Array('tested', dtype=bool)
        self.positive = ss.Array('positive', dtype=bool) 
        self.ti_tested = ss.Array('ti_tested', dtype=float)
        self.ti_positive = ss.Array('ti_positive', dtype=float)
        
        # Updated distributions
        self.coverage_dist = ss.Distribution('bernoulli', p=self.prob_t)
        self.test_dist = ss.Distribution('bernoulli', p=self.prob_tp)

    def initialize(self, sim):
        super().initialize(sim)
        # Updated results handling
        self.results.new_positive = ss.Result('new_positive', sim.npts)
        self.results.new_tested = ss.Result('new_tested', sim.npts)
        self.results.positivity = ss.Result('positivity', sim.npts)
        
        if self.eligibility is None:
            self.eligibility = self.check_eligibility

    def apply(self, sim):
        self.check_still_positive(sim)
        eligible = self._get_eligible(sim)
        tested = self.coverage_dist.apply(eligible)
        
        # Updated array operations
        infected = sim.people.get_state('infected')
        are_positive = tested & infected
        test_positive = self.test_dist.apply(are_positive)
        
        # Update states
        self.tested[tested] = True
        self.positive[test_positive] = True
        self.ti_tested[tested] = sim.t
        self.ti_positive[test_positive] = sim.t
        
        # Record results
        self.results.new_tested[sim.t] = len(tested)
        self.results.new_positive[sim.t] = len(test_positive)
        self.results.positivity[sim.t] = sc.safedivide(len(test_positive), len(tested))

# Vaccination class refactored example        
class vaccination_with_waning(ss.Intervention):
    """Vaccination with waning immunity"""
    
    def __init__(self, prob=1.0, booster_prob=0.0, dose_interval=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = sc.promotetoarray(prob)
        self.booster_prob = sc.promotetoarray(booster_prob)
        self.dose_interval = dose_interval
        
        # Updated array handling
        self.vaccinated = ss.Array('vaccinated', dtype=bool)
        self.t_vaccinated = ss.Array('t_vaccinated', dtype=float, default=np.nan)
        self.n_doses = ss.Array('n_doses', dtype=int)
        
        # Updated distribution
        self.coverage_dist = ss.Distribution('bernoulli')

    def initialize(self, sim):
        super().initialize(sim)
        self.results.immunity = ss.Result('immunity', shape=(sim.npts, sim.n))
