
# Updated base classes and imports
import starsim as ss
from starsim.core import Intervention, Results
from starsim.utils import bernoulli

class acute_treatment(Intervention):
    def __init__(self, product=None, prob=1.0, eligibility=None, **kwargs):
        super().__init__(**kwargs)
        self.prob = ss.utils.promotetoarray(prob)
        self.eligibility = eligibility
        self.product = product
        self.coverage_dist = bernoulli(p=self.prob)
        self.treated = ss.arrays.BoolArray('treated')
        self.results = Results()

    def initialize(self, sim):
        super().initialize(sim)
        self.results.add('n_treated', sim.npts, dtype=int)
        return

    def apply(self, sim):
        new_candidates = self.get_eligible(sim) 
        receive_uids = self.coverage_dist.filter(new_candidates)
        newly_treated = len(receive_uids)
        
        if newly_treated:
            self.product.apply(sim.people, receive_uids)
            self.treated[receive_uids] = True
            
        self.results['n_treated'][sim.t] = newly_treated
        return

class typhoid_vaccine(ss.Vx):
    def __init__(self, pars=None, **kwargs):
        super().__init__(**kwargs)
        self.pars = ss.Pars(efficacy=0.9, leaky=True)
        self.pars.update(pars)
        
    def apply(self, people, inds):
        if self.pars.leaky:
            people.rel_sus[inds] *= (1 - self.pars.efficacy)
        else:
            people.rel_sus[inds] *= ss.utils.binomial_filter(1 - self.pars.efficacy, len(inds))
        return
