
# starsim library

class Vaccination:
    def __init__(self, prob, dose_interval):
        self.prob = prob
        self.dose_interval = dose_interval
        self.vaccinated = False
        self.t_vaccinated = 0
        self.a_vaccinated = 0
        self.n_doses = 0
        self.t_to_booster = np.inf

    def check_eligibility(self, people):
        return (people.age >= 18) & ~(self.vaccinated)

    def administer(self, people, uids):
        self.vaccinated[uids] = True
        self.t_vaccinated[uids] = people.time
        self.a_vaccinated[uids] = people.age[uids]
        self.n_doses[uids] += 1
        self.t_to_booster[uids] = self.dose_interval

class BlockingVaccine:
    def __init__(self, efficacy=1.0):
        self.efficacy = efficacy

    def administer(self, people, uids):
        people.typhoid.susceptibility[uids] -= self.efficacy * people.typhoid.immunity[uids]

class TyphoidVaccine:
    def __init__(self, efficacy=0.9, leaky=True):
        self.efficacy = efficacy
        self.leaky = leaky

    def administer(self, people, uids):
        if self.leaky:
            people.typhoid.rel_sus[uids] *= 1 - self.efficacy
        else:
            people.typhoid.rel_sus[uids] *= np.random.binomial(1, 1 - self.efficacy, len(uids))

class Starsim:
    def __init__(self):
        self.people = People()
        self.diseases = Diseases()
        self.vaccines = {}

    def add_vaccine(self, vaccine_name, vaccine_obj):
        self.vaccines[vaccine_name] = vaccine_obj

    def run_simulation(self):
        # simulation logic here
        pass

class People:
    def __init__(self):
        self.age = np.array([])
        self.time = 0

class Diseases:
    def __init__(self):
        self.typhoid = Typhoid()

class Typhoid:
    def __init__(self):
        self.susceptibility = np.array([])
        self.rel_sus = np.array([])
        self.immunity = np.array([])

# usage example
ss = Starsim()
vaccine = Vaccination(prob=0.5, dose_interval=1)
typhoid_vaccine = TyphoidVaccine(efficacy=0.8)
blocking_vaccine = BlockingVaccine(efficacy=0.7)
ss.add_vaccine("Vaccination", vaccine)
ss.add_vaccine("TyphoidVaccine", typhoid_vaccine)
ss.add_vaccine("BlockingVaccine", blocking_vaccine)
ss.run_simulation()
