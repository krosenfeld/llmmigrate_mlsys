import sciris as sc
import starsim as ss
import typhoidsim as ty

def test_init_sim():
    diseases = [ty.Typhoid()]
    sim = ss.Sim(diseases=diseases)

def test_init_disease():
    disease = ty.Typhoid()

if __name__ == '__main__':
    test_init_sim()
    print('Done.')