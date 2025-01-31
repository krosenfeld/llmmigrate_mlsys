"""
Illustrative plot for Typhoidsim
"""

"""
Run a basic Typhoid simulation without any interventions.
"""
import sciris as sc
import starsim as ss
import typhoidsim as ty

# Define the parameters
# TODO: use units of days
pars = sc.objdict(
    start='2000-01-01',       # Starting year
    dur=2.0,      # Number of days to simulate
    dt=1.0/365.0,     # Timestep of 1 day, expressed in years
    verbose=1,        # Print details of the run
    rand_seed=2,      # Set a non-default seed
)

# Disease
typhoid = ty.Typhoid()

# Population
ppl = ss.People(10_000)

# Person-to-person interactions
network = ss.RandomNet({'n_contacts': ss.poisson(lam=0.18)})   # lam represents the average number of daily exposures

# Run
sim = ss.Sim(
    pars=pars,
    networks=network,
    diseases=typhoid,
)
sim.run()

#%% Plot
sc.options(dpi=200)
keys = ['typhoid_n_susceptible', 'typhoid_n_infected', 'typhoid_n_acute', 'typhoid_n_chronic']
fig = sim.plot(keys, fig_kw=dict(figsize=(4,3)), show_module=False)
sc.figlayout()
sc.savefig('typhoidsim-example.png')
