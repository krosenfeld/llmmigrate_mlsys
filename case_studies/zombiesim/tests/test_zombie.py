"""
MODULE='../2.1.1/mig_human' pytest test_zombie.py -pytest-json-report --json-report-file=report.json
MODULE='../2.1.1/aim_sc/gpt-4o-mini' pytest test_zombie.py

# MODULE='../2.1.1/mig_human' pytest --cov='.' --cov-report=term-missing --cov-report=json:coverage.json
"""

import pytest
import starsim as ss
import sciris as sc
import pandas as pd
import numpy as np

import os, sys

sys.path.append(os.getenv("MODULE"))
from zombie import *
from utils import *


def test_zombie_init():
    # Initialize a Zombie object
    zombie_pars = dict(
        init_prev=0.03,
        beta={"random": ss.beta(0.05), "maternal": ss.beta(0.5)},
        p_fast=ss.bernoulli(p=0.1),
        p_death_on_zombie_infection=ss.bernoulli(p=0.25),
        p_symptomatic=ss.bernoulli(p=1.0),
    )
    Zombie(zombie_pars)


def test_zombie_states():
    # Initialize a Zombie object
    zombie = Zombie()

    # Check if the states are correctly initialized
    assert isinstance(zombie.fast, ss.BoolArr), "Fast state should be a BoolArr"
    assert isinstance(zombie.symptomatic, ss.BoolArr), (
        "Symptomatic state should be a BoolArr"
    )
    assert isinstance(zombie.ti_slow, ss.FloatArr), (
        "Time index of changing from fast to slow should be a FloatArr"
    )


def test_death_zombies_init():
    # Configure and create demographic modules
    death_pars = dict(
        death_rate=15,  # per 1,000
        p_zombie_on_natural_death=ss.bernoulli(p=0.2),
    )
    deaths = DeathZombies(**death_pars)


def test_kill_zombies_init():
    # Create an intervention that kills symptomatic zombies
    interventions = KillZombies(year=2024, rate=0.1)


def test_sim_init():
    people = ss.People(n_agents=5_000)  # People, as before

    # Configure and create an instance of the Zombie class
    zombie_pars = dict(
        init_prev=0.03,
        beta={"random": ss.beta(0.05), "maternal": ss.beta(0.5)},
        p_fast=ss.bernoulli(p=0.1),
        p_death_on_zombie_infection=ss.bernoulli(p=0.25),
        p_symptomatic=ss.bernoulli(p=1.0),
    )
    zombie = Zombie(zombie_pars)

    # We create two network layers, random and maternal
    networks = [
        ss.RandomNet(n_contacts=ss.poisson(lam=choose_degree)),
        ss.MaternalNet(),
    ]

    # Configure and create demographic modules
    death_pars = dict(
        death_rate=15,  # per 1,000
        p_zombie_on_natural_death=ss.bernoulli(p=0.2),
    )
    deaths = DeathZombies(**death_pars)
    births = ss.Pregnancy(fertility_rate=175)  # per 1,000 women 15-49 annually
    demog = [births, deaths]

    # Create an intervention that kills symptomatic zombies
    interventions = KillZombies(year=2024, rate=0.1)

    # And finally bring everything together in a sim
    sim_pars = dict(start=2024, stop=2040, dt=0.5, verbose=0)
    sim = ss.Sim(
        sim_pars,
        people=people,
        diseases=zombie,
        networks=networks,
        demographics=demog,
        interventions=interventions,
    )


def test_sim_run():
    people = ss.People(n_agents=5_000)  # People, as before

    # Configure and create an instance of the Zombie class
    zombie_pars = dict(
        init_prev=0.03,
        beta={"random": ss.beta(0.05), "maternal": ss.beta(0.5)},
        p_fast=ss.bernoulli(p=0.1),
        p_death_on_zombie_infection=ss.bernoulli(p=0.25),
        p_symptomatic=ss.bernoulli(p=1.0),
    )
    zombie = Zombie(zombie_pars)

    # We create two network layers, random and maternal
    networks = [
        ss.RandomNet(n_contacts=ss.poisson(lam=choose_degree)),
        ss.MaternalNet(),
    ]

    # Configure and create demographic modules
    death_pars = dict(
        death_rate=15,  # per 1,000
        p_zombie_on_natural_death=ss.bernoulli(p=0.2),
    )
    deaths = DeathZombies(**death_pars)
    births = ss.Pregnancy(fertility_rate=175)  # per 1,000 women 15-49 annually
    demog = [births, deaths]

    # Create an intervention that kills symptomatic zombies
    interventions = KillZombies(year=2024, rate=0.1)

    # And finally bring everything together in a sim
    sim_pars = dict(start=2024, stop=2040, dt=0.5, verbose=0)
    sim = ss.Sim(
        sim_pars,
        people=people,
        diseases=zombie,
        networks=networks,
        demographics=demog,
        interventions=interventions,
    )

    # Run the sim and plot results
    sim.run()


def test_scens():
    scens = {
        "Default assumptions": {},
        "More fast zombies": {"zombie_pars": dict(p_fast=ss.bernoulli(p=0.75))},
        "Fast-->Slow zombies": {
            "zombie_pars": dict(
                p_fast=ss.bernoulli(p=0.75), dur_fast=ss.weibull(c=2, scale=2)
            )
        },
        "Finite infectious period": {
            "zombie_pars": dict(dur_inf=ss.normal(loc=5, scale=2))
        },
        "All zombies asymptomatic": {
            "zombie_pars": dict(p_symptomatic=ss.bernoulli(p=0))
        },
        "Less death on zombie infection": {
            "zombie_pars": dict(p_death_on_zombie_infection=ss.bernoulli(p=0.10))
        },
        "More zombies on natural death": {
            "death_pars": dict(p_zombie_on_natural_death=ss.bernoulli(p=0.5))
        },
        "REALLY BAD": {
            "zombie_pars": dict(
                p_fast=ss.bernoulli(p=1.0),
                p_symptomatic=ss.bernoulli(p=0),
                p_death_on_zombie_infection=ss.bernoulli(p=0.50),
            ),
            "death_pars": dict(p_zombie_on_natural_death=ss.bernoulli(p=1.0)),
        },
    }

    def run_zombies(
        scen, rand_seed, zombie_pars=None, death_pars=None, intvs=[], **kwargs
    ):
        people = ss.People(n_agents=5_000)  # People

        # Zombies
        zombie_defaults = dict(
            init_prev=0.03,
            beta={"random": ss.beta(0.05), "maternal": ss.beta(0.5)},
            p_fast=ss.bernoulli(p=0.1),
            p_death_on_zombie_infection=ss.bernoulli(p=0.25),
            p_symptomatic=ss.bernoulli(p=1.0),
        )
        zombie_pars = sc.mergedicts(
            zombie_defaults, zombie_pars
        )  # Override defaults with user-specified parameters
        zombie = Zombie(zombie_pars)

        # Networks
        networks = [
            ss.RandomNet(n_contacts=ss.poisson(lam=choose_degree)),
            ss.MaternalNet(),
        ]

        # Deaths
        death_defaults = dict(
            death_rate=15,  # per 1,000 per year
            p_zombie_on_natural_death=ss.bernoulli(p=0.2),
        )
        death_pars = sc.mergedicts(death_defaults, death_pars)
        deaths = DeathZombies(**death_pars)

        # Births
        births = ss.Pregnancy(fertility_rate=175)  # per 1,000 women 15-49 per year
        demog = [births, deaths]

        # Interventions
        interventions = KillZombies(year=2024, rate=0.1)
        interventions = [interventions] + sc.promotetolist(
            intvs
        )  # Add interventions passed in

        # Create and run the simulation
        sim_pars = dict(
            start=2024, stop=2040, dt=0.5, rand_seed=rand_seed, label=scen, verbose=0
        )
        sim = ss.Sim(
            sim_pars,
            people=people,
            diseases=zombie,
            networks=networks,
            demographics=demog,
            interventions=interventions,
        )
        sim.run()

        # Package results
        df = pd.DataFrame(
            {
                "Year": sim.timevec,
                "Population": sim.results.n_alive,
                "Humans": sim.results.n_alive - sim.results.zombie.n_infected,
                "Zombies": sim.results.zombie.n_infected,
                "Zombie Prevalence": sim.results.zombie.prevalence,
                "Congential Zombies (cum)": sim.results.zombie.cum_congenital,
                "Zombie-Cause Mortality": sim.results.zombie.cum_deaths,
            }
        )
        df["rand_seed"] = rand_seed
        df["Scen"] = scen
        for key, val in kwargs.items():
            df[key] = val

        return df

    # Now run all the scenarios, repeating each configuration 1 times (removed parallelization)
    n_repeats = 1

    results = []
    cfgs = []

    for skey, scen in scens.items():
        for rand_seed in range(n_repeats):
            cfgs.append({"scen": skey, "rand_seed": rand_seed} | scen)

    print(f"Running {len(cfgs)} zombie simulations...")
    T = sc.tic()
    results += sc.parallelize(run_zombies, iterkwargs=cfgs, serial=True)
    print(f"Completed in {sc.toc(T, output=True):.1f}s")


def test_zombie_vaccine_init():
    # Create a vaccine product and campaign delivery
    antizombie_vx = zombie_vaccine(efficacy=0.95)
    vx_intv = ss.campaign_vx(
        product=antizombie_vx,
        years=[2028],  # Campaign year
        prob=[0.6],  # Campaign coverage
    )


def test_sim_vaccine_run():
    zombie = Zombie()

    # Create a vaccine product and campaign delivery
    antizombie_vx = zombie_vaccine(efficacy=0.95)
    vx_intv = ss.campaign_vx(
        product=antizombie_vx,
        years=[2028],  # Campaign year
        prob=[0.6],  # Campaign coverage
    )

    # Interventions
    interventions = KillZombies(year=2024, rate=0.1)
    interventions = [interventions, vx_intv]
    # Create and run the simulation
    sim_pars = dict(start=2024, stop=2040, dt=0.5)
    sim = ss.Sim(
        sim_pars,
        diseases=zombie,
        interventions=interventions,
    )
    sim.run()

def test_zombie_connector_init():
    connector = (
        ZombieConnector()
    )  # Interaction between slow and fast zombies (full cross protection)

def test_zombie_connector():
    # Start with parameters for slow zombies
    slow_zombie_pars = dict(
        init_prev=0.03,
        p_fast=ss.bernoulli(p=0),  # <--- Notice NONE are fast
        p_death_on_zombie_infection=ss.bernoulli(p=0.25),
        p_symptomatic=ss.bernoulli(p=1.0),
    )
    slow_zombie = Zombie(slow_zombie_pars, name="slow_zombie")

    # Now create fast zombies
    fast_zombie_pars = slow_zombie_pars.copy()
    fast_zombie_pars["p_fast"] = ss.bernoulli(p=1)  # <-- Notice ALL are fast
    fast_zombie = Zombie(fast_zombie_pars, name="fast_zombie")

    zombies = [fast_zombie, slow_zombie]
    connector = (
        ZombieConnector()
    )  # Interaction between slow and fast zombies (full cross protection)

    sim_pars = dict(start=2024, stop=2040, dt=0.5, verbose=0)
    sim = ss.Sim(
        sim_pars,
        diseases=zombies,
        connectors=connector,
    )
    sim.run()

if __name__ == "__main__":
    pytest.main()
