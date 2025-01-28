import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # Particle class that stores temperature, initialized to zero.
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # Particle class that stores temperature, written only once.
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Kernel function to sample temperature from the field.
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Kernel function to sample velocity from the fields.
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # Do something with u, v if needed (currently just reading them).


def main():
    # Download the example dataset for the Peninsula test
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")

    # Build a FieldSet from the (pre-generated) dataset with an extra temperature field T
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Set up some particle initial conditions
    npart = 10
    lonvals = 3000.0 * np.ones(npart)
    latvals = np.linspace(3000, 45000, npart, dtype=np.float32)
    # Here, we create an array of initial times spaced by 2 hours
    timevals = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Part 1: Sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lonvals,
        lat=latvals,
        time=timevals,
    )

    # Execute the sampling kernel once at the start (dt=0), just to record the initial temperature.
    sample_kernel = pset.Kernel(SampleT)
    pset.execute(sample_kernel, dt=0)

    # Now let the particles move through the flow (AdvectionRK4) AND sample temperature at each timestep.
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Part 2: Show how to sample velocity fields
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lonvals,
        lat=latvals,
        time=timevals,
    )
    # If we only want to sample once at the current positions:
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()