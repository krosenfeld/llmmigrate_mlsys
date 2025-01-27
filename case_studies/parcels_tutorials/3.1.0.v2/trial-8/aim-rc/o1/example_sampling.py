import numpy as np
from datetime import timedelta

import parcels


class SampleParticleInitZero(parcels.JITParticle):
    """
    Particle class that sets temperature to zero when initialized.
    """
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """
    Particle class that sets temperature to zero and writes the temperature
    variable only once to the output file.
    """
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """
    Kernel to sample the temperature field 'T' and
    set the particle's 'temperature' variable.
    """
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """
    Kernel to sample the velocity field 'U' and 'V'.
    Demonstrates how to read and store velocity in local variables.
    """
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # This demonstrates sampling. Currently, the velocity is not saved in the particle.


def main():
    # Download and load the example FieldSet from the Peninsula dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    filenames = f"{example_dataset_folder}/peninsula"

    # Create a FieldSet, allowing time extrapolation
    fieldset = parcels.FieldSet.from_parcels(
        filenames,
        extra_fields={"T": "T"},  # Load temperature from the file as field 'T'
        allow_time_extrapolation=True,
    )

    # Define initial positions, times, and the number of particles
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create a ParticleSet to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Create a Kernel from the SampleT function
    sample_kernel = pset.Kernel(SampleT)

    # First, execute only the sampling kernel with dt=0 to record initial temperature
    pset.execute(sample_kernel, dt=0)

    # Next, advect particles and continue sampling temperature along their trajectories
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Create a new ParticleSet for demonstrating velocity sampling
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Execute the velocity-sampling kernel
    # (No advection here; we merely demonstrate reading the U and V fields)
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()