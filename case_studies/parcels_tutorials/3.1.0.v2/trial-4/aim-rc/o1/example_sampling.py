"""Refactored example script demonstrating how to sample Fields (velocity and temperature)
in Parcels. Shows creation of a custom Particle class and execution using 
kernels that sample different Fields from a FieldSet.
"""

import numpy as np
from datetime import timedelta
import parcels


class SampleParticleInitZero(parcels.JITParticle):
    """Particle class that initializes 'temperature' to zero."""
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """Particle class that initializes 'temperature' to zero and writes it only once."""
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """Kernel that samples the temperature field at the particle's location,
    storing the result in the 'temperature' variable."""
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """Kernel that samples the velocity field at the particle's location
    (u, v) = fieldset.UV, but does not store them."""
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # This kernel just accesses the fields; no changes to the particle.


def main():
    """Main function to demonstrate sampling of Fields (velocity, temperature) using Parcels."""

    # Download and load a small example fieldset (Peninsula_data).
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},  # Add the temperature field
        allow_time_extrapolation=True,
    )

    # Define initial particle locations and release times.
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # First example: sampling the temperature.
    # Create a ParticleSet with a custom Particle class that has 'temperature' set to zero initially.
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    # Create a kernel that samples temperature.
    sample_kernel = pset.Kernel(SampleT)

    # Execute the kernel at time=0 to record initial temperature values.
    pset.execute(sample_kernel, dt=0)

    # Now advect the particles and keep sampling temperature along their trajectory.
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Second example: sampling the velocity only once (no time iteration),
    # purely to demonstrate field access with no data storage.
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()