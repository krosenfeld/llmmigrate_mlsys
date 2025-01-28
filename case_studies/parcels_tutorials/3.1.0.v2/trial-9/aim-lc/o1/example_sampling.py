"""Refactored code for compatibility with the newer Parcels library while maintaining the original structure and functionality."""

import numpy as np
from datetime import timedelta
import parcels


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # This kernel is only meant to show how to sample velocity at a particle's position.


def main():
    # 1) Download and load velocity and temperature fields from the example dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # 2) Create some initial particle positions/initial times
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # 3) Create a ParticleSet to sample the temperature field
    pset_temp = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # 4) Define a kernel for sampling temperature, then execute once without advection
    sample_kernel = pset_temp.Kernel(SampleT)
    pset_temp.execute(sample_kernel, runtime=timedelta(0), dt=timedelta(0))

    # 5) Now advect the particles, sampling temperature at each timestep
    pset_temp.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 6) Show how to sample velocity (U, V) at a particle's position
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Execute just once (no time progression) to get immediate velocity sampling
    pset_vel.execute(SampleVel, runtime=timedelta(0), dt=timedelta(0))


if __name__ == "__main__":
    main()