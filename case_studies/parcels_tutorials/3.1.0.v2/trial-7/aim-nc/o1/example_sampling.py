import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # temperature variable, initialized to 0
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # temperature variable, to be written out only once
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Explicit 4D indexing: fieldset.T[time, depth, lat, lon]
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Retrieve u, v at the current particle position (no assignment here)
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]


def main():
    # Download and load the example dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Particle attributes
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Create times in seconds
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create ParticleSet: record initial temperature using SampleParticleInitZero
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # Cast the SampleT function into a Parcels kernel
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sample kernel once to record initial temperatures
    pset.execute(sample_kernel, runtime=0, dt=0)

    # Sample temperature along particle trajectories
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Demonstrate sampling of velocity fields with a new ParticleSet
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Execute the velocity-sampling kernel once (dt=0, runtime=0)
    pset.execute(SampleVel, runtime=0, dt=0)


if __name__ == "__main__":
    main()