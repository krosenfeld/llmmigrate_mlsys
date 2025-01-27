import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # This particle class has a 'temperature' variable, initialized to zero.
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # This particle class only writes the 'temperature' variable once to the output file.
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Demonstrates sampling a scalar field (temperature), 
    # using explicit indexing with time, depth, lat, lon.
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Demonstrates sampling velocity fields (U, V) with explicit indexing.
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]


def main():
    # Load velocity and temperature fields from the example dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Set up particle initial conditions and times
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Assign each particle a different starting time, 2 hours apart
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Example 1: Sampling the temperature field

    # 1a) Create a ParticleSet whose temperature variable starts at 0
    #     and define a kernel that updates (samples) the temperature.
    pset_temp = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    sample_kernel = pset_temp.Kernel(SampleT)

    # 1b) First execution: sample the temperature at the initial particle locations
    #     (effectively setting the initial temperature).
    pset_temp.execute(sample_kernel, dt=0)

    # 1c) Second execution: advect the particles and continuously sample temperature
    pset_temp.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Example 2: Sampling the velocity field
    # Create another ParticleSet, and execute a kernel that samples velocity once.
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()