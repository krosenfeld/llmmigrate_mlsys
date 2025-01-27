
import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Use the simplified access form in Parcels 3.x
    particle.temperature = fieldset.T[particle]


def SampleVel(particle, fieldset, time):
    # Demonstrates how to retrieve velocity
    u, v = fieldset.UV[particle]


def main():
    # Download example dataset folder (contains peninsulaU.nc, peninsulaV.nc, peninsulaT.nc)
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")

    # Construct the fieldset using from_netcdf
    filenames = {
        "U": f"{example_dataset_folder}/peninsulaU.nc",
        "V": f"{example_dataset_folder}/peninsulaV.nc",
        "T": f"{example_dataset_folder}/peninsulaT.nc",
    }
    variables = {"U": "U", "V": "V", "T": "T"}
    dimensions = {"lon": "x", "lat": "y", "time": "time"}

    fieldset = parcels.FieldSet.from_netcdf(
        filenames,
        variables,
        dimensions,
        allow_time_extrapolation=True,
    )

    # Particle initial locations and times
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # -------------------
    # Sampling temperature
    # -------------------

    # Create a ParticleSet using a custom particle class
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Cast SampleT into a Parcels Kernel
    sample_kernel = pset.Kernel(SampleT)

    # First execution: record initial temperature state
    pset.execute(sample_kernel, dt=0)

    # Now sample temperature along AdvectionRK4 trajectories
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # -------------------
    # Sampling velocities
    # -------------------

    # Create a ParticleSet without the extra variable
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Sample the velocity field once
    pset.execute(SampleVel)


if __name__ == "__main__":
    main()
