import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # In Parcels 3.x, specifying dtype is recommended to avoid warnings.
    temperature = parcels.Variable("temperature", dtype=np.float32, initial=0.0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", dtype=np.float32, initial=0.0, to_write="once")


def SampleT(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[particle]  # Accessing fieldset velocities (U, V)


def main():
    # Download and set up field data
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    files = {
        "U": f"{example_dataset_folder}/peninsulaU.nc",
        "V": f"{example_dataset_folder}/peninsulaV.nc",
        "T": f"{example_dataset_folder}/peninsulaT.nc",
    }
    variables = {"U": "U", "V": "V", "T": "T"}
    dimensions = {"lon": "x", "lat": "y", "time": "time"}
    fieldset = parcels.FieldSet.from_netcdf(
        files,
        variables,
        dimensions,
        allow_time_extrapolation=True,
    )

    # Particle initial conditions
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # ParticleSet for sampling temperature
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Casting the SampleT function to a kernel
    sample_kernel = pset.Kernel(SampleT)

    # Record the initial temperature with a zero-time execute
    pset.execute(sample_kernel, runtime=0, dt=0)

    # Now sample temperature during advection
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Show sampling of velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )
    # Zero-time execution to sample velocity
    pset.execute(SampleVel, runtime=0, dt=0)


if __name__ == "__main__":
    main()
