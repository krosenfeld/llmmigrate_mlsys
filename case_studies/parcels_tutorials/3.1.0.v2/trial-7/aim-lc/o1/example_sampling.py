import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[particle]  # Example velocity field sampling


def main():
    # Download and load fields from the example Peninsula dataset.
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Define particle initial positions and times.
    npart = 10
    lon = 3000.0 * np.ones(npart)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create a ParticleSet to sample the temperature field.
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # First, record the initial temperature values by running only the sampling kernel once (dt=0).
    sample_kernel = pset.Kernel(SampleT)
    pset.execute(sample_kernel, dt=0)

    # Next, advect the particles over 30 hours and keep sampling temperature at each timestep.
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Now, demonstrate sampling of a velocity field instead of temperature.
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,  # No temperature variable is needed here.
        lon=lon,
        lat=lat,
        time=time,
    )

    # Calling execute without specifying runtime or dt effectively samples once, at initialization.
    # This can be changed if repeated sampling or advection is needed.
    pset.execute(SampleVel)


if __name__ == "__main__":
    main()