import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # Declare a float32 variable with an initial value of 0
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # Same as above, but written only once to output
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Sample the temperature field at the particle’s location and time
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Sample velocity fields at the particle’s location and time
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # In this example, we don’t store or use u, v further.


def main():
    # Download and load example data
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Define particle initial locations and times
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create a ParticleSet and sample temperature initially
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time
    )
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sampling kernel once to record initial temperatures
    pset.execute(sample_kernel, dt=0)

    # Now sample temperature during advection/dispersion
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Example: show how to sample velocity fields similarly
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time
    )
    pset.execute(SampleVel)


if __name__ == "__main__":
    main()
