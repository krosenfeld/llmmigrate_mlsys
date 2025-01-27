import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # In the newer Parcels versions, accessing fields should be done explicitly by indexing with
    # time, depth, lat, and lon (or by the convenience method with the particle as argument, if enabled).
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Likewise, explicitly index the fieldset for U, V.
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # Do something with u, v if desired (e.g., store or compute other fields).


def main():
    # Download and load velocity and temperature fields. This uses a sample dataset from
    # the "Peninsula_data" example in Parcels.
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Particle locations and initial time
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # -------------------------------------------------------------------------
    # Part 1: Sample the temperature field
    # -------------------------------------------------------------------------
    # Create a ParticleSet using the custom pclass that has a temperature variable initialised to 0
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Create a kernel from the SampleT function
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sample kernel once at initial positions (no advection, dt=0)
    pset.execute(sample_kernel, runtime=timedelta(seconds=0), dt=timedelta(seconds=0))

    # Now sample the temperature while advecting the particles for 30 hours
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # -------------------------------------------------------------------------
    # Part 2: Sample the velocity field
    # -------------------------------------------------------------------------
    # Re-initialise a new ParticleSet without the temperature variable
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Execute the SampleVel kernel once, purely to demonstrate velocity sampling
    pset.execute(SampleVel, runtime=timedelta(seconds=0), dt=timedelta(seconds=0))


if __name__ == "__main__":
    main()