
import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # Depending on whether 'to_write="once"' is still needed or supported,
    # you may remove or adjust it. If it is supported, you can keep as-is.
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time, dt):
    """Kernel to sample temperature from the fieldset."""
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time, dt):
    """Kernel to sample velocity (U, V) from the fieldset."""
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # Example usage or storage of u,v could be done here if needed.


def main():
    # Download example data and build FieldSet
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Particle locations and times
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Converting time steps to floats (in seconds)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create a ParticleSet to sample temperature
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # Build a kernel from the SampleT function
    sample_kernel = pset.Kernel(SampleT)

    # Execute once (runtime=0, dt=0) to record initial temperature
    pset.execute(sample_kernel, runtime=0, dt=0)

    # Now couple sampling with advection for 30 hours in 5-min steps
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Demonstrate sampling velocity (U, V)
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Execute once to sample velocity
    pset.execute(SampleVel, runtime=0, dt=0)


if __name__ == "__main__":
    main()