import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # This additional Particle class demonstrates writing a variable only once.
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """Kernel to sample temperature from the field and assign to particle variable."""
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """Kernel to illustrate accessing velocity from the field; no particle updates here."""
    u, v = fieldset.UV[particle]  # This line just illustrates how velocity could be retrieved.


def main():
    # Download an example dataset with velocity and temperature fields (Peninsula example).
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Define particle initial locations and times
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(npart) * timedelta(hours=2).total_seconds()

    # -------------------------------------------------------------------
    # Example 1: Sampling the temperature field

    # Create a ParticleSet of a custom Particle class with initial T=0
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )
    # Build a kernel from the SampleT function
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sample kernel once at dt=0 to record the initial temperature
    pset.execute(sample_kernel, dt=0)

    # Next, advect the particles while sampling the temperature
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # -------------------------------------------------------------------
    # Example 2: Sampling velocity at a single instant

    # Create a new ParticleSet for velocity sampling
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )
    # Execute the velocity sampling kernel at dt=0 (no advection, just sampling)
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()