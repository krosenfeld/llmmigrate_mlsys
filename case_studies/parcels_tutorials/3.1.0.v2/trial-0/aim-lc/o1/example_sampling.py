import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    """Particle class to track temperature, initialized with 0."""
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """Particle class to track temperature, storing it once in the output file."""
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """Kernel to sample temperature from field T."""
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """Kernel to sample velocity from field U, V."""
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # This is just a demonstration; we do not store u or v in the particle.


def main():
    # Download a sample fieldset with velocity and temperature fields
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Particle initial conditions
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    #-----------------------------------------------------------------------
    # 1) Example: sampling the temperature field along particle trajectories
    #-----------------------------------------------------------------------
    # Create a ParticleSet for sampling temperature
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    sample_kernel = pset.Kernel(SampleT)

    # First, record the initial temperature without moving the particles
    pset.execute(sample_kernel, runtime=timedelta(0), dt=timedelta(0))

    # Next, sample temperature while advecting particles for 30 hours
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    #-------------------------------------------------------
    # 2) Example: sampling the velocity field at particle locations
    #-------------------------------------------------------
    # Create a new ParticleSet for velocity sampling
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Execute the velocity-sampling kernel once
    pset_vel.execute(SampleVel, runtime=timedelta(0), dt=timedelta(0))


if __name__ == "__main__":
    main()