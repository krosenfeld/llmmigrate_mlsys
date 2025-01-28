import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    """
    A sample Particle class that initializes temperature to zero
    and updates it at every sampling step.
    """
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """
    A sample Particle class that initializes temperature to zero
    but writes it out only once.
    """
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def sample_temperature_kernel(particle, fieldset, time):
    """
    Kernel to sample the temperature field from the FieldSet
    and store it in the particle's 'temperature' variable.
    """
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def sample_velocity_kernel(particle, fieldset, time):
    """
    Kernel to sample the velocity field (U, V) from the FieldSet.
    Demonstrates how to index Fields by passing a particle object.
    """
    u, v = fieldset.UV[particle]  # noqa: F841 (u, v not used further here)


def main():
    # ------------------------------------------------------------------------------
    # Load velocity and temperature fields
    # ------------------------------------------------------------------------------
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # ------------------------------------------------------------------------------
    # Define particle locations and initial time
    # ------------------------------------------------------------------------------
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(npart) * timedelta(hours=2).total_seconds()

    # ------------------------------------------------------------------------------
    # Example 1: sample the temperature field at initialization and during advection
    # ------------------------------------------------------------------------------
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    # Create a Kernel from the temperature-sampling function
    sample_temp_kernel = pset.Kernel(sample_temperature_kernel)

    # 1) By executing the kernel with dt=0, record the initial temperature of the particles
    pset.execute(sample_temp_kernel, dt=0)

    # 2) Now advect particles using AdvectionRK4, sampling temperature during their trajectory
    pset.execute(
        parcels.AdvectionRK4 + sample_temp_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # ------------------------------------------------------------------------------
    # Example 2: show how to sample the velocity field
    # ------------------------------------------------------------------------------
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # This call demonstrates how to evaluate a Field (U, V) at the particle's location.
    pset.execute(sample_velocity_kernel, dt=0)


if __name__ == "__main__":
    main()