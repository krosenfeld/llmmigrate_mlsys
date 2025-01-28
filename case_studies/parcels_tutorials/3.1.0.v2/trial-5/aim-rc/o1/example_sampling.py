import numpy as np
from datetime import timedelta
import parcels


class SampleParticleInitZero(parcels.JITParticle):
    """
    Particle class that initializes the temperature variable to zero.
    """
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """
    Particle class that writes the temperature variable only once (at first output).
    """
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """
    Kernel to sample temperature and store it in the particle variable.
    """
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """
    Simple kernel that accesses the (U, V) velocity fields, forcing evaluation of
    these fields at the particle's position. Demonstrates how velocity sampling works.
    """
    u, v = fieldset.UV[particle]  # This reads U and V at the particle location


def main():
    """
    Main function demonstrating how to:
      1) Load a FieldSet from a Parcels-generated 'peninsula' dataset.
      2) Create ParticleSets with custom particle classes.
      3) Use Parcels kernels to sample temperature and velocity fields.
    """

    # Load velocity and temperature fields from the example 'peninsula' dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},  # name of the variable inside the file
        allow_time_extrapolation=True,
    )

    # Particle locations and times
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # -------------------------------------------------------------------------
    # EXAMPLE 1: Sample the temperature field
    # -------------------------------------------------------------------------
    # Create ParticleSet from a dedicated pclass that initializes temperature to zero
    pset_temp = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Create the kernel for sampling temperature
    sample_kernel = pset_temp.Kernel(SampleT)

    # First, execute with dt=0 to record the initial temperature
    pset_temp.execute(sample_kernel, dt=0)

    # Then advect and sample temperature for 30 hours at each 5-minute step
    pset_temp.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # -------------------------------------------------------------------------
    # EXAMPLE 2: Sample the velocity field
    # -------------------------------------------------------------------------
    # Use a standard JITParticle but demonstrate reading velocity from the field
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )
    # This execute call just forces the velocity to be sampled once
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()
