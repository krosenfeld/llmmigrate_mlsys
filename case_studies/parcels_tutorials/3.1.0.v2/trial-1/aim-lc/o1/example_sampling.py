import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    """
    Example particle class where the temperature Variable
    is initialized to zero at the start.
    """
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """
    Example particle class where the temperature Variable
    is written only once to file.
    """
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """
    Kernel function to sample the temperature field at the
    particle location and time.
    """
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """
    Kernel function to access the velocity field at the
    particle location and time, without storing it.
    """
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # Here we only retrieve u, v. In user code, they could be used, e.g.:
    # particle.u = u
    # particle.v = v


def main():
    # Velocity and temperature fields
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Particle locations and initial time
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # 1) Setup a ParticleSet to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sampling kernel once with dt=0
    # to record each particle's initial temperature
    pset.execute(sample_kernel, dt=0)

    # Now sample temperature along each particle's trajectory
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 2) Setup a ParticleSet to show how to sample velocity field
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,  # no custom variable needed for velocity
        lon=lon,
        lat=lat,
        time=time,
    )
    # Execute the velocity sampling kernel (no advection here)
    pset_vel.execute(SampleVel)


if __name__ == "__main__":
    main()