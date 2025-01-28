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
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]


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
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Setup to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # 1) Cast the SampleT function into a kernel, then execute once with dt=0, runtime=0
    #    to record the initial temperature of the particles.
    sample_kernel = pset.Kernel(SampleT)
    pset.execute(sample_kernel, runtime=timedelta(0), dt=timedelta(0))

    # 2) Now advect for 30 hours while sampling temperature every timestep.
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 3) Show how to sample the velocity field in a separate ParticleSet
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Execute once with runtime=0, dt=0 to perform a single sampling operation
    pset_vel.execute(pset_vel.Kernel(SampleVel), runtime=timedelta(0), dt=timedelta(0))


if __name__ == "__main__":
    main()