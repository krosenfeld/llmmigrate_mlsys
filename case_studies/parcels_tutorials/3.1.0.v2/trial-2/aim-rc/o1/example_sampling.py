
import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Sample the temperature field at the particle's current position.
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Sample the velocity field at the particle's current position.
    u, v = fieldset.UV[particle]  # Retrieve the zonal (u) and meridional (v) velocities.


def main():
    # 1) Download example data and create the FieldSet (containing velocity + temperature).
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        str(example_dataset_folder / "peninsula"),
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # 2) Define initial particle locations and their start times.
    #    Each particle will start at a different time, increasing in 2-hour increments.
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()  # in seconds

    # 3) Create a ParticleSet for sampling temperature, using a custom particle class to store temperature.
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # 4) Define and execute a custom kernel that samples temperature in place (no actual advection yet).
    sample_kernel = pset.Kernel(SampleT)
    pset.execute(sample_kernel, dt=timedelta(0), runtime=timedelta(0))

    # 5) Now run advection while continuing to sample updated temperature values along the trajectory.
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 6) Next, demonstrate separate sampling of velocity only (without advection).
    #    Create another ParticleSet and execute the kernel once (dt=0, runtime=0).
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    pset_vel.execute(SampleVel, dt=timedelta(0), runtime=timedelta(0))


if __name__ == "__main__":
    main()