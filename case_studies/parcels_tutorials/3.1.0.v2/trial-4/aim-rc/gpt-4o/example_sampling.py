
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
    # Download and load the fieldset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Define particle locations and initial time
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create ParticleSet for sampling temperature
    pset_temp = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # Create and execute the sampling kernel to record initial temperature
    sample_kernel = pset_temp.Kernel(SampleT)
    pset_temp.execute(sample_kernel, dt=0)

    # Execute advection with temperature sampling
    pset_temp.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Create ParticleSet for sampling velocity
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )

    # Execute the velocity sampling kernel
    pset_vel.execute(SampleVel, runtime=timedelta(hours=30), dt=timedelta(minutes=5))


if __name__ == "__main__":
    main()
