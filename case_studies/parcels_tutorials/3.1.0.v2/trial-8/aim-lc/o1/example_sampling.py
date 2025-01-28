import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # Particle that records temperature at every time step
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # Particle that stores temperature only once in the output file
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Kernel to sample temperature and store it in particle.temperature
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Kernel to sample velocity (U, V) but does nothing with them
    u, v = fieldset.UV[particle]  # Here we only access them


def main():
    # 1) Load a Peninsular dataset with both velocity (U, V) and temperature (T) fields.
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # 2) Create arrays for particle locations and initial times
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time_arr = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # 3) Create a ParticleSet to sample temperature from the field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time_arr
    )

    # 4) Define a kernel that uses the SampleT function
    sample_kernel = pset.Kernel(SampleT)

    # 5) Execute kernel once with dt=0 to record the initial temperature
    pset.execute(sample_kernel, dt=0)

    # 6) Now execute with standard advection plus the sampling kernel
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 7) Demonstrate how to sample the velocity fields
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time_arr
    )
    # Execute once (single iteration) without advecting,
    # just to sample or test the velocity fields
    pset.execute(SampleVel)


if __name__ == "__main__":
    main()
