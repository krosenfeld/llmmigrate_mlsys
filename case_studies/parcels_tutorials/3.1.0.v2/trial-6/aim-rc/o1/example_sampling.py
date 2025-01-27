import numpy as np
from datetime import timedelta
import parcels


class SampleParticleInitZero(parcels.JITParticle):
    # Variable sampled every time step
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    # Variable only written once at the first output
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Sample temperature field at particle location
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Sample velocity field at particle location (not stored here, just read)
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]  # noqa


def main():
    # Download and load the example Peninsula dataset, which includes velocity and temperature
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Define particle coordinates and initial time array
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = (np.arange(0, npart) * timedelta(hours=2)).astype(np.float64)

    # First ParticleSet to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    # Create a kernel for sampling temperature
    sample_kernel = pset.Kernel(SampleT)

    # Execute with dt=0 to record the initial temperature
    pset.execute(sample_kernel, dt=0)

    # Now advect the particles while sampling temperature
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Create another ParticleSet just to demonstrate velocity sampling
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Sample velocity (this does not store anything, just runs the kernel)
    # Here we can run with dt=0 for a single-time sampling example
    pset_vel.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()