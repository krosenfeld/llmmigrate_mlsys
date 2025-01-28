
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
    # Here we show how to access U, V fields. For demonstration only,
    # we do not store the velocities in the particle.
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # If you wanted to store them, you could add
    # particle.u = u
    # particle.v = v

def main():
    # Velocity and temperature fields. The Peninsula dataset includes
    # U, V, and T fields, stored in a Parcels-generated file named "peninsula".
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Particle locations and initial time
    npart = 10
    lon = 3e3 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Assign a different start time for each particle
    time = np.arange(npart) * timedelta(hours=2).total_seconds()

    # (1) Show how to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    # Casting the SampleT function to a Parcels kernel
    sample_kernel = pset.Kernel(SampleT)

    # First, record the initial temperature at each particle’s location/time
    pset.execute(sample_kernel, runtime=0, dt=0)

    # Next, advect the particles while continuing to sample temperature
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # (2) Show how to sample the velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # For a single-step sampling of U/V at initial positions:
    pset.execute(SampleVel, runtime=0, dt=0)

if __name__ == "__main__":
    main()
