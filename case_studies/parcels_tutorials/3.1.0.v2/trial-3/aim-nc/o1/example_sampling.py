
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
    # For single-time-step evaluation in Parcels 3.x, you can directly index
    # with [time, particle.depth, particle.lat, particle.lon] as well:
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]

def main():
    # Velocity and temperature fields
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        filename=f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True
    )

    # Particle locations and initial time
    npart = 10
    lon = 3000.0 * np.ones(npart)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Setup to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time
    )
    # Casting the SampleT function to a kernel.
    sample_kernel = pset.Kernel(SampleT)

    # Execute once (instantaneous) to record initial temperature
    pset.execute(
        sample_kernel,
        runtime=0,                # zero total runtime
        dt=0                      # zero timestep
    )
    
    # Now sample temperature along trajectories over 30 hours
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5)
    )

    # Show how to sample the velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time
    )
    pset.execute(
        SampleVel,
        runtime=0,  # again, single-step sampling
        dt=0
    )

if __name__ == "__main__":
    main()