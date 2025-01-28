import parcels
import numpy as np
from datetime import timedelta

# Particle classes, including one with a temperature Variable that is written only once.
class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)

class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")

# Kernel function to sample temperature
def SampleT(particle, fieldset, time):
    # Explicitly sample temperature at (time, depth, lat, lon)
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]

# Kernel function to sample velocity (u, v).
def SampleVel(particle, fieldset, time):
    # Obtain (u, v) velocities at the particle location/time
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # Here, you could use u and v as needed (e.g. store them in Variables).

def main():
    # Download example dataset and load FieldSet (velocity and temperature).
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        str(example_dataset_folder / "peninsula"),
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # Create initial particle data: 10 particles in a vertical line, each with its own start time.
    npart = 10
    lon = 3e3 * np.ones(npart)  # All start at x=3000
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Particles start at staggered times, 2 hr apart
    start_times = np.arange(npart) * timedelta(hours=2).total_seconds()

    #----------------------------------------------------------------
    # Example 1: sampling the temperature field
    #----------------------------------------------------------------
    # Create a ParticleSet that will hold temperature in 'temperature'
    pset_temp = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=start_times
    )
    # Convert SampleT into a Kernel
    sample_kernel = pset_temp.Kernel(SampleT)

    # Record the initial temperature of the particles once at their initial positions/times
    pset_temp.execute(
        sample_kernel,
        runtime=0,       # No total runtime, just a single sampling
        dt=0             # A zero timestep means only initial sampling
    )

    # Now advect the particles for 30 hours, sampling temperature along the way
    pset_temp.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5)
    )

    #----------------------------------------------------------------
    # Example 2: sampling velocity
    #----------------------------------------------------------------
    # Create a new ParticleSet for velocity sampling
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=start_times
    )
    # Execute the velocity sampling kernel one time (runtime=0, dt=0)
    pset_vel.execute(
        SampleVel,
        runtime=0,
        dt=0
    )

if __name__ == "__main__":
    main()