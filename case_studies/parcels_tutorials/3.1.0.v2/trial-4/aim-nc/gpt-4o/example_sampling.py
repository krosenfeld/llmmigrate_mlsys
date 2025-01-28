
import parcels  # Make sure to import the updated version 3.1.0
import numpy as np
from datetime import timedelta

# Define a custom particle with an initial temperature of zero
class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable('temperature', initial=0)

# Define a custom particle that writes the temperature once
class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable('temperature', initial=0, to_write='once')

# Define a kernel function to sample temperature
def SampleT(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]

# Define a kernel function to sample velocity
def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[particle]

def main():
    # Download and set up the velocity and temperature fields
    example_dataset_folder = parcels.fieldset.download_example_dataset('Peninsula_data')
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True
    )

    # Define particle locations and initial time
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Set up a ParticleSet to sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    # Cast the SampleT function to a kernel
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sample kernel to record the initial temperature of the particles
    pset.execute(sample_kernel, dt=0)
    # Sample the temperature of the particles along their trajectories
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5)
    )

    # Set up a ParticleSet to sample the velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    pset.execute(SampleVel, runtime=timedelta(hours=30), dt=timedelta(minutes=5))

if __name__ == "__main__":
    main()
