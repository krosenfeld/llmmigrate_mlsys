
import parcels
import numpy as np
from datetime import timedelta

# Particle class with an initial temperature of zero
class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)

# Particle class with an initial temperature of zero and writing once
class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")

# Kernel function to sample temperature
def SampleT(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]

# Kernel function to sample velocity
def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[particle]

def main():
    # Download and load the example dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        filenames={"U": f"{example_dataset_folder}/peninsulaU",
                   "V": f"{example_dataset_folder}/peninsulaV",
                   "T": f"{example_dataset_folder}/peninsulaT"},
        variables={"U": "U", "V": "V", "T": "T"},
        dimensions={"lon": "lon", "lat": "lat", "depth": "depth", "time": "time"},
        allow_time_extrapolation=True
    )

    # Initialize particle locations and time
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # Create a ParticleSet and sample the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )
    
    # Convert the SampleT function to a kernel
    sample_kernel = pset.Kernel(SampleT)

    # Execute the sample kernel to record the initial temperature
    pset.execute(sample_kernel, dt=0)
    
    # Sample temperature of particles along their trajectories
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # Sample the velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    pset.execute(SampleVel)

if __name__ == "__main__":
    main()
