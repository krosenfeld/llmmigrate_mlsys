import numpy as np
from datetime import timedelta
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    Variable,
    Kernel,
    AdvectionRK4,
    download_example_dataset,
)

# Particle classes
class SampleParticleInitZero(JITParticle):
    temperature = Variable("temperature", initial=0)

class SampleParticleOnce(JITParticle):
    # 'to_write="once"' is not strictly necessary in v3.1+, 
    # but we keep it here to maintain the original code style.
    temperature = Variable("temperature", initial=0, to_write="once")

# Kernel to sample temperature
def SampleT(particle, fieldset, time):
    # In newer Parcels versions, sampling is typically done as fieldset.T[particle]
    particle.temperature = fieldset.T[particle]

# Kernel to sample velocity
def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[particle]  # Accessing multi-field "UV"

def main():
    # 1) Load the example “Peninsula_data” dataset. In newer versions, use `FieldSet.from_netcdf`.
    example_dataset_folder = download_example_dataset("Peninsula_data")
    filenames = {
        "U": f"{example_dataset_folder}/peninsulaU.nc",
        "V": f"{example_dataset_folder}/peninsulaV.nc",
        "T": f"{example_dataset_folder}/peninsulaT.nc",
    }
    variables = {"U": "U", "V": "V", "T": "T"}
    dimensions = {"lon": "x", "lat": "y", "time": "time"}

    fieldset = FieldSet.from_netcdf(
        filenames,
        variables,
        dimensions,
        allow_time_extrapolation=True,
    )

    # 2) Create initial particle coordinates and time
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(npart) * timedelta(hours=2).total_seconds()

    # 3) Create a ParticleSet to sample temperature
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Cast the SampleT function to a Kernel object
    sample_kernel = pset.Kernel(SampleT)

    # Execute once with dt=0 to record initial temperature
    pset.execute(sample_kernel, dt=0, runtime=0)

    # Now sample temperature while advecting over 30 hours
    pset.execute(
        AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 4) For velocity sampling, create a new ParticleSet
    pset = ParticleSet(
        fieldset=fieldset,
        pclass=JITParticle,
        lon=lon,
        lat=lat,
        time=time,
    )

    # Execute velocity sampling once
    pset.execute(SampleVel, dt=0, runtime=0)

if __name__ == "__main__":
    main()
