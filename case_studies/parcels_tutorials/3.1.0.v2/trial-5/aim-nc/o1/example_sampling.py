import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    # "to_write=True" replaces "to_write='once'", which v3.1.0 no longer supports
    temperature = parcels.Variable("temperature", initial=0, to_write=True)


class SampleParticleOnce(parcels.JITParticle):
    # Same note as above: "once" is replaced by True in Parcels v3
    temperature = parcels.Variable("temperature", initial=0, to_write=True)


def SampleT(particle, fieldset, time):
    # In Parcels v3, you can optionally use fieldset.T[particle]
    # But the original indexing syntax also works, so we keep it here
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Access the U and V components from the UV vector Field
    u, v = fieldset.UV[particle]


def main():
    # Download and load the example Peninsula dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    
    # Build the fieldset from netCDF files instead of from_parcels
    # The old "extra_fields" argument is replaced by defining
    # the T field in the variables dictionary.
    data_files = {
        "U": f"{example_dataset_folder}/peninsulaU.nc",
        "V": f"{example_dataset_folder}/peninsulaV.nc",
        "T": f"{example_dataset_folder}/peninsulaT.nc",
    }
    variables = {
        "U": "U",
        "V": "V",
        "T": "T",
    }
    dimensions = {
        "lon": "lon",
        "lat": "lat",
        "time": "time",
    }
    fieldset = parcels.FieldSet.from_netcdf(
        data_files,
        variables,
        dimensions,
        allow_time_extrapolation=True,
    )

    # Particle initial positions and times
    npart = 10
    lon = 3000.0 * np.ones(npart, dtype=np.float32)
    lat = np.linspace(3000.0, 45000.0, npart, dtype=np.float32)
    time = np.arange(npart) * timedelta(hours=2).total_seconds()
    
    # Create a ParticleSet for sampling temperature
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time
    )
    
    # Convert the SampleT function into a Parcels Kernel
    sample_kernel = pset.Kernel(SampleT)
    
    # Record initial temperatures (execute for instantaneous update, i.e., runtime=0)
    pset.execute(sample_kernel, runtime=0, dt=0)
    
    # Advect the particles and sample temperature along their paths
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5)
    )
    
    # Now show how to sample the velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,
        lon=lon,
        lat=lat,
        time=time
    )
    # Again, do a single-step call with runtime=0 so there's no integration
    pset.execute(SampleVel, runtime=0, dt=0)


if __name__ == "__main__":
    main()
