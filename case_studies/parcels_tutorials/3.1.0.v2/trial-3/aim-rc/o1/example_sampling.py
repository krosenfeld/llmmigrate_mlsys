
import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    """
    Particle class with an extra field 'temperature' initialized to 0.
    """
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    """
    Particle class where 'temperature' is written only once to the output.
    """
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    """
    Kernel to sample the temperature field and store it in the `temperature` variable.
    """
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    """
    Kernel to sample (but not store) the velocity field.
    By default, this does not update or record anything in the particle.
    """
    u, v = fieldset.UV[particle]


def main():
    # 1. Download and load the velocity and temperature fields from the example dataset
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # 2. Define particle initial placement and timing
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Each particle starts at a different time, spaced by 2 hours
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # 3. Example: sample temperature at initial location/time, then during advection
    pset_temp = parcels.ParticleSet(
        fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
    )

    # First execute the sample kernel with dt=0 to record initial temperature
    pset_temp.execute(SampleT, dt=0)

    # Next, advect particles while sampling temperature along the way
    pset_temp.execute(
        parcels.AdvectionRK4 + pset_temp.Kernel(SampleT),
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 4. Example: sample the velocity field, but do not store it
    pset_vel = parcels.ParticleSet(
        fieldset=fieldset, pclass=parcels.JITParticle, lon=lon, lat=lat, time=time
    )
    # Execute kernel once (dt=0) to sample velocity at the initial positions
    pset_vel.execute(SampleVel, runtime=0, dt=0)


if __name__ == "__main__":
    main()