import parcels
import numpy as np
from datetime import timedelta


class SampleParticleInitZero(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0)


class SampleParticleOnce(parcels.JITParticle):
    temperature = parcels.Variable("temperature", initial=0, to_write="once")


def SampleT(particle, fieldset, time):
    # Access field data explicitly using [time, depth, lat, lon].
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]


def SampleVel(particle, fieldset, time):
    # Demonstration of accessing velocity fields.
    # Not storing the velocity, just reading it for demonstration.
    u, v = fieldset.UV[time, particle.depth, particle.lat, particle.lon]
    # Could, for example, store or process (u, v) here if desired.
    pass


def main():
    # 1) Build a FieldSet, including velocity (U, V) and temperature (T).
    example_dataset_folder = parcels.download_example_dataset("Peninsula_data")
    fieldset = parcels.FieldSet.from_parcels(
        f"{example_dataset_folder}/peninsula",
        extra_fields={"T": "T"},
        allow_time_extrapolation=True,
    )

    # 2) Define initial particle properties (locations and times).
    npart = 10
    lon = 3e3 * np.ones(npart)
    lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
    # Each particle starts two hours apart in simulation time.
    time = np.arange(0, npart) * timedelta(hours=2).total_seconds()

    # 3) First example: sampling the temperature field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=SampleParticleInitZero,
        lon=lon,
        lat=lat,
        time=time,
    )
    # Create a Kernel for temperature sampling
    sample_kernel = pset.Kernel(SampleT)

    # (a) Execute it once at dt=0 to sample initial temperature
    pset.execute(sample_kernel, dt=0)

    # (b) Then advect the particles while continuing to sample temperature
    pset.execute(
        parcels.AdvectionRK4 + sample_kernel,
        runtime=timedelta(hours=30),
        dt=timedelta(minutes=5),
    )

    # 4) Second example: sampling the velocity field
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=parcels.JITParticle,  # no temperature variable, since we only read velocity
        lon=lon,
        lat=lat,
        time=time,
    )
    # Execute once to demonstrate reading the velocity at the particle location
    pset.execute(SampleVel, dt=0)


if __name__ == "__main__":
    main()