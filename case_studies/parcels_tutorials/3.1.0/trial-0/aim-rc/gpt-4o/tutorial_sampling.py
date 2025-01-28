
# Modules needed for the Parcels simulation
from parcels import (
    Variable,
    FieldSet,
    ParticleSet,
    JITParticle,
    AdvectionRK4,
    download_example_dataset,
)
import numpy as np
from datetime import timedelta as delta

# To open and look at the temperature data
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt

# Velocity and temperature fields
example_dataset_folder = download_example_dataset("Peninsula_data")
fieldset = FieldSet.from_parcels(
    f"{example_dataset_folder}/peninsula",
    extra_fields={"T": "T"},
    allow_time_extrapolation=True,
)

# Particle locations and initial time
npart = 10  # number of particles to be released
lon = 3e3 * np.ones(npart)
lat = np.linspace(3e3, 45e3, npart, dtype=np.float32)
time = np.arange(0, npart) * delta(hours=2).total_seconds()  # release each particle two hours later

# Plot temperature field and initial particle locations
T_data = xr.open_dataset(f"{example_dataset_folder}/peninsulaT.nc")
plt.figure()
ax = plt.axes()
T_contour = ax.contourf(
    T_data.x.values, T_data.y.values, T_data.T.values[0, 0], cmap=plt.cm.inferno
)
ax.scatter(lon, lat, c="w")
plt.colorbar(T_contour, label="T [$^{\circ} C$]")
plt.savefig("tutorial_sampling_field.png")


# To sample the temperature field, we need to create a new class of particles where temperature is a `Variable`. 
class SampleParticleInitZero(JITParticle):
    temperature = Variable("temperature", initial=0)

pset = ParticleSet(
    fieldset=fieldset, pclass=SampleParticleInitZero, lon=lon, lat=lat, time=time
)

def SampleT(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.depth, particle.lat, particle.lon]

sample_kernel = pset.Kernel(SampleT)

# To sample the initial values we can execute the Sample kernel over the entire particleset with dt = 0 so that time does not increase
pset.execute(sample_kernel, dt=0)

output_file = pset.ParticleFile(name="InitZero.zarr", outputdt=delta(hours=1))
pset.execute(
    AdvectionRK4 + sample_kernel,
    runtime=delta(hours=30),
    dt=delta(minutes=5),
    output_file=output_file,
)

# The particle dataset now contains the particle trajectories and the corresponding environmental temperature
Particle_data = xr.open_zarr("InitZero.zarr")

plt.figure()
ax = plt.axes()
ax.set_ylabel("Y")
ax.set_xlabel("X")
ax.set_ylim(1000, 49000)
ax.set_xlim(1000, 99000)
ax.plot(Particle_data.lon.transpose(), Particle_data.lat.transpose(), c="k", zorder=1)
T_scatter = ax.scatter(
    Particle_data.lon,
    Particle_data.lat,
    c=Particle_data.temperature,
    cmap=plt.cm.inferno,
    norm=mpl.colors.Normalize(vmin=0.0, vmax=20.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(T_scatter, label="T [$^{\circ} C$]")
plt.savefig("tutorial_sampling_initzero.png")

# ## Sampling velocity fields
def SampleVel_correct(particle, fieldset, time):
    u, v = fieldset.UV[particle]

pset = ParticleSet(fieldset=fieldset, pclass=JITParticle, lon=lon, lat=lat, time=time)
pset.execute(SampleVel_correct)

# ## Sampling initial values
class SampleParticleOnce(JITParticle):
    temperature = Variable("temperature", initial=0, to_write="once")

pset = ParticleSet(
    fieldset=fieldset, pclass=SampleParticleOnce, lon=lon, lat=lat, time=time
)

pset.execute(sample_kernel, dt=0)

output_file = pset.ParticleFile(name="WriteOnce.zarr", outputdt=delta(hours=1))
pset.execute(
    AdvectionRK4, runtime=delta(hours=24), dt=delta(minutes=5), output_file=output_file
)

Particle_data = xr.open_zarr("WriteOnce.zarr")

plt.figure()
ax = plt.axes()
ax.set_ylabel("Y")
ax.set_xlabel("X")
ax.set_ylim(1000, 49000)
ax.set_xlim(1000, 99000)
ax.plot(Particle_data.lon.transpose(), Particle_data.lat.transpose(), c="k", zorder=1)
T_scatter = ax.scatter(
    Particle_data.lon,
    Particle_data.lat,
    c=np.tile(Particle_data.temperature, (Particle_data.lon.shape[1], 1)).T,
    cmap=plt.cm.inferno,
    norm=mpl.colors.Normalize(vmin=0.0, vmax=1.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(T_scatter, label="Initial T [$^{\circ} C$]")
plt.savefig("tutorial_sampling_once.png")
