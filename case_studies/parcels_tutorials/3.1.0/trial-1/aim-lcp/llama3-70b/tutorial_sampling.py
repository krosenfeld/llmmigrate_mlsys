
import parcels
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import matplotlib.colors as mcolors

# Load the fieldset
fieldset = parcels.FieldSet.from_netcdf("path/to/your/netcdf/file.nc")

# Create a particle set
lon = np.array([3000, 4000, 5000])
lat = np.array([1000, 2000, 3000])
time = np.array([0, 0, 0])

class SampleParticle(JITParticle):
    temperature = Variable('temperature', initial=0)

pset = ParticleSet(fieldset, pclass=SampleParticle, lon=lon, lat=lat, time=time)

def sample_kernel(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.lon, particle.lat, 0]

# Execute the sampling kernel
pset.execute(sample_kernel, dt=0)

output_file = pset.ParticleFile(name="sample.nc", outputdt=delta(hours=1))
pset.execute(AdvectionRK4, runtime=delta(hours=24), dt=delta(minutes=5), output_file=output_file)

# Load the particle data
Particle_data = xr.open_zarr("sample.nc")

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
    norm=mcolors.Normalize(vmin=0.0, vmax=20.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(T_scatter, label="T [$^{\circ} C$]")
plt.savefig("../figures/tutorial_sampling_initzero.png")

# Sampling velocity fields

class SampleParticleVel(JITParticle):
    u = Variable('u', initial=0)
    v = Variable('v', initial=0)

pset = ParticleSet(fieldset, pclass=SampleParticleVel, lon=lon, lat=lat, time=time)

def sample_vel_kernel(particle, fieldset, time):
    u, v = fieldset.UV[time, particle.lon, particle.lat, 0]
    particle.u = u
    particle.v = v

pset.execute(sample_vel_kernel, dt=0)

output_file = pset.ParticleFile(name="sample_vel.nc", outputdt=delta(hours=1))
pset.execute(AdvectionRK4, runtime=delta(hours=24), dt=delta(minutes=5), output_file=output_file)

# Load the particle data
Particle_data = xr.open_zarr("sample_vel.nc")

plt.figure()
ax = plt.axes()
ax.set_ylabel("Y")
ax.set_xlabel("X")
ax.set_ylim(1000, 49000)
ax.set_xlim(1000, 99000)
ax.plot(Particle_data.lon.transpose(), Particle_data.lat.transpose(), c="k", zorder=1)
vel_scatter = ax.scatter(
    Particle_data.lon,
    Particle_data.lat,
    c=np.sqrt(Particle_data.u**2 + Particle_data.v**2),
    cmap=plt.cm.inferno,
    norm=mcolors.Normalize(vmin=0.0, vmax=1.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(vel_scatter, label="Velocity [m/s]")
plt.savefig("../figures/tutorial_sampling_vel.png")

# Sampling initial values

class SampleParticleOnce(JITParticle):
    temperature = Variable('temperature', initial=0, to_write='once')

pset = ParticleSet(fieldset, pclass=SampleParticleOnce, lon=lon, lat=lat, time=time)

def sample_once_kernel(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.lon, particle.lat, 0]

pset.execute(sample_once_kernel, dt=0)

output_file = pset.ParticleFile(name="sample_once.nc", outputdt=delta(hours=1))
pset.execute(AdvectionRK4, runtime=delta(hours=24), dt=delta(minutes=5), output_file=output_file)

# Load the particle data
Particle_data = xr.open_zarr("sample_once.nc")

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
    norm=mcolors.Normalize(vmin=0.0, vmax=20.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(T_scatter, label="T [$^{\circ} C$]")
plt.savefig("../figures/tutorial_sampling_once.png")
