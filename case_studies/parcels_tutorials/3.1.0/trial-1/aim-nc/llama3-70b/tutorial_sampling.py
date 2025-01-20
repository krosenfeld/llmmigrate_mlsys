
import parcels
from parcels import Field, ParticleSet, JITParticle, Variable
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Create a sample field
lon = np.arange(1000, 99000, 1000)
lat = np.arange(1000, 49000, 1000)
T = np.random.rand(len(lat), len(lon)) * 20.0
field = Field('T', T, lon=lon, lat=lat)

# Create a particle set
pset = ParticleSet(fieldset=field, pclass=JITParticle, lon=lon[0], lat=lat[0])

# Define a kernel to sample the temperature field
def SampleTemp(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.lon, particle.lat]

# Create a variable to store the sampled temperature
class SampleParticle(JITParticle):
    temperature = Variable('temperature', dtype=np.float32)

pset = ParticleSet(fieldset=field, pclass=SampleParticle, lon=lon[0], lat=lat[0])

# Execute the kernel to sample the initial temperature
pset.execute(SampleTemp, dt=0)

# Create a particle file to store the output
output_file = pset.ParticleFile(name="sampled_temperature", outputdt=1)

# Execute the advection kernel and write the output to the file
pset.execute(parcels.AdvectionRK4, runtime=24*60*60, dt=5*60, output_file=output_file)

# Load the output data
data = pset.ParticleFile.load("sampled_temperature")

# Plot the sampled temperature
plt.figure()
ax = plt.axes()
ax.set_ylabel("Y")
ax.set_xlabel("X")
ax.set_ylim(1000, 49000)
ax.set_xlim(1000, 99000)
ax.plot(data.lon.transpose(), data.lat.transpose(), c="k", zorder=1)
T_scatter = ax.scatter(
    data.lon,
    data.lat,
    c=data.temperature,
    cmap=plt.cm.inferno,
    norm=mcolors.Normalize(vmin=0.0, vmax=20.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(T_scatter, label="T [$^{\circ}$C]")
plt.savefig("sampled_temperature.png")

# ## Sampling velocity fields

# Define a kernel to sample the velocity field
def SampleVel(particle, fieldset, time):
    u, v = fieldset.UV[time, particle.lon, particle.lat]
    particle.u = u
    particle.v = v

class SampleParticleVel(JITParticle):
    u = Variable('u', dtype=np.float32)
    v = Variable('v', dtype=np.float32)

pset = ParticleSet(fieldset=field, pclass=SampleParticleVel, lon=lon[0], lat=lat[0])

# Execute the kernel to sample the velocity field
pset.execute(SampleVel, dt=0)

# Create a particle file to store the output
output_file = pset.ParticleFile(name="sampled_velocity", outputdt=1)

# Execute the advection kernel and write the output to the file
pset.execute(parcels.AdvectionRK4, runtime=24*60*60, dt=5*60, output_file=output_file)

# Load the output data
data = pset.ParticleFile.load("sampled_velocity")

# Plot the sampled velocity
plt.figure()
ax = plt.axes()
ax.set_ylabel("Y")
ax.set_xlabel("X")
ax.set_ylim(1000, 49000)
ax.set_xlim(1000, 99000)
ax.plot(data.lon.transpose(), data.lat.transpose(), c="k", zorder=1)
V_scatter = ax.scatter(
    data.lon,
    data.lat,
    c=np.sqrt(data.u**2 + data.v**2),
    cmap=plt.cm.inferno,
    norm=mcolors.Normalize(vmin=0.0, vmax=1.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(V_scatter, label="Velocity [m/s]")
plt.savefig("sampled_velocity.png")

# ## Sampling initial values

class SampleParticleOnce(JITParticle):
    temperature = Variable('temperature', dtype=np.float32, to_write='once')

pset = ParticleSet(fieldset=field, pclass=SampleParticleOnce, lon=lon[0], lat=lat[0])

# Execute the kernel to sample the initial temperature
pset.execute(SampleTemp, dt=0)

# Create a particle file to store the output
output_file = pset.ParticleFile(name="sampled_initial_temperature", outputdt=1)

# Execute the advection kernel and write the output to the file
pset.execute(parcels.AdvectionRK4, runtime=24*60*60, dt=5*60, output_file=output_file)

# Load the output data
data = pset.ParticleFile.load("sampled_initial_temperature")

# Plot the sampled initial temperature
plt.figure()
ax = plt.axes()
ax.set_ylabel("Y")
ax.set_xlabel("X")
ax.set_ylim(1000, 49000)
ax.set_xlim(1000, 99000)
ax.plot(data.lon.transpose(), data.lat.transpose(), c="k", zorder=1)
T_scatter = ax.scatter(
    data.lon,
    data.lat,
    c=data.temperature,
    cmap=plt.cm.inferno,
    norm=mcolors.Normalize(vmin=0.0, vmax=20.0),
    edgecolor="k",
    zorder=2,
)
plt.colorbar(T_scatter, label="T [$^{\circ}$C]")
plt.savefig("sampled_initial_temperature.png")
