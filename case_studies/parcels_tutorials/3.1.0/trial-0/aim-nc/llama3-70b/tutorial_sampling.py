
import numpy as np
import matplotlib.pyplot as plt
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode
from parcels.fields import Field
from parcels.kernels import SampleVel_correct, SampleVel_wrong

# Load the fieldset
data_path = 'path/to/your/data'
fieldset = FieldSet.from_netcdf(data_path)

# Define the particle class
class SampleParticle(JITParticle):
    temperature = Field('temperature', dtype=np.float32, to_write=True)

# Create a particle set
pset = ParticleSet(fieldset=fieldset, pclass=SampleParticle, lon=lon, lat=lat, time=time)

# Define the sampling kernel
def sample_kernel(particle, fieldset, time):
    particle.temperature = fieldset.T[particle]

# Sample the temperature field
pset.execute(sample_kernel, dt=0)

# Create an output file
output_file = pset.ParticleFile(name="sample_initzero", outputdt=delta(hours=1))
pset.execute(AdvectionRK4, runtime=delta(hours=24), dt=delta(minutes=5), output_file=output_file)

# Plot the results
Particle_data = output_file.load()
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
plt.savefig("../figures/tutorial_sampling_initzero.png")

# Sampling velocity fields
def SampleVel_correct(particle, fieldset, time):
    u, v = fieldset.UV[particle]

pset.execute(SampleVel_correct)

# Sampling initial values
class SampleParticleOnce(JITParticle):
    temperature = Field('temperature', dtype=np.float32, to_write='once')

pset = ParticleSet(fieldset=fieldset, pclass=SampleParticleOnce, lon=lon, lat=lat, time=time)
pset.execute(sample_kernel, dt=0)

output_file = pset.ParticleFile(name="WriteOnce.zarr", outputdt=delta(hours=1))
pset.execute(AdvectionRK4, runtime=delta(hours=24), dt=delta(minutes=5), output_file=output_file)

Particle_data = output_file.load()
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
plt.savefig("../figures/tutorial_sampling_once.png")
