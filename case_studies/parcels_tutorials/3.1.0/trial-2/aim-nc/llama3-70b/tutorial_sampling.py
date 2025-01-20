
import numpy as np
import matplotlib.pyplot as plt
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode
from datetime import timedelta

# Load the fieldset
data_path = 'path/to/your/data.nc'
fs = FieldSet.from_netcdf(data_path)

# Create a particle set
pset = ParticleSet(fieldset=fs, pclass=JITParticle, lon=np.array([5.0]), lat=np.array([45.0]), time=[0])

# Define a sample kernel to get the temperature at particle locations
def sample_kernel(particle, fieldset, time):
    particle.temperature = fieldset.T[time, particle.lon, particle.lat, 0]

# Execute the sampling kernel
pset.execute(sample_kernel, endtime=timedelta(days=1), dt=timedelta(hours=1))

# Plot the results
plt.figure()
plt.scatter(pset.lon, pset.lat, c=pset.temperature)
plt.colorbar(label='Temperature [$^{\circ}$C]')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()

# Sampling velocity fields
def sample_vel_kernel(particle, fieldset, time):
    u, v = fieldset.UV[time, particle.lon, particle.lat, 0]
    particle.u = u
    particle.v = v

pset.execute(sample_vel_kernel, endtime=timedelta(days=1), dt=timedelta(hours=1))

# Plot the results
plt.figure()
plt.quiver(pset.lon, pset.lat, pset.u, pset.v)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()

# Sampling initial values
class SampleParticleOnce(JITParticle):
    temperature = pset.Variable('temperature', dtype=np.float32, to_write='once')

pset = ParticleSet(fieldset=fs, pclass=SampleParticleOnce, lon=np.array([5.0]), lat=np.array([45.0]), time=[0])

pset.execute(sample_kernel, endtime=timedelta(days=1), dt=timedelta(hours=1))

# Plot the results
plt.figure()
plt.scatter(pset.lon, pset.lat, c=pset.temperature)
plt.colorbar(label='Initial Temperature [$^{\circ}$C]')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()
