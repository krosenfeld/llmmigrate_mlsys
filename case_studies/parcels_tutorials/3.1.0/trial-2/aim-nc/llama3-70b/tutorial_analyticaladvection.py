
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode
import numpy as np
import matplotlib.pyplot as plt

# Define the fields for Double Gyre
def double_gyre_fieldset(times, lon, lat):
    U = np.zeros((len(times), len(lat), len(lon)), dtype=np.float32)
    V = np.zeros((len(times), len(lat), len(lon)), dtype=np.float32)
    
    delta = 0.1
    omega = 2 * np.pi / 10
    
    for t in range(len(times)):
        time = times[t]
        for i in range(len(lon)):
            x1 = lon[i] - delta / 2
            for j in range(len(lat)):
                x2 = lat[j] - delta / 2
                U[t, j, i] = -np.pi * np.sin(np.pi * x1) * np.cos(np.pi * x2)
                V[t, j, i] = np.pi * np.cos(np.pi * x1) * np.sin(np.pi * x2) + omega * x2
                
    data = {'U': U, 'V': V}
    dimensions = {'lon': lon, 'lat': lat, 'time': times}
    return FieldSet.from_data(data, dimensions, mesh='flat')

# Define the fields for Bickley Jet
def bickley_jet_fieldset(times, lon, lat):
    U = np.zeros((len(times), len(lat), len(lon)), dtype=np.float32)
    V = np.zeros((len(times), len(lat), len(lon)), dtype=np.float32)
    
    L = 19900.0
    U0 = 1.0
    
    k1, k2, k3 = 2 * np.pi / 40000, 2 * np.pi / 20000, 2 * np.pi / 10000
    c1, c2, c3 = 0.065, 0.035, 0.015
    eps1, eps2, eps3 = 0.028, 0.012, 0.004
    
    for t in range(len(times)):
        time = times[t]
        for i in range(len(lon)):
            x1 = lon[i] - 100
            for j in range(len(lat)):
                x2 = lat[j] - 100
                
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))
                
                U[t, j, i] = (U0 / (np.cosh(x2 / L) ** 2)
                             + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G)
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x
                
    data = {'U': U, 'V': V}
    dimensions = {'lon': lon, 'lat': lat, 'time': times}
    return FieldSet.from_data(data, dimensions, mesh='flat')

# Define the zonal boundary condition
def zonal_bc(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west

# Simulate Double Gyre
times = np.arange(0, 100, 1)
lon = np.arange(-20, 60, 1)
lat = np.arange(-40, 40, 1)

fieldset_dg = double_gyre_fieldset(times, lon, lat)

pset_dg = ParticleSet(fieldset=fieldset_dg, pclass=JITParticle, lon=X, lat=Y)
output = pset_dg.ParticleFile(name="double_gyre", outputdt=10)
kernel = AdvectionRK4 + zonal_bc
pset_dg.execute(kernel, endtime=100, dt=1)

# Simulate Bickley Jet
times = np.arange(0, 200, 1)
lon = np.arange(-250, 250, 1)
lat = np.arange(-150, 150, 1)

fieldset_bj = bickley_jet_fieldset(times, lon, lat)
fieldset_bj.add_constant('halo_west', -250.0)
fieldset_bj.add_constant('halo_east', 250.0)

pset_bj = ParticleSet(fieldset=fieldset_bj, pclass=JITParticle, lon=X, lat=Y)
output = pset_bj.ParticleFile(name="bickley_jet", outputdt=10)
kernel = AdvectionRK4 + zonal_bc
pset_bj.execute(kernel, endtime=200, dt=1)

# Plot the results
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.scatter(pset_dg.lon, pset_dg.lat, s=0.5)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Double Gyre')

plt.subplot(122)
plt.scatter(pset_bj.lon, pset_bj.lat, s=0.5)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Bickley Jet')

plt.show()
