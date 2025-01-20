
import numpy as np
from parcels import FieldSet, ParticleSet, JITParticle, AdvectionRK4, ErrorCode
from datetime import timedelta

def create_fieldset_double_gyre(times, lon, lat):
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - 0.5
            x2 = lat[j] - 0.5
            for t in range(len(times)):
                time = times[t]
                f = np.sin(np.pi * x1) * np.cos(np.pi * x2)
                U[t, j, i] = -np.pi * np.cos(np.pi * x1) * np.sin(np.pi * x2) / 10
                V[t, j, i] = np.pi * np.sin(np.pi * x1) * np.cos(np.pi * x2) / 10

    data = {'U': U, 'V': V}
    dimensions = {'lon': lon, 'lat': lat, 'time': times}
    fieldset = FieldSet.from_data(data, dimensions, mesh='flat')
    return fieldset

def create_fieldset_bickley_jet(times, lon, lat):
    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - 0.5
            x2 = lat[j] - 0.5
            for t in range(len(times)):
                time = times[t]
                f1 = np.exp(-1j * 2 * np.pi / 40 * time)
                f2 = np.exp(-1j * 4 * np.pi / 40 * time)
                f3 = np.exp(-1j * 6 * np.pi / 40 * time)
                F1 = f1 * np.exp(1j * 2 * np.pi / 40 * x1)
                F2 = f2 * np.exp(1j * 4 * np.pi / 40 * x1)
                F3 = f3 * np.exp(1j * 6 * np.pi / 40 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * 2 * np.pi / 40 * F1, 1j * 4 * np.pi / 40 * F2, 1j * 6 * np.pi / 40 * F3]))
                U[t, j, i] = (10 / (np.cosh(x2 / 20) ** 2) + 2 * 10 * np.sinh(x2 / 20) / (np.cosh(x2 / 20) ** 3) * G)
                V[t, j, i] = 10 * 20 * (1.0 / np.cosh(x2 / 20)) ** 2 * G_x

    data = {'U': U, 'V': V}
    dimensions = {'lon': lon, 'lat': lat, 'time': times}
    fieldset = FieldSet.from_data(data, dimensions, mesh='flat')
    return fieldset

def zonal_bc(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west

def simulate_particles(fieldset, lon, lat, dt, runtime):
    pset = ParticleSet(fieldset, JITParticle, lon=lon, lat=lat)
    output_file = pset.ParticleFile(name="particles.nc", outputdt=timedelta(hours=1))
    kernels = AdvectionRK4 + pset.Kernel(zonal_bc)
    pset.execute(kernels, dt=dt, runtime=runtime, output_file=output_file)

# Create fieldsets
times_double_gyre = np.arange(0, 10, 0.1)
lon_double_gyre = np.arange(-20, 20, 0.5)
lat_double_gyre = np.arange(-20, 20, 0.5)
fieldset_double_gyre = create_fieldset_double_gyre(times_double_gyre, lon_double_gyre, lat_double_gyre)

times_bickley_jet = np.arange(0, 10, 0.1)
lon_bickley_jet = np.arange(-40, 40, 0.5)
lat_bickley_jet = np.arange(-20, 20, 0.5)
fieldset_bickley_jet = create_fieldset_bickley_jet(times_bickley_jet, lon_bickley_jet, lat_bickley_jet)

# Simulate particles
simulate_particles(fieldset_double_gyre, lon_double_gyre, lat_double_gyre, timedelta(minutes=10), timedelta(days=10))
simulate_particles(fieldset_bickley_jet, lon_bickley_jet, lat_bickley_jet, timedelta(minutes=10), timedelta(days=10))
