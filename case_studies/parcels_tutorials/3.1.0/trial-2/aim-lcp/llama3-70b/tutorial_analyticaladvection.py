
import numpy as np
from parcels import FieldSet, ParticleSet, JITParticle, ScipyParticle, AdvectionRK4, AdvectionAnalytical
from datetime import timedelta as delta

def create_fieldset_double_gyre(times):
    U = np.zeros((times.size, 100, 200), dtype=np.float32)
    V = np.zeros((times.size, 100, 200), dtype=np.float32)

    for i in range(200):
        for j in range(100):
            x1 = 2 * np.pi * (i - 0.5) / 200
            y1 = 2 * np.pi * (j - 0.5) / 100
            for t in range(len(times)):
                time = times[t]
                U[t, j, i] = -np.sin(np.pi * x1) * np.cos(np.pi * y1) * np.cos(time / 10)
                V[t, j, i] = np.cos(np.pi * x1) * np.sin(np.pi * y1) * np.cos(time / 10)

    lon = np.linspace(0, 2, 200, dtype=np.float32)
    lat = np.linspace(0, 1, 100, dtype=np.float32)
    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=True if len(times) == 1 else False)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def create_fieldset_bickley_jet(times):
    U = np.zeros((times.size, 200, 199), dtype=np.float32)
    V = np.zeros((times.size, 200, 199), dtype=np.float32)

    for i in range(199):
        for j in range(200):
            x1 = i * 100
            x2 = j * 100 - 10000
            for t in range(len(times)):
                time = times[t] * 86400
                f1 = np.exp(-1j * 2 * np.pi / (40.0 * 86400) * time)
                f2 = np.exp(-1j * 2 * np.pi / (20.0 * 86400) * time)
                f3 = np.exp(-1j * 2 * np.pi / (10.0 * 86400) * time)
                F1 = f1 * np.exp(1j * 2 * np.pi / 40000 * x1)
                F2 = f2 * np.exp(1j * 2 * np.pi / 20000 * x1)
                F3 = f3 * np.exp(1j * 2 * np.pi / 10000 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * 2 * np.pi / 40000 * F1, 1j * 2 * np.pi / 20000 * F2, 1j * 2 * np.pi / 10000 * F3]))
                U[t, j, i] = 0.05 / (np.cosh(x2 / 15000) ** 2) + 0.01 * np.sinh(x2 / 15000) / (np.cosh(x2 / 15000) ** 3) * G
                V[t, j, i] = 0.05 * 15000 * (1.0 / np.cosh(x2 / 15000)) ** 2 * G_x

    lon = np.linspace(0, 19900, 199, dtype=np.float32)
    lat = np.linspace(-100, 100, 200, dtype=np.float32)
    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=True if len(times) == 1 else False)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def add_zonal_halo(fieldset):
    fieldset.add_constant("halo_west", fieldset.U.grid.lon[0])
    fieldset.add_constant("halo_east", fieldset.U.grid.lon[-1])
    fieldset.add_periodic_halo(zonal=True)

def create_particle_set(fieldset, lon, lat):
    return ParticleSet.from_list(fieldset, JITParticle, lon=lon, lat=lat)

def run_simulation(particle_set, kernel, end_time):
    particle_set.execute(kernel, endtime=end_time)

if __name__ == "__main__":
    times = np.arange(0, 100, 1)
    fieldset_double_gyre = create_fieldset_double_gyre(times)
    fieldset_bickley_jet = create_fieldset_bickley_jet(times)
    add_zonal_halo(fieldset_bickley_jet)

    lon = [1.5]
    lat = [0.5]
    particle_set_double_gyre = create_particle_set(fieldset_double_gyre, lon, lat)
    particle_set_bickley_jet = create_particle_set(fieldset_bickley_jet, lon, lat)

    run_simulation(particle_set_double_gyre, AdvectionRK4, delta(days=10))
    run_simulation(particle_set_bickley_jet, AdvectionAnalytical, delta(days=10))
