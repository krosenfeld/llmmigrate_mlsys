
import numpy as np
from parcels import FieldSet, ParticleSet, JITParticle, ScipyParticle, AdvectionRK4, AdvectionAnalytical, delta

def create_fieldset.DoubleGyre(times):
    U = np.zeros((times.size, 100, 200), dtype=np.float32)
    V = np.zeros((times.size, 100, 200), dtype=np.float32)

    for i in range(200):
        for j in range(100):
            x1 = 2 * np.pi * i / 200
            y1 = 2 * np.pi * j / 100
            for t in range(len(times)):
                time = times[t]
                U[t, j, i] = -np.sin(np.pi * (x1 - time)) * np.cos(np.pi * y1)
                V[t, j, i] = np.cos(np.pi * (x1 - time)) * np.sin(np.pi * y1)

    data = {"U": U, "V": V}
    dimensions = {"lon": np.linspace(0, 2, 200), "lat": np.linspace(0, 1, 100), "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def create_fieldset.BickleyJet(times):
    U = np.zeros((times.size, 100, 200), dtype=np.float32)
    V = np.zeros((times.size, 100, 200), dtype=np.float32)

    for i in range(200):
        for j in range(100):
            x1 = 2 * np.pi * i / 200
            y1 = 2 * np.pi * j / 100
            for t in range(len(times)):
                time = times[t]
                f1 = np.exp(-1j * 2 * np.pi * 0.5 * time)
                f2 = np.exp(-1j * 2 * np.pi * time)
                f3 = np.exp(-1j * 2 * np.pi * 2 * time)
                F1 = f1 * np.exp(1j * 2 * np.pi * 0.5 * x1)
                F2 = f2 * np.exp(1j * 2 * np.pi * x1)
                F3 = f3 * np.exp(1j * 2 * np.pi * 2 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * 2 * np.pi * 0.5 * F1, 1j * 2 * np.pi * F2, 1j * 4 * np.pi * F3]))
                U[t, j, i] = 0.5 + 2 * np.sinh(y1) / (np.cosh(y1) ** 2) * G
                V[t, j, i] = 2 * np.cosh(y1) ** -2 * G_x

    data = {"U": U, "V": V}
    dimensions = {"lon": np.linspace(0, 19900, 200), "lat": np.linspace(-100, 100, 100), "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def add_zonal_halo(fieldset):
    fieldset.add_constant("halo_west", fieldset.U.grid.lon[0])
    fieldset.add_constant("halo_east", fieldset.U.grid.lon[-1])
    fieldset.add_periodic_halo(zonal=True)

def zonal_bc(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west

def simulate_particles(fieldset, kernel, dt, runtime):
    X, Y = np.meshgrid(np.linspace(0, 2, 200), np.linspace(0, 1, 100))
    pset = ParticleSet.from_list(kernel, fieldset, [(x, y) for x, y in zip(X.ravel(), Y.ravel())])
    pset.execute(kernel, endtime=runtime, dt=dt)

def main():
    times_double_gyre = np.arange(0, 10, 0.1)
    times_bickley_jet = np.arange(0, 10, 0.1)

    fieldset_double_gyre = create_fieldset.DoubleGyre(times_double_gyre)
    fieldset_bickley_jet = create_fieldset.BickleyJet(times_bickley_jet)

    add_zonal_halo(fieldset_bickley_jet)

    simulate_particles(fieldset_double_gyre, AdvectionRK4, 0.1, 10)
    simulate_particles(fieldset_bickley_jet, AdvectionAnalytical + zonal_bc, 0.1, 10)

if __name__ == "__main__":
    main()
