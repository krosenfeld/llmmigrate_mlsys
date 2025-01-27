
import parcels
import numpy as np
from datetime import timedelta as delta
import matplotlib.pyplot as plt

def radial_rotation_fieldset(xdim=201, ydim=201):
    """Define a radial rotation fieldset."""
    a = b = 20000
    lon = np.linspace(-a / 2, a / 2, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    omega = 2 * np.pi / delta(days=1).total_seconds()
    for i in range(lon.size):
        for j in range(lat.size):
            r = np.sqrt(lon[i]**2 + lat[j]**2)
            phi = np.arctan2(lon[i], lat[j])
            R[j, i] = r
            r, phi = np.sqrt((lon[i] - dx / 2)**2 + lat[j]**2), np.arctan2(lon[i] - dx / 2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            r, phi = np.sqrt(lon[i]**2 + (lat[j] - dy / 2)**2), np.arctan2(lon[i], lat[j] - dy / 2)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def double_gyre_fieldset(times, xdim=51, ydim=51):
    """Create a double gyre fieldset."""
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]
                f = delta * np.sin(omega * time) * x1**2 + (1 - 2 * delta * np.sin(omega * time)) * x1
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x2)
                V[t, j, i] = np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * x2) * (2 * delta * np.sin(omega * time) * x1 + 1 - 2 * delta * np.sin(omega * time))

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def bickley_jet_fieldset(times, xdim=51, ydim=51):
    """Create a Bickley Jet fieldset."""
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1, k2, k3 = 2 * 1 / r0, 2 * 2 / r0, 2 * 3 / r0
    eps1, eps2, eps3 = 0.075, 0.4, 0.3
    c3, c2 = 0.461 * U0, 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1) / 2.0) * (k2 / k1) * (c2 - c3)

    a, b = np.pi * r0, 7000.0
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b / 2, b / 2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            x1 = lon[i] - dx / 2
            x2 = lat[j] - dy / 2
            for t in range(len(times)):
                time = times[t]

                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x1)
                F2 = f2 * np.exp(1j * k2 * x1)
                F3 = f3 * np.exp(1j * k3 * x1)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j * k1 * F1, 1j * k2 * F2, 1j * k3 * F3]))
                U[t, j, i] = U0 / (np.cosh(x2 / L) ** 2) + 2 * U0 * np.sinh(x2 / L) / (np.cosh(x2 / L) ** 3) * G
                V[t, j, i] = U0 * L * (1.0 / np.cosh(x2 / L)) ** 2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation)
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset

def update_radius(particle, fieldset, time):
    """Update the radius of the particle."""
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]

class MyParticle(parcels.ScipyParticle):
    """Custom particle class with additional variables."""
    fieldsetRR = radial_rotation_fieldset()
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=fieldsetRR.R)

def zonal_boundary_condition(particle, fieldset, time):
    """Apply periodic boundary conditions in the zonal direction."""
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west

def main(args=None):
    """Main function to run the simulations."""
    fieldsetRR = radial_rotation_fieldset()

    pset = parcels.ParticleSet(fieldsetRR, pclass=MyParticle, lon=0, lat=4e3, time=0)

    pset.execute(
        pset.Kernel(update_radius) + parcels.AdvectionAnalytical,
        runtime=delta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    fieldsetDG = double_gyre_fieldset(times=np.arange(0, 3.1, 0.1))

    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)

    psetAA.execute(
        parcels.AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    psetRK4 = parcels.ParticleSet(fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

    fieldsetBJ = bickley_jet_fieldset(times=np.arange(0, 1.1, 0.1) * 86400)

    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    psetAA = parcels.ParticleSet(fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0)

    psetAA.execute(
        parcels.AdvectionAnalytical + psetAA.Kernel(zonal_boundary_condition),
        dt=np.inf,
        runtime=delta(days=1),
    )

    psetRK4 = parcels.ParticleSet(fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(zonal_boundary_condition),
        dt=delta(minutes=5),
        runtime=delta(days=1),
    )

    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
