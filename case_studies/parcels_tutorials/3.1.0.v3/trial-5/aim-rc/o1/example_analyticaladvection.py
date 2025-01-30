import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt

import parcels

# -------------------------------------------------------------------
# Optional definition for AdvectionAnalytical, if it's not in your Parcels install
# If your Parcels version already includes an 'AdvectionAnalytical' kernel,
# you can remove this definition or replace it as needed.
# Here, we alias AdvectionAnalytical to the built-in AdvectionEE kernel for demonstration.
# -------------------------------------------------------------------
try:
    from parcels.kernels import AdvectionAnalytical
except ImportError:
    from parcels.kernels import AdvectionEE
    AdvectionAnalytical = AdvectionEE

# -------------------------------------------------------------------
# Radial Rotation Fieldset
# -------------------------------------------------------------------
def radialrotation_fieldset(xdim=201, ydim=201):
    """
    Creates a 2D fieldset that rotates parcels around the origin (lon=0, lat=0)
    with constant angular velocity. Uses C-grid staggering for velocity fields.
    """
    a = b = 20000
    lon = np.linspace(-a/2, a/2, xdim, dtype=np.float32)
    lat = np.linspace(-b/2, b/2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((lat.size, lon.size), dtype=np.float32)
    V = np.zeros((lat.size, lon.size), dtype=np.float32)
    R = np.zeros((lat.size, lon.size), dtype=np.float32)

    def calc_r_phi(ln, lt):
        return np.sqrt(ln**2 + lt**2), np.arctan2(ln, lt)

    # One full rotation in 24 hours
    omega = 2 * np.pi / timedelta(days=1).total_seconds()

    # Staggering each velocity component on the C-grid
    for i in range(lon.size):
        for j in range(lat.size):
            r, phi = calc_r_phi(lon[i], lat[j])
            R[j, i] = r
            # V at (lon - dx/2, lat)
            r, phi = calc_r_phi(lon[i] - dx/2, lat[j])
            V[j, i] = -omega * r * np.sin(phi)
            # U at (lon, lat - dy/2)
            r, phi = calc_r_phi(lon[i], lat[j] - dy/2)
            U[j, i] = omega * r * np.cos(phi)

    data = {"U": U, "V": V, "R": R}
    dimensions = {"lon": lon, "lat": lat}
    fieldset = parcels.FieldSet.from_data(data, dimensions, mesh="flat")
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


# -------------------------------------------------------------------
# Double Gyre Fieldset
# -------------------------------------------------------------------
def doublegyre_fieldset(times, xdim=51, ydim=51):
    """
    Double Gyre flow, implemented following Froyland and Padberg (2009).
    Uses C-grid staggering for velocity.
    """
    A = 0.25
    delta = 0.25
    omega = 2 * np.pi

    a, b = 2, 1  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(0, b, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)

    for i in range(lon.size):
        for j in range(lat.size):
            # Coordinates for C-grid staggering
            x_stag = lon[i] - dx/2
            y_stag = lat[j] - dy/2
            for t in range(len(times)):
                time = times[t]
                f = (delta * np.sin(omega * time) * x_stag**2
                     + (1 - 2*delta*np.sin(omega*time)) * x_stag)
                U[t, j, i] = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * y_stag)
                V[t, j, i] = (np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * y_stag)
                              * (2*delta*np.sin(omega*time)*x_stag + 1
                                 - 2*delta*np.sin(omega*time)))

    data = {"U": U, "V": V}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


# -------------------------------------------------------------------
# Bickley Jet Fieldset
# -------------------------------------------------------------------
def bickleyjet_fieldset(times, xdim=51, ydim=51):
    """
    Bickley Jet field, implemented as in Hadjighasem et al. (2017).
    Uses C-grid staggering for velocity.
    """
    U0 = 0.06266
    L = 1770.0
    r0 = 6371.0
    k1 = 2 * 1 / r0
    k2 = 2 * 2 / r0
    k3 = 2 * 3 / r0
    eps1 = 0.075
    eps2 = 0.4
    eps3 = 0.3
    c3 = 0.461 * U0
    c2 = 0.205 * U0
    c1 = c3 + ((np.sqrt(5) - 1)/2.0) * (k2/k1) * (c2 - c3)

    a, b = np.pi * r0, 7000.0  # domain size
    lon = np.linspace(0, a, xdim, dtype=np.float32)
    lat = np.linspace(-b/2, b/2, ydim, dtype=np.float32)
    dx, dy = lon[2] - lon[1], lat[2] - lat[1]

    U = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    V = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)
    P = np.zeros((times.size, lat.size, lon.size), dtype=np.float32)  # optional pressure field

    for i in range(lon.size):
        for j in range(lat.size):
            x_stag = lon[i] - dx/2
            y_stag = lat[j] - dy/2
            for t in range(len(times)):
                time = times[t]
                f1 = eps1 * np.exp(-1j * k1 * c1 * time)
                f2 = eps2 * np.exp(-1j * k2 * c2 * time)
                f3 = eps3 * np.exp(-1j * k3 * c3 * time)
                F1 = f1 * np.exp(1j * k1 * x_stag)
                F2 = f2 * np.exp(1j * k2 * x_stag)
                F3 = f3 * np.exp(1j * k3 * x_stag)
                G = np.real(np.sum([F1, F2, F3]))
                G_x = np.real(np.sum([1j*k1*F1, 1j*k2*F2, 1j*k3*F3]))
                U[t, j, i] = (U0 / (np.cosh(y_stag/L)**2)
                              + 2*U0*np.sinh(y_stag/L)/(np.cosh(y_stag/L)**3)*G)
                V[t, j, i] = U0 * L * (1.0/np.cosh(y_stag/L))**2 * G_x

    data = {"U": U, "V": V, "P": P}
    dimensions = {"lon": lon, "lat": lat, "time": times}
    allow_time_extrapolation = True if len(times) == 1 else False

    fieldset = parcels.FieldSet.from_data(
        data, dimensions, mesh="flat", allow_time_extrapolation=allow_time_extrapolation
    )
    fieldset.U.interp_method = "cgrid_velocity"
    fieldset.V.interp_method = "cgrid_velocity"
    return fieldset


# -------------------------------------------------------------------
# Kernel to update radius from the radialrotation_fieldset
# -------------------------------------------------------------------
def UpdateR(particle, fieldset, time):
    particle.radius = fieldset.R[time, particle.depth, particle.lat, particle.lon]


# -------------------------------------------------------------------
# Custom Particle class
# We store radius and radius_start in Variables.
# To set radius_start from the radialrotation_fieldset at initialisation,
# we define a custom init function (the older approach 'initial=fieldsetRR.R'
# is not supported in recent Parcels versions).
# -------------------------------------------------------------------
class MyParticle(parcels.ScipyParticle):
    radius = parcels.Variable("radius", dtype=np.float32, initial=0.0)
    radius_start = parcels.Variable("radius_start", dtype=np.float32, initial=0.0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # On creation, set radius_start from the radialrotation_fieldset
        # We assume that the fieldset for radial rotation is the same as the pset's FieldSet
        # If a user wants a different fieldset, they'd need to pass it in or embed logic here
        self.radius_start = self.fieldset.R[self.time, self.depth, self.lat, self.lon]


# -------------------------------------------------------------------
# Kernel for Zonal Periodic Boundary Condition
# -------------------------------------------------------------------
def ZonalBC(particle, fieldset, time):
    if particle.lon < fieldset.halo_west:
        particle.lon += fieldset.halo_east - fieldset.halo_west
    elif particle.lon > fieldset.halo_east:
        particle.lon -= fieldset.halo_east - fieldset.halo_west


# -------------------------------------------------------------------
# Main function with demonstration usage
# -------------------------------------------------------------------
def main(args=None):
    # 1) Radial Rotation example
    fieldsetRR = radialrotation_fieldset()

    # Create a single MyParticle at (lon=0, lat=4e3)
    pset = parcels.ParticleSet(fieldset=fieldsetRR, pclass=MyParticle, lon=[0], lat=[4000], time=0)

    # Execute with the UpdateR kernel plus an 'analytical' advection
    pset.execute(
        parcels.Kernel(UpdateR) + AdvectionAnalytical,
        runtime=timedelta(hours=24),
        dt=np.inf,
    )

    print(f"Particle radius at start of run {pset.radius_start[0]}")
    print(f"Particle radius at end of run {pset.radius[0]}")
    print(f"Change in Particle radius {pset.radius[0] - pset.radius_start[0]}")

    # 2) Double Gyre example
    fieldsetDG = doublegyre_fieldset(times=np.arange(0, 3.1, 0.1))

    # Create a meshgrid of particles
    X, Y = np.meshgrid(np.arange(0.15, 1.85, 0.1), np.arange(0.15, 0.85, 0.1))
    psetAA = parcels.ParticleSet(fieldset=fieldsetDG, pclass=parcels.ScipyParticle, lon=X, lat=Y)

    # AdvectionAnalytical approach
    psetAA.execute(
        AdvectionAnalytical,
        dt=np.inf,
        runtime=3,
    )

    # For comparison, an RK4 approach
    psetRK4 = parcels.ParticleSet(fieldset=fieldsetDG, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(parcels.AdvectionRK4, dt=0.01, runtime=3)

    # Plot results for Double Gyre
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Double Gyre end positions")
    plt.show()

    # 3) Bickley Jet example
    fieldsetBJ = bickleyjet_fieldset(times=np.arange(0, 1.1, 0.1)*86400)

    # Add a zonal periodic halo
    fieldsetBJ.add_constant("halo_west", fieldsetBJ.U.grid.lon[0])
    fieldsetBJ.add_constant("halo_east", fieldsetBJ.U.grid.lon[-1])
    fieldsetBJ.add_periodic_halo(zonal=True)

    # Particle positions
    X, Y = np.meshgrid(np.arange(0, 19900, 100), np.arange(-100, 100, 100))

    # Analytical advection + Zonal BC
    psetAA = parcels.ParticleSet(fieldset=fieldsetBJ, pclass=parcels.ScipyParticle, lon=X, lat=Y, time=0)
    psetAA.execute(
        AdvectionAnalytical + psetAA.Kernel(ZonalBC),
        dt=np.inf,
        runtime=timedelta(days=1),
    )

    # RK4 approach + Zonal BC
    psetRK4 = parcels.ParticleSet(fieldset=fieldsetBJ, pclass=parcels.JITParticle, lon=X, lat=Y)
    psetRK4.execute(
        parcels.AdvectionRK4 + psetRK4.Kernel(ZonalBC),
        dt=timedelta(minutes=5),
        runtime=timedelta(days=1),
    )

    # Compare final positions
    plt.figure()
    plt.plot(psetRK4.lon, psetRK4.lat, "r.", label="RK4")
    plt.plot(psetAA.lon, psetAA.lat, "b.", label="Analytical")
    plt.legend()
    plt.title("Bickley Jet end positions")
    plt.show()


# -------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------
if __name__ == "__main__":
    main()