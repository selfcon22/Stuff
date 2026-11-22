#!/usr/bin/env python3
"""
Stress field around an open (unloaded) circular hole in an orthotropic
composite plate subjected to COMBINED membrane (Nx, Ny, Nxy) and bending
(Mx, My, Mxy) resultants.

Method
------
Because the problem is linear, the membrane and bending contributions are
superposed.  For a homogeneous orthotropic plate the remote in-plane stress
at a through-thickness coordinate z (mid-plane at z = 0) is

        sigma_x*(z)  =  Nx /h + 12 z Mx /h**3
        sigma_y*(z)  =  Ny /h + 12 z My /h**3
        tau_xy*(z)   =  Nxy/h + 12 z Mxy/h**3

At z = +/- h/2 this reduces to the extreme-fibre stresses N/h +/- 6 M/h**2.

Lekhnitskii's complex-variable solution is then applied to these remote
stresses to obtain the perturbation caused by the traction-free circular
hole.  The complex parameters mu1, mu2 are the roots of

        a11 mu**4 - 2 a16 mu**3 + (2 a12 + a66) mu**2
                  - 2 a26 mu + a22 = 0

where a_ij are the components of the (rotated) plane-stress compliance matrix.
Expressions follow Esp (2007) / Lekhnitskii (1987), as implemented in the
open-source `bjsfm` package.

References
----------
[1] S. G. Lekhnitskii, "Anisotropic Plates", Gordon and Breach, 1987.
[2] B. Esp, "Stress distribution and strength prediction of composite
    laminates with multiple holes", PhD thesis, UTA, 2007.

Requirements
------------
numpy (required), matplotlib (optional, for the demo plot).

Usage
-----
Run this file directly for a demonstration, or import the class
`OrthotropicHoleCombined` and call `set_loads()` then `stress(x, y, z=...)`
or `boundary_stress(z=...)`.

Notes
-----
* The plate is assumed infinite in-plane (hole diameter << plate width).
* Through-thickness stress varies linearly in z (homogeneous plate).  For a
  non-homogeneous laminate use CLPT ply-by-ply instead.
* Thin-plate bending SCF is taken equal to the membrane SCF; 3-D effects near
  the hole are neglected.
* Lekhnitskii's formulation requires two distinct complex roots mu1, mu2;
  the exactly isotropic limiting case (mu1 = mu2 = i) is not handled here.
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Orthotropic material (typical IM7/8552 graphite/epoxy, in the 1-2 axes)
# ---------------------------------------------------------------------------
E1   = 161.0e9   # Pa   longitudinal Young's modulus
E2   = 11.4e9    # Pa   transverse Young's modulus
NU12 = 0.32      #      major Poisson's ratio
G12  = 5.17e9    # Pa   in-plane shear modulus

H         = 0.004   # m   plate thickness (4 mm)
DIA       = 0.020   # m   hole diameter (20 mm)
FIBER_ANG = 0.0     # deg angle between material axis 1 and plate x-axis


def plane_stress_compliance(E1, E2, nu12, G12, angle_deg=0.0):
    """Return the 3x3 plane-stress compliance matrix [a] in the plate axes.

    The rotation of the material axes by `angle_deg` (counter-clockwise from
    the plate x-axis) is performed on the compliance matrix directly, using
    the standard transformation for orthotropic 2-D compliance.
    """
    a11 = 1.0 / E1
    a22 = 1.0 / E2
    a12 = -nu12 / E1
    a66 = 1.0 / G12
    a = np.array([[a11, a12, 0.0],
                  [a12, a22, 0.0],
                  [0.0, 0.0, a66]], dtype=float)

    ang = np.deg2rad(angle_deg)
    c, s = np.cos(ang), np.sin(ang)
    a11p = (a11 * c**4 + (2 * a12 + a66) * s**2 * c**2 + a22 * s**4)
    a22p = (a11 * s**4 + (2 * a12 + a66) * s**2 * c**2 + a22 * c**4)
    a12p = a12 + (a11 + a22 - 2 * a12 - a66) * s**2 * c**2
    a66p = a66 + 4.0 * (a11 + a22 - 2 * a12 - a66) * s**2 * c**2
    a16p = ((a22 * s**2 - a11 * c**2 + 0.5 * (2 * a12 + a66) *
             np.cos(2 * ang)) * np.sin(2 * ang))
    a26p = ((a22 * c**2 - a11 * s**2 - 0.5 * (2 * a12 + a66) *
             np.cos(2 * ang)) * np.sin(2 * ang))

    return np.array([[a11p, a12p, a16p],
                     [a12p, a22p, a26p],
                     [a16p, a26p, a66p]], dtype=float)


class OrthotropicHoleCombined:
    """Lekhnitskii solution for a traction-free circular hole in an infinite
    orthotropic plate under combined membrane + bending resultants.

    Parameters
    ----------
    compliance : array_like (3, 3)
        Plane-stress compliance matrix in the plate (x, y) axes.
    thickness : float
        Laminate thickness.
    hole_diameter : float
        Diameter of the circular hole.
    """

    def __init__(self, compliance, thickness, hole_diameter):
        self.a = np.asarray(compliance, dtype=float)
        self.h = float(thickness)
        self.r = float(hole_diameter) / 2.0

        self.mu1, self.mu2 = self._characteristic_roots()

        # Resultants (initialised to zero)
        self.Nx = self.Ny = self.Nxy = 0.0
        self.Mx = self.My = self.Mxy = 0.0

    # ------------------------------------------------------------------
    def _characteristic_roots(self):
        """Solve a11 mu**4 - 2 a16 mu**3 + (2a12+a66) mu**2 - 2 a26 mu + a22 = 0.

        Returns the two roots with positive imaginary part.
        """
        a11, a12, a16 = self.a[0, 0], self.a[0, 1], self.a[0, 2]
        a22, a26, a66 = self.a[1, 1], self.a[1, 2], self.a[2, 2]
        coeffs = [a11, -2 * a16, (2 * a12 + a66), -2 * a26, a22]
        roots = np.roots(coeffs)
        upper = [r for r in roots if np.imag(r) > 0.0]
        if len(upper) < 2:
            raise ValueError("Could not find two roots with Im(mu) > 0; "
                             "check the compliance matrix.")
        mu1, mu2 = upper[0], upper[1]
        for i in range(len(upper)):
            for j in range(i + 1, len(upper)):
                if abs(upper[i] - upper[j]) > 1e-10:
                    mu1, mu2 = upper[i], upper[j]
                    break
        return mu1, mu2

    # ------------------------------------------------------------------
    def set_loads(self, Nx, Ny, Nxy, Mx, My, Mxy):
        """Store applied membrane and bending/moment resultants.

        Nx, Ny, Nxy : float
            Membrane force resultants (N/m), tension positive.
        Mx, My, Mxy : float
            Bending and twisting moment resultants (N), positive producing
            tension at z = +h/2.
        """
        self.Nx, self.Ny, self.Nxy = float(Nx), float(Ny), float(Nxy)
        self.Mx, self.My, self.Mxy = float(Mx), float(My), float(Mxy)

    # ------------------------------------------------------------------
    def remote_stresses(self, z=None):
        """Remote uniform stresses at through-thickness coordinate z.

        If z is None the top surface z = +h/2 is used.  z may be a scalar or
        an array.  Returns a (..., 3) array [sigma_x*, sigma_y*, tau_xy*].
        """
        if z is None:
            z = self.h / 2.0
        z = np.asarray(z, dtype=float)
        sx = self.Nx / self.h + 12.0 * z * self.Mx / self.h**3
        sy = self.Ny / self.h + 12.0 * z * self.My / self.h**3
        sxy = self.Nxy / self.h + 12.0 * z * self.Mxy / self.h**3
        return np.stack(np.broadcast_arrays(sx, sy, sxy), axis=-1)

    # ------------------------------------------------------------------
    def _far_field_constants(self, z):
        """Fourier constants alpha, beta for the remote stress state at z."""
        r = self.r
        remote = self.remote_stresses(z)
        sy_inf, sxy_inf, sx_inf = remote[..., 1], remote[..., 2], remote[..., 0]
        alpha = 0.5j * sxy_inf * r - 0.5 * sy_inf * r
        beta  = 0.5 * sxy_inf * r - 0.5j * sx_inf * r
        return alpha, beta

    # ------------------------------------------------------------------
    def _mapping(self, zc, mu):
        """Conformal mapping xi and helper eta, sign for a circular hole.

        xi = (zc +/- sqrt(zc**2 - a**2 - mu**2 b**2)) / (a - i mu b),
        with a = b = hole radius.  The branch is chosen so that |xi| >= 1.
        """
        a = b = self.r
        disc = np.sqrt(zc * zc - a * a - mu * mu * b * b)
        den = a - 1j * mu * b
        xi_plus  = (zc + disc) / den
        xi_minus = (zc - disc) / den
        use_plus = np.abs(xi_plus) >= np.abs(xi_minus)
        xi = np.where(use_plus, xi_plus, xi_minus)
        sign = np.where(use_plus, 1.0, -1.0)
        eta = sign * disc
        return xi, eta, 1.0 / den

    # ------------------------------------------------------------------
    def _phi_prime(self, zc, mu, C):
        """Derivative of the Lekhnitskii stress function Phi_k'(z_k)."""
        xi, eta, kappa = self._mapping(zc, mu)
        return -C / xi**2 * (1.0 + zc / eta) * kappa

    # ------------------------------------------------------------------
    def stress(self, x, y, z=None):
        """Total in-plane stresses at points (x, y) and thickness location z.

        x, y : array_like
            In-plane coordinates (m), outside the hole.
        z : float or array_like, optional
            Through-thickness coordinate (m).  Defaults to +h/2 (top surface).

        Returns an array of shape (..., 3) with [sigma_x, sigma_y, tau_xy].
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if z is None:
            z = self.h / 2.0
        z = np.asarray(z, dtype=float)
        x, y, z = np.broadcast_arrays(x, y, z)

        mu1, mu2 = self.mu1, self.mu2
        alpha, beta = self._far_field_constants(z)
        C1 = (beta - mu2 * alpha) / (mu1 - mu2)
        C2 = -(beta - mu1 * alpha) / (mu1 - mu2)

        z1 = x + mu1 * y
        z2 = x + mu2 * y
        p1 = self._phi_prime(z1, mu1, C1)
        p2 = self._phi_prime(z2, mu2, C2)

        remote = self.remote_stresses(z)
        sx  = 2.0 * np.real(mu1**2 * p1 + mu2**2 * p2) + remote[..., 0]
        sy  = 2.0 * np.real(p1 + p2) + remote[..., 1]
        sxy = -2.0 * np.real(mu1 * p1 + mu2 * p2) + remote[..., 2]

        return np.stack(np.broadcast_arrays(sx, sy, sxy), axis=-1)

    # ------------------------------------------------------------------
    def boundary_stress(self, z=None, num=360):
        """Hoop (tangential) stress on the hole edge r = R at thickness z.

        Returns theta (rad), sigma_theta and Kt = sigma_theta / sigma_nom,
        where sigma_nom is the largest remote stress magnitude at that z.
        """
        theta = np.linspace(0.0, 2 * np.pi, num, endpoint=False)
        x = self.r * np.cos(theta)
        y = self.r * np.sin(theta)
        sx, sy, _ = self.stress(x, y, z).T

        # On the traction-free boundary sigma_r = tau_rtheta = 0, so the
        # hoop stress equals the trace of the in-plane stress tensor.
        sigma_theta = sx + sy

        remote = self.remote_stresses(z)
        nominal = np.max(np.abs(remote), axis=-1)
        kt = sigma_theta / nominal if nominal != 0.0 else sigma_theta
        return theta, sigma_theta, kt


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------
def main():
    a = plane_stress_compliance(E1, E2, NU12, G12, FIBER_ANG)
    plate = OrthotropicHoleCombined(a, H, DIA)

    # Applied resultants: combined membrane + bending + torsion
    Nx, Ny, Nxy = 150_000.0, 40_000.0, 25_000.0     # N/m
    Mx, My, Mxy = 60.0, 30.0, -5.0                   # N
    plate.set_loads(Nx, Ny, Nxy, Mx, My, Mxy)

    print("Orthotropic composite plate with a central open hole (combined N + M)")
    print("=" * 76)
    print(f"E1={E1/1e9:.1f} GPa  E2={E2/1e9:.1f} GPa  "
          f"nu12={NU12:.3f}  G12={G12/1e9:.2f} GPa")
    print(f"thickness h={H*1000:.1f} mm   hole dia={DIA*1000:.1f} mm "
          f"   fiber angle={FIBER_ANG:.0f} deg")
    print(f"mu1 = {plate.mu1:.5f},  mu2 = {plate.mu2:.5f}")
    print(f"N = [{Nx/1e3:.1f}, {Ny/1e3:.1f}, {Nxy/1e3:.1f}] kN/m    "
          f"M = [{Mx}, {My}, {Mxy}] N")

    for label, z in [("top    z=+h/2", H / 2), ("bottom z=-h/2", -H / 2)]:
        rem = plate.remote_stresses(z)
        print(f"Remote stresses at {label} (MPa): "
              f"sx*={rem[...,0]/1e6:8.3f}, sy*={rem[...,1]/1e6:8.3f}, "
              f"txy*={rem[...,2]/1e6:8.3f}")

    # --- validation: closed-form Lekhnitskii SCF for uniaxial loading -------
    if abs(FIBER_ANG) < 1e-9:
        beta1, beta2 = abs(plate.mu1.imag), abs(plate.mu2.imag)
        kt_exact = 1.0 + beta1 + beta2
        print(f"Lekhnitskii closed-form Kt (uniaxial along axis 1) = {kt_exact:.3f}")

    for label, z in [("TOP (z=+h/2)", H / 2), ("BOTTOM (z=-h/2)", -H / 2)]:
        theta, sig_theta, kt = plate.boundary_stress(z=z)
        imax = int(np.argmax(sig_theta))
        imin = int(np.argmin(sig_theta))
        print("-" * 76)
        print(f"{label}:")
        print(f"  Max hoop stress {sig_theta[imax]/1e6:9.3f} MPa at "
              f"theta={np.rad2deg(theta[imax]):6.1f} deg  (Kt={kt[imax]:.3f})")
        print(f"  Min hoop stress {sig_theta[imin]/1e6:9.3f} MPa at "
              f"theta={np.rad2deg(theta[imin]):6.1f} deg")

    # Traction-free check on the hole edge at the top surface
    theta, _, _ = plate.boundary_stress()
    x = plate.r * np.cos(theta)
    y = plate.r * np.sin(theta)
    sx, sy, sxy = plate.stress(x, y, H / 2).T
    c, s = np.cos(theta), np.sin(theta)
    sr = sx * c**2 + sy * s**2 + 2 * sxy * s * c
    tau_rt = (sy - sx) * s * c + sxy * (c**2 - s**2)
    print("-" * 76)
    print(f"Traction-free check on r=R: max|sigma_r|={np.max(np.abs(sr))/1e6:.3e} MPa, "
          f"max|tau_rtheta|={np.max(np.abs(tau_rt))/1e6:.3e} MPa")

    # Optional plot.  Always save PNGs; open a window only with a GUI backend.
    try:
        import matplotlib
        import matplotlib.pyplot as plt

        out_dir = Path(__file__).parent

        fig1, ax1 = plt.subplots()
        for label, z, style in [("top z=+h/2", H / 2, "-"),
                                ("bottom z=-h/2", -H / 2, "--")]:
            th, sig, _ = plate.boundary_stress(z=z)
            ax1.plot(np.rad2deg(th), sig / 1e6, style, label=label)
        ax1.set_xlabel("theta [deg]")
        ax1.set_ylabel("hoop stress on hole edge [MPa]")
        ax1.set_title("Hoop stress at hole edge - combined N + M")
        ax1.grid(True)
        ax1.legend()
        p1 = out_dir / "open_hole_combined_hoop_vs_theta.png"
        fig1.savefig(p1, dpi=150, bbox_inches="tight")

        zs = np.linspace(-H / 2, H / 2, 101)
        hoop_at_90 = np.array([
            plate.boundary_stress(z=zz, num=720)[1][180] for zz in zs
        ])
        fig2, ax2 = plt.subplots()
        ax2.plot(zs * 1000, hoop_at_90 / 1e6)
        ax2.set_xlabel("z [mm]  (mid-plane = 0)")
        ax2.set_ylabel("hoop stress at theta=90 deg [MPa]")
        ax2.set_title("Through-thickness hoop stress at the hole edge")
        ax2.grid(True)
        p2 = out_dir / "open_hole_combined_hoop_vs_z.png"
        fig2.savefig(p2, dpi=150, bbox_inches="tight")

        print(f"Plots saved to {p1.name} and {p2.name}")

        non_interactive = {"agg", "canvas", "pdf", "pgf", "ps", "svg", "template"}
        if matplotlib.get_backend().lower() not in non_interactive:
            plt.show()
        plt.close("all")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
