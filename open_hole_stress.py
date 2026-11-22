#!/usr/bin/env python3
"""
Stress field around an open (unloaded) circular hole in an orthotropic
composite plate subjected to bending moments Mx, My and twisting moment Mxy.

Method
------
* Classical laminate plate theory is used to convert the applied moment
  resultants into the remote bending stresses at the plate surface:

        sigma_x*  =  6 Mx  / h**2
        sigma_y*  =  6 My  / h**2
        tau_xy*   =  6 Mxy / h**2

  (For a homogeneous plate sigma(z) = 12 z M / h**3, so at z = +/- h/2
  the extreme-fibre stress is 6 M / h**2.  The membrane stress-concentration
  solution is then applied to these remote bending stresses, which is the
  standard thin-plate engineering approach.)

* The perturbation due to the hole is obtained from Lekhnitskii's
  complex-variable anisotropic elasticity solution (infinite plate, traction
  free circular hole).  The stress functions are written in terms of the
  complex parameters mu1, mu2 -- the roots of the characteristic equation

        a11 mu**4 - 2 a16 mu**3 + (2 a12 + a66) mu**2
                  - 2 a26 mu + a22 = 0

  where a_ij are the components of the (rotated) plane-stress compliance
  matrix.  Expressions follow Esp (2007) / Lekhnitskii (1987), as
  implemented in the `bjsfm` open-source package.

References
----------
[1] S. G. Lekhnitskii, "Anisotropic Plates", Gordon and Breach, 1987.
[2] B. Esp, "Stress distribution and strength prediction of composite
    laminates with multiple holes", PhD thesis, UTA, 2007.
[3] J. M. Whitney, "Mechanics of Composite Materials", 2nd ed., Taylor &
    Francis, 1998 (bending of plates).

Requirements
------------
numpy (required), matplotlib (optional, for the demo plot).

Usage
-----
Run this file directly for a demonstration, or import the class
`OrthotropicHolePlate` and call `stress()` / `boundary_stress()`.

Notes
-----
* The plate is assumed infinite in-plane (hole diameter << plate width).
* Lekhnitskii's formulation requires two distinct complex roots mu1, mu2;
  the exactly isotropic limiting case (mu1 = mu2 = i) is not handled here.
* For thin plates the membrane SCF is applied to the extreme-fibre bending
  stress.  Three-dimensional/thick-plate effects near the hole are neglected.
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
    the standard transformation for orthotropic 2-D compliance (Eq. 9.6 [2]).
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


class OrthotropicHolePlate:
    """Lekhnitskii solution for a traction-free circular hole in an infinite
    orthotropic plate loaded at infinity by bending stresses.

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

        # Roots of the characteristic equation with positive imaginary part
        self.mu1, self.mu2 = self._characteristic_roots()

        # Far-field stress components (filled in by set_moments)
        self.sx_inf = self.sy_inf = self.sxy_inf = 0.0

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
        # Choose the pair that are not conjugates of each other
        mu1, mu2 = upper[0], upper[1]
        for i in range(len(upper)):
            for j in range(i + 1, len(upper)):
                if abs(upper[i] - upper[j]) > 1e-10:
                    mu1, mu2 = upper[i], upper[j]
                    break
        return mu1, mu2

    # ------------------------------------------------------------------
    def set_moments(self, Mx, My, Mxy):
        """Convert applied moment resultants into remote surface stresses.

        Mx, My, Mxy : float
            Moment resultants (N) -- i.e. moment per unit length for a plate,
            with Mxy the twisting moment.  Sign convention: positive moments
            produce tension at z = +h/2.
        """
        self.sx_inf  =  6.0 * Mx  / self.h**2
        self.sy_inf  =  6.0 * My  / self.h**2
        self.sxy_inf =  6.0 * Mxy / self.h**2

    # ------------------------------------------------------------------
    def _far_field_constants(self):
        """Fourier constants alpha, beta for the remote stress state (Eq. A.7 [2])."""
        r = self.r
        alpha = 0.5j * self.sxy_inf * r - 0.5 * self.sy_inf * r
        beta  = 0.5 * self.sxy_inf * r - 0.5j * self.sx_inf * r
        return alpha, beta

    # ------------------------------------------------------------------
    def _mapping(self, z, mu):
        """Conformal mapping xi and helper eta, sign for a circular hole.

        xi = (z +/- sqrt(z**2 - a**2 - mu**2 b**2)) / (a - i mu b),
        with a = b = hole radius.  The branch is chosen so that |xi| >= 1.
        """
        a = b = self.r
        disc = np.sqrt(z * z - a * a - mu * mu * b * b)
        den = a - 1j * mu * b
        xi_plus  = (z + disc) / den
        xi_minus = (z - disc) / den
        use_plus = np.abs(xi_plus) >= np.abs(xi_minus)
        xi = np.where(use_plus, xi_plus, xi_minus)
        sign = np.where(use_plus, 1.0, -1.0)
        eta = sign * disc
        return xi, eta, 1.0 / den

    # ------------------------------------------------------------------
    def _phi_prime(self, z, mu, C):
        """Derivative of the Lekhnitskii stress function Phi_k'(z_k)."""
        xi, eta, kappa = self._mapping(z, mu)
        return -C / xi**2 * (1.0 + z / eta) * kappa

    # ------------------------------------------------------------------
    def stress(self, x, y):
        """Return total in-plane stresses at points (x, y) outside the hole.

        Returns an array of shape (n, 3) with columns [sigma_x, sigma_y, tau_xy].
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))

        mu1, mu2 = self.mu1, self.mu2
        alpha, beta = self._far_field_constants()
        C1 = (beta - mu2 * alpha) / (mu1 - mu2)
        C2 = -(beta - mu1 * alpha) / (mu1 - mu2)

        z1 = x + mu1 * y
        z2 = x + mu2 * y
        p1 = self._phi_prime(z1, mu1, C1)
        p2 = self._phi_prime(z2, mu2, C2)

        sx  = 2.0 * np.real(mu1**2 * p1 + mu2**2 * p2) + self.sx_inf
        sy  = 2.0 * np.real(p1 + p2) + self.sy_inf
        sxy = -2.0 * np.real(mu1 * p1 + mu2 * p2) + self.sxy_inf

        return np.column_stack([sx, sy, sxy])

    # ------------------------------------------------------------------
    def boundary_stress(self, num=360):
        """Hoop (tangential) stress on the hole edge r = R.

        Returns theta (rad), sigma_theta and the stress-concentration
        factor Kt = sigma_theta / sigma_nom where sigma_nom is the larger
        of the three remote bending stress magnitudes.
        """
        theta = np.linspace(0.0, 2 * np.pi, num, endpoint=False)
        x = self.r * np.cos(theta)
        y = self.r * np.sin(theta)
        sx, sy, sxy = self.stress(x, y).T

        # On the traction-free boundary sigma_r = tau_rtheta = 0, therefore
        # sigma_theta = sigma_x + sigma_y (trace of the in-plane stress).
        sigma_theta = sx + sy

        nominal = max(abs(self.sx_inf), abs(self.sy_inf), abs(self.sxy_inf))
        kt = sigma_theta / nominal if nominal != 0.0 else sigma_theta
        return theta, sigma_theta, kt


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------
def main():
    a = plane_stress_compliance(E1, E2, NU12, G12, FIBER_ANG)
    plate = OrthotropicHolePlate(a, H, DIA)

    # Applied moments (N) about the plate axes -- example values
    Mx, My, Mxy = 150.0, 40.0, 25.0
    plate.set_moments(Mx, My, Mxy)

    print("Orthotropic composite plate with a central open hole")
    print("=" * 62)
    print(f"E1={E1/1e9:.1f} GPa  E2={E2/1e9:.1f} GPa  "
          f"nu12={NU12:.3f}  G12={G12/1e9:.2f} GPa")
    print(f"thickness h={H*1000:.1f} mm   hole dia={DIA*1000:.1f} mm "
          f"   fiber angle={FIBER_ANG:.0f} deg")
    print(f"mu1 = {plate.mu1:.5f},  mu2 = {plate.mu2:.5f}")
    print(f"Remote bending stresses at z=+h/2 (MPa): "
          f"sx*={plate.sx_inf/1e6:.3f}, sy*={plate.sy_inf/1e6:.3f}, "
          f"txy*={plate.sxy_inf/1e6:.3f}")

    # --- validation: closed-form Lekhnitskii SCF for uniaxial loading -------
    # For remote tension along material axis 1 (fiber_angle = 0) the peak
    # hoop stress at theta = 90 deg is Kt = 1 + beta1 + beta2, with
    # beta_k = Im(mu_k).  This check only applies when the load and the
    # material axis 1 are aligned.
    if abs(FIBER_ANG) < 1e-9:
        beta1, beta2 = abs(plate.mu1.imag), abs(plate.mu2.imag)
        kt_exact = 1.0 + beta1 + beta2
        print(f"Lekhnitskii closed-form Kt (uniaxial along axis 1) = {kt_exact:.3f}")
        print(f"  cross-check 1 + sqrt(E1/G12 - 2 nu12 + 2 sqrt(E1/E2)) = "
              f"{1 + np.sqrt(E1/G12 - 2*NU12 + 2*np.sqrt(E1/E2)):.3f}")

    theta, sig_theta, kt = plate.boundary_stress()
    imax = int(np.argmax(sig_theta))
    imin = int(np.argmin(sig_theta))
    print("-" * 62)
    print(f"Max hoop stress  {sig_theta[imax]/1e6:9.3f} MPa "
          f"at theta = {np.rad2deg(theta[imax]):6.1f} deg  (Kt={kt[imax]:.3f})")
    print(f"Min hoop stress  {sig_theta[imin]/1e6:9.3f} MPa "
          f"at theta = {np.rad2deg(theta[imin]):6.1f} deg")
    print("-" * 62)
    print("theta [deg]   sigma_theta [MPa]   Kt")
    for k in range(0, 360, 30):
        print(f"{k:10.1f}   {sig_theta[k]/1e6:16.3f}   {kt[k]:6.3f}")

    # Check traction-free condition on the hole edge
    x = plate.r * np.cos(theta)
    y = plate.r * np.sin(theta)
    sx, sy, sxy = plate.stress(x, y).T
    # radial stress = sx cos^2 + sy sin^2 + 2 sxy sin cos
    c, s = np.cos(theta), np.sin(theta)
    sr = sx * c**2 + sy * s**2 + 2 * sxy * s * c
    tau_rt = (sy - sx) * s * c + sxy * (c**2 - s**2)
    print("-" * 62)
    print(f"Traction-free check on r=R: max|sigma_r|={np.max(np.abs(sr))/1e6:.3e} MPa, "
          f"max|tau_rtheta|={np.max(np.abs(tau_rt))/1e6:.3e} MPa")

    # Optional plot.  Always save a PNG next to this script; only try to open
    # an interactive window when a GUI backend is available, otherwise
    # matplotlib emits "FigureCanvasAgg is non-interactive ...".
    try:
        import matplotlib
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(np.rad2deg(theta), sig_theta / 1e6)
        ax.set_xlabel("theta [deg]")
        ax.set_ylabel("hoop stress on hole edge [MPa]")
        ax.set_title("Open-hole stress under Mx, My, Mxy")
        ax.grid(True)

        out_png = Path(__file__).with_name("open_hole_hoop_stress.png")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {out_png}")

        non_interactive = {"agg", "canvas", "pdf", "pgf", "ps", "svg", "template"}
        if matplotlib.get_backend().lower() not in non_interactive:
            plt.show()
        plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
