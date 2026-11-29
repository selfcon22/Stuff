"""Out-of-plane bending moments around a circular hole in an anisotropic plate.

The solution uses Lekhnitskii's complex-variable representation for plate
bending.  The coefficients of the two stress potentials are determined by
collocating *both* traction-free conditions on the hole boundary:

    Mn = 0          (normal bending moment)
    Vn = 0          (Kirchhoff effective shear force)

The first condition alone leaves a large null space, so enforcing only it
yields an arbitrary (and usually wrong) moment field.  All constitutive
couplings D16 and D26 are retained in the characteristic equation, the moment
transformations and the boundary conditions.

For an isotropic plate the characteristic roots are repeated and the
two-potential representation degenerates.  Isotropic stiffnesses are handled
with a dedicated biharmonic (Goursat-type) basis instead.  A repeated-root
stiffness that is not isotropic is rejected with an explanatory error.
"""

import numpy as np

_ROOT_TOL = 1e-7
_ISO_TOL = 1e-8


def _validate_inputs(R, d0, D_matrix, M_remote, num_modes):
    D = np.asarray(D_matrix, dtype=float)
    if D.shape != (3, 3):
        raise ValueError("D_matrix must be a 3x3 array")
    scale = np.max(np.abs(D))
    if scale <= 0:
        raise ValueError("D_matrix must contain non-zero bending stiffnesses")
    if np.max(np.abs(D - D.T)) > _ISO_TOL * scale:
        raise ValueError("D_matrix must be symmetric")
    if np.any(np.linalg.eigvalsh(D) <= 0):
        raise ValueError("D_matrix must be positive definite")
    if not np.isfinite(R) or R <= 0:
        raise ValueError("R (hole radius) must be positive")
    if not np.isfinite(d0) or d0 < 0:
        raise ValueError("d0 must be non-negative")
    M = np.asarray(M_remote, dtype=float).ravel()
    if M.size != 3 or not np.all(np.isfinite(M)):
        raise ValueError("M_remote must contain three finite moments [Mxx, Myy, Mxy]")
    if int(num_modes) != num_modes or num_modes < 2:
        raise ValueError("num_modes must be an integer >= 2")
    return D, M, int(num_modes)


def _is_isotropic_like(D):
    """True when D matches an isotropic plate to within tolerance."""
    scale = np.max(np.abs(D))
    d11, d12, d16 = D[0, 0], D[0, 1], D[0, 2]
    d22, d26 = D[1, 1], D[1, 2]
    d66 = D[2, 2]
    return (
        abs(d11 - d22) < _ISO_TOL * scale
        and abs(d16) < _ISO_TOL * scale
        and abs(d26) < _ISO_TOL * scale
        and abs(2.0 * d66 - (d11 - d12)) < _ISO_TOL * scale
    )


class _AnisotropicHoleSolver:
    """Lekhnitskii two-potential solver for distinct characteristic roots."""

    def __init__(self, D, M_remote, R, num_modes):
        self.D = (D[0, 0], D[0, 1], D[0, 2], D[1, 1], D[1, 2], D[2, 2])
        d11, d12, d16, d22, d26, d66 = self.D
        self.R = float(R)
        self.M_remote = np.asarray(M_remote, dtype=float)

        roots = np.roots([d22, 4.0 * d26, 2.0 * (d12 + 2.0 * d66), 4.0 * d16, d11])
        upper = sorted([r for r in roots if r.imag > 0], key=lambda r: r.imag)
        self.mus = (upper[0], upper[-1])

        # Moment coefficients: Mxx = -2 Re(A1*Phi1 + A2*Phi2), etc.
        self.A = [d11 + d12 * m**2 + 2.0 * d16 * m for m in self.mus]
        self.B = [d12 + d22 * m**2 + 2.0 * d26 * m for m in self.mus]
        self.C = [d16 + d26 * m**2 + 2.0 * d66 * m for m in self.mus]

        ns = np.arange(2, num_modes + 2)
        self.cols = [(k, n, part) for k in (0, 1) for n in ns for part in (1, 1j)]
        self._collocate(num_modes)

    @staticmethod
    def _zeta(z, mu, R):
        """Exterior map from the z_k ellipse to |zeta| > 1 and dz/dz_k helper."""
        s = np.sqrt(z**2 - R**2 * (1.0 + mu**2))
        q_plus = (z + s) / (R * (1.0 - 1j * mu))
        q_minus = (z - s) / (R * (1.0 - 1j * mu))
        zeta = np.where(np.abs(q_plus) >= np.abs(q_minus), q_plus, q_minus)
        # Branch-consistent s: s = R*(1-i*mu)*zeta - z, hence dzeta/dz = zeta/s.
        s_eff = R * (1.0 - 1j * mu) * zeta - z
        return zeta, s_eff

    def _moments_from_potential(self, k, phi):
        d11, d12, d16, d22, d26, d66 = self.D
        p1 = phi if k == 0 else 0.0j
        p2 = phi if k == 1 else 0.0j
        w_xx = 2.0 * np.real(p1 + p2)
        w_yy = 2.0 * np.real(self.mus[0] ** 2 * p1 + self.mus[1] ** 2 * p2)
        w_xy = 2.0 * np.real(self.mus[0] * p1 + self.mus[1] * p2)
        return (
            -(d11 * w_xx + d12 * w_yy + 2.0 * d16 * w_xy),
            -(d12 * w_xx + d22 * w_yy + 2.0 * d26 * w_xy),
            -(d16 * w_xx + d26 * w_yy + 2.0 * d66 * w_xy),
        )

    def _collocate(self, num_modes):
        R = self.R
        n_pts = num_modes * 6
        theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        mxx_i, myy_i, mxy_i = self.M_remote

        mat_mn = np.zeros((n_pts, len(self.cols)), dtype=float)
        mat_vn = np.zeros((n_pts, len(self.cols)), dtype=float)
        rhs_mn = np.zeros(n_pts)
        rhs_vn = np.zeros(n_pts)

        for j, t in enumerate(theta):
            c, s = np.cos(t), np.sin(t)
            rhs_mn[j] = -(mxx_i * c * c + myy_i * s * s + 2.0 * mxy_i * s * c)
            # Qr_inf = 0 for uniform remote moments; only dMrs/dθ contributes.
            rhs_vn[j] = -((myy_i - mxx_i) * np.cos(2.0 * t)
                          - 2.0 * mxy_i * np.sin(2.0 * t)) / R

            for i, (k, n, part) in enumerate(self.cols):
                mu = self.mus[k]
                z = R * (c + mu * s)
                zeta, s_eff = self._zeta(z, mu, R)
                phi = zeta ** (-n) * part

                mxx, myy, mxy = self._moments_from_potential(k, phi)
                mat_mn[j, i] = mxx * c * c + myy * s * s + 2.0 * mxy * s * c

                # On the boundary zeta = exp(i*theta), so dPhi/dtheta = -i*n*Phi.
                dmxx = -2.0 * n * np.imag(self.A[k] * phi)
                dmyy = -2.0 * n * np.imag(self.B[k] * phi)
                dmxy = -2.0 * n * np.imag(self.C[k] * phi)
                d_mrs = ((dmyy - dmxx) * s * c
                         + (myy - mxx) * (c * c - s * s)
                         + dmxy * (c * c - s * s)
                         - 4.0 * mxy * s * c)

                phi_z = -n * phi / s_eff  # dPhi/dz
                if k == 0:
                    p1x, p2x = phi_z, 0.0j
                    p1y, p2y = mu * phi_z, 0.0j
                else:
                    p1x, p2x = 0.0j, phi_z
                    p1y, p2y = 0.0j, mu * phi_z
                qx = -2.0 * np.real(self.A[0] * p1x + self.A[1] * p2x
                                    + self.C[0] * p1y + self.C[1] * p2y)
                qy = -2.0 * np.real(self.C[0] * p1x + self.C[1] * p2x
                                    + self.B[0] * p1y + self.B[1] * p2y)
                mat_vn[j, i] = qx * c + qy * s + d_mrs / R

        norm_mn = np.linalg.norm(mat_mn, axis=1)
        norm_vn = np.linalg.norm(mat_vn, axis=1)
        system = np.vstack([mat_mn / norm_mn[:, None],
                            mat_vn / norm_vn[:, None]])
        rhs = np.concatenate([rhs_mn / norm_mn, rhs_vn / norm_vn])
        sol = np.linalg.lstsq(system, rhs, rcond=None)[0]
        if np.linalg.matrix_rank(system) < len(self.cols):
            raise np.linalg.LinAlgError(
                "Boundary collocation is rank deficient; increase num_modes "
                "or check the stiffness matrix"
            )
        self.residual_mn = np.linalg.norm(mat_mn @ sol - rhs_mn)
        self.residual_vn = np.linalg.norm(mat_vn @ sol - rhs_vn)
        self.coeffs = [sol[i] * self.cols[i][2] for i in range(len(self.cols))]

    def evaluate_edge_shear(self, theta):
        """Return raw (Qn) and Kirchhoff effective (Vn) shear on the hole edge."""
        theta = np.asarray(theta, dtype=float)
        c, s = np.cos(theta), np.sin(theta)
        R = self.R

        mxx = np.zeros_like(theta)
        myy = np.zeros_like(theta)
        mxy = np.zeros_like(theta)
        dmxx = np.zeros_like(theta)
        dmyy = np.zeros_like(theta)
        dmxy = np.zeros_like(theta)
        p1x = np.zeros_like(theta, dtype=complex)
        p2x = np.zeros_like(theta, dtype=complex)
        p1y = np.zeros_like(theta, dtype=complex)
        p2y = np.zeros_like(theta, dtype=complex)

        for i, (k, n, _) in enumerate(self.cols):
            mu = self.mus[k]
            z = R * (c + mu * s)
            zeta, s_eff = self._zeta(z, mu, R)
            phi = self.coeffs[i] * zeta ** (-n)

            mxx_k, myy_k, mxy_k = self._moments_from_potential(k, phi)
            mxx += mxx_k
            myy += myy_k
            mxy += mxy_k

            # On the physical hole edge zeta = exp(i*theta), so dPhi/dtheta = -i*n*Phi.
            dmxx += -2.0 * n * np.imag(self.A[k] * phi)
            dmyy += -2.0 * n * np.imag(self.B[k] * phi)
            dmxy += -2.0 * n * np.imag(self.C[k] * phi)

            phi_z = -n * phi / s_eff
            if k == 0:
                p1x += phi_z
                p1y += mu * phi_z
            else:
                p2x += phi_z
                p2y += mu * phi_z

        mxx += self.M_remote[0]
        myy += self.M_remote[1]
        mxy += self.M_remote[2]

        qx = -2.0 * np.real(self.A[0] * p1x + self.A[1] * p2x
                            + self.C[0] * p1y + self.C[1] * p2y)
        qy = -2.0 * np.real(self.C[0] * p1x + self.C[1] * p2x
                            + self.B[0] * p1y + self.B[1] * p2y)
        qn = qx * c + qy * s

        d_mrs = ((dmyy - dmxx) * s * c
                 + (myy - mxx) * (c * c - s * s)
                 + dmxy * (c * c - s * s)
                 - 4.0 * mxy * s * c)
        vn = qn + d_mrs / R
        return qn, vn

    def evaluate(self, r, theta):
        theta = np.asarray(theta, dtype=float)
        c, s = np.cos(theta), np.sin(theta)
        potential = [np.zeros_like(theta, dtype=complex) for _ in range(2)]
        for i, (k, n, _) in enumerate(self.cols):
            z = r * (c + self.mus[k] * s)
            zeta, _ = self._zeta(z, self.mus[k], self.R)
            potential[k] += self.coeffs[i] * zeta ** (-n)
        d11, d12, d16, d22, d26, d66 = self.D
        p1, p2 = potential
        w_xx = 2.0 * np.real(p1 + p2)
        w_yy = 2.0 * np.real(self.mus[0] ** 2 * p1 + self.mus[1] ** 2 * p2)
        w_xy = 2.0 * np.real(self.mus[0] * p1 + self.mus[1] * p2)
        mxx = -(d11 * w_xx + d12 * w_yy + 2.0 * d16 * w_xy) + self.M_remote[0]
        myy = -(d12 * w_xx + d22 * w_yy + 2.0 * d26 * w_xy) + self.M_remote[1]
        mxy = -(d16 * w_xx + d26 * w_yy + 2.0 * d66 * w_xy) + self.M_remote[2]
        return mxx, myy, mxy


class _IsotropicHoleSolver:
    """Biharmonic-basis solver for isotropic (repeated-root) plates."""

    # w = w_inf + c0*log(r) + (c1*r^-2 + c2)*cos(2t) + (c3*r^-2 + c4)*sin(2t)
    def __init__(self, D, M_remote, R):
        self.D11, self.D12, self.D66 = D[0, 0], D[0, 1], D[2, 2]
        self.R = float(R)
        self.M_remote = np.asarray(M_remote, dtype=float)
        d, nu = self.D11, self.D12 / self.D11
        mxx, myy, mxy = self.M_remote
        trace = -(mxx + myy) / (d * (1.0 + nu))
        dev = (myy - mxx) / (d * (1.0 - nu))
        self.a = 0.5 * (trace + dev)
        self.c = 0.5 * (trace - dev)
        self.b = -mxy / (d * (1.0 - nu))
        self.coeffs = self._solve()

    def _derivatives(self, r, t, i):
        """Return w_r, w_rr, w_t, w_tt, w_rt for basis i (-1 = far field)."""
        if i == -1:
            a0 = 0.25 * (self.a + self.c)
            a2 = 0.25 * (self.a - self.c)
            b2 = 0.5 * self.b
            f = a0 + a2 * np.cos(2 * t) + b2 * np.sin(2 * t)
            fp = -2.0 * a2 * np.sin(2 * t) + 2.0 * b2 * np.cos(2 * t)
            fpp = -4.0 * a2 * np.cos(2 * t) - 4.0 * b2 * np.sin(2 * t)
            return 2 * r * f, 2 * f, r**2 * fp, r**2 * fpp, 2 * r * fp
        if i == 0:
            return 1 / r, -1 / r**2, t * 0.0, t * 0.0, t * 0.0
        if i == 1:
            return (-2 * r**-3 * np.cos(2 * t), 6 * r**-4 * np.cos(2 * t),
                    -2 * r**-2 * np.sin(2 * t), -4 * r**-2 * np.cos(2 * t),
                    4 * r**-3 * np.sin(2 * t))
        if i == 2:
            return t * 0.0, t * 0.0, -2 * np.sin(2 * t), -4 * np.cos(2 * t), t * 0.0
        if i == 3:
            return (-2 * r**-3 * np.sin(2 * t), 6 * r**-4 * np.sin(2 * t),
                    2 * r**-2 * np.cos(2 * t), -4 * r**-2 * np.sin(2 * t),
                    -4 * r**-3 * np.cos(2 * t))
        return t * 0.0, t * 0.0, 2 * np.cos(2 * t), -4 * np.sin(2 * t), t * 0.0

    def _moments(self, r, t, coeffs, far=True):
        w_r, w_rr, w_t, w_tt, w_rt = (np.zeros_like(t, dtype=float) for _ in range(5))
        for i in range(-1, 5):
            weight = (1.0 if far else 0.0) if i < 0 else coeffs[i]
            dr = self._derivatives(r, t, i)
            w_r += weight * dr[0]
            w_rr += weight * dr[1]
            w_t += weight * dr[2]
            w_tt += weight * dr[3]
            w_rt += weight * dr[4]
        c, s = np.cos(t), np.sin(t)
        w_xx = (c * c * w_rr + (s * s / r) * w_r + (s * s / r**2) * w_tt
                - 2 * s * c / r * w_rt + 2 * s * c / r**2 * w_t)
        w_yy = (s * s * w_rr + (c * c / r) * w_r + (c * c / r**2) * w_tt
                + 2 * s * c / r * w_rt - 2 * s * c / r**2 * w_t)
        w_xy = (s * c * w_rr - (s * c / r) * w_r - (s * c / r**2) * w_tt
                + (c * c - s * s) / r * w_rt + (s * s - c * c) / r**2 * w_t)
        d, nu, d66 = self.D11, self.D12 / self.D11, self.D66
        return (-(d * w_xx + d * nu * w_yy),
                -(d * nu * w_xx + d * w_yy),
                -2.0 * d66 * w_xy)

    def _solve(self):
        R = self.R
        n_pts = 72
        theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        mxx_i, myy_i, mxy_i = self.M_remote
        mat_mn = np.zeros((n_pts, 5))
        mat_vn = np.zeros((n_pts, 5))
        rhs_mn = np.zeros(n_pts)
        rhs_vn = np.zeros(n_pts)
        h, dt = 1e-5, 1e-5

        for j, t in enumerate(theta):
            c, s = np.cos(t), np.sin(t)
            rhs_mn[j] = -(mxx_i * c * c + myy_i * s * s + 2 * mxy_i * s * c)
            rhs_vn[j] = -((myy_i - mxx_i) * np.cos(2 * t)
                          - 2 * mxy_i * np.sin(2 * t)) / R
            x, y = R * c, R * s
            for i in range(5):
                basis = np.zeros(5)
                basis[i] = 1.0

                def moments_at(xx, yy):
                    rr = np.hypot(xx, yy)
                    tt = np.arctan2(yy, xx)
                    return self._moments(rr, tt, basis, far=False)

                mxx, myy, mxy = moments_at(x, y)
                mat_mn[j, i] = mxx * c * c + myy * s * s + 2 * mxy * s * c

                def mrs(tt):
                    cc, ss = np.cos(tt), np.sin(tt)
                    a, b, d = self._moments(R, tt, basis, far=False)
                    return (b - a) * ss * cc + d * (cc * cc - ss * ss)

                qx = (moments_at(x + h, y)[0] - moments_at(x - h, y)[0]) / (2 * h) \
                   + (moments_at(x, y + h)[2] - moments_at(x, y - h)[2]) / (2 * h)
                qy = (moments_at(x + h, y)[2] - moments_at(x - h, y)[2]) / (2 * h) \
                   + (moments_at(x, y + h)[1] - moments_at(x, y - h)[1]) / (2 * h)
                mat_vn[j, i] = qx * c + qy * s + (mrs(t + dt) - mrs(t - dt)) / (2 * dt * R)

        norm_mn = np.linalg.norm(mat_mn, axis=1)
        norm_vn = np.linalg.norm(mat_vn, axis=1)
        system = np.vstack([mat_mn / norm_mn[:, None],
                            mat_vn / norm_vn[:, None]])
        rhs = np.concatenate([rhs_mn / norm_mn, rhs_vn / norm_vn])
        sol = np.linalg.lstsq(system, rhs, rcond=None)[0]
        if np.linalg.matrix_rank(system) < 5:
            raise np.linalg.LinAlgError("Isotropic hole boundary system is rank deficient")
        self.residual_mn = np.linalg.norm(mat_mn @ sol - rhs_mn)
        self.residual_vn = np.linalg.norm(mat_vn @ sol - rhs_vn)
        return sol

    def evaluate_edge_shear(self, theta):
        """Return raw (Qn) and Kirchhoff effective (Vn) shear on the hole edge."""
        theta = np.asarray(theta, dtype=float)
        R = self.R
        c, s = np.cos(theta), np.sin(theta)
        x, y = R * c, R * s
        h, dt = 1e-5, 1e-5

        def moments_at(xx, yy):
            rr = np.hypot(xx, yy)
            tt = np.arctan2(yy, xx)
            return self._moments(rr, tt, self.coeffs, far=True)

        mxx, myy, mxy = moments_at(x, y)
        qx = ((moments_at(x + h, y)[0] - moments_at(x - h, y)[0]) / (2 * h)
              + (moments_at(x, y + h)[2] - moments_at(x, y - h)[2]) / (2 * h))
        qy = ((moments_at(x + h, y)[2] - moments_at(x - h, y)[2]) / (2 * h)
              + (moments_at(x, y + h)[1] - moments_at(x, y - h)[1]) / (2 * h))
        qn = qx * c + qy * s

        def mrs(t):
            mxx_t, myy_t, mxy_t = self._moments(R, t, self.coeffs, far=True)
            ct, st = np.cos(t), np.sin(t)
            return ((myy_t - mxx_t) * st * ct
                    + mxy_t * (ct * ct - st * st))

        vn = qn + (mrs(theta + dt) - mrs(theta - dt)) / (2 * dt * R)
        return qn, vn

    def evaluate(self, r, theta):
        theta = np.asarray(theta, dtype=float)
        return self._moments(r, theta, self.coeffs, far=True)


def _make_hole_solver(D, M, R, num_modes):
    """Select the isotropic or anisotropic solver for validated inputs."""
    roots = np.roots([D[1, 1], 4.0 * D[1, 2],
                      2.0 * (D[0, 1] + 2.0 * D[2, 2]),
                      4.0 * D[0, 2], D[0, 0]])
    upper = [r for r in roots if r.imag > 0]
    repeated = (len(upper) < 2
                or abs(upper[0] - upper[-1]) < _ROOT_TOL * max(1.0, abs(upper[0])))

    if _is_isotropic_like(D) or repeated:
        if not _is_isotropic_like(D):
            raise ValueError(
                "Repeated characteristic roots for a non-isotropic stiffness "
                "are not supported by the two-potential representation"
            )
        return _IsotropicHoleSolver(D, M, R)
    return _AnisotropicHoleSolver(D, M, R, num_modes)


def calculate_hole_bending_moments_correct(R, d0, D_matrix, M_remote, num_modes=16):
    """Bending moments on the path r = R + d0 around a circular hole.

    Parameters
    ----------
    R : float
        Hole radius.
    d0 : float
        Offset from the hole edge (>= 0); d0 = 0 evaluates on the boundary.
    D_matrix : (3, 3) array_like
        Symmetric, positive-definite bending stiffness matrix.  D16 and D26
        (entries [0, 2] / [1, 2]) are fully supported.
    M_remote : (3,) array_like
        Remote moments [Mxx, Myy, Mxy].
    num_modes : int, optional
        Number of complex-series modes per potential (>= 2; default 16).
        Ignored for an isotropic plate, which uses the exact biharmonic basis.

    Returns
    -------
    theta_eval : (360,) ndarray
        Angular stations in radians, from 0 up to but excluding 2*pi.
    M_local : (360, 4) ndarray
        Columns [Mxx, Myy, Mxy, M_theta] at each station.
    """
    D, M, num_modes = _validate_inputs(R, d0, D_matrix, M_remote, num_modes)
    R = float(R)
    solver = _make_hole_solver(D, M, R, num_modes)

    theta_eval = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    mxx, myy, mxy = solver.evaluate(R + d0, theta_eval)
    m_theta = (mxx * np.sin(theta_eval) ** 2 + myy * np.cos(theta_eval) ** 2
               - 2.0 * mxy * np.sin(theta_eval) * np.cos(theta_eval))
    return theta_eval, np.column_stack([mxx, myy, mxy, m_theta])


def calculate_hole_edge_shear(R, D_matrix, M_remote, num_modes=16):
    """Transverse shear resultants on the free hole edge.

    ``Qn`` is the raw transverse shear resultant.  ``Vn`` is the Kirchhoff
    effective vertical shear, ``Qn + dMns/ds``, which is the shear that must
    vanish on a traction-free hole edge.  D16 and D26 are retained through the
    solver chosen by :func:`_make_hole_solver`.
    """
    D, M, num_modes = _validate_inputs(R, 0.0, D_matrix, M_remote, num_modes)
    solver = _make_hole_solver(D, M, float(R), num_modes)
    theta_eval = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    qn, vn = solver.evaluate_edge_shear(theta_eval)
    return theta_eval, qn, vn


if __name__ == "__main__":
    D_example = np.array([
        [145000.0, 45000.0, 0.0],
        [45000.0, 145000.0, 0.0],
        [0.0, 0.0, 52000.0],
    ])
    R_hole = 5.0
    d0 = 0.0
    M_applied = [0.0, 100.0, 0.0]

    angles, moments = calculate_hole_bending_moments_correct(
        R_hole, d0, D_example, M_applied
    )
    _, _, vn_edge = calculate_hole_edge_shear(R_hole, D_example, M_applied)

    print(f"--- Bending Moments at Evaluation Path r = {R_hole + d0:.3f} mm ---")
    print(f"{'Angle (deg)':<12}{'Mxx':<12}{'Myy':<12}{'Mxy':<12}"
          f"{'M_theta':<14}{'Mn':<13}{'Vn (shear)':<14}")

    for idx in range(0, len(angles), 30):
        deg = int(np.degrees(angles[idx]))
        mxx, myy, mxy, mtheta = moments[idx]
        t = angles[idx]
        mn = (mxx * np.cos(t) ** 2 + myy * np.sin(t) ** 2
              + 2 * mxy * np.sin(t) * np.cos(t))
        print(f"{deg:<12}{mxx:<12.2f}{myy:<12.2f}{mxy:<12.2f}"
              f"{mtheta:<14.2f}{mn:<13.2e}{vn_edge[idx]:<14.2e}")

    print(f"\nMax |Vn| at the hole edge: {np.max(np.abs(vn_edge)):.3e}")
