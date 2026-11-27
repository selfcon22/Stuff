import numpy as np

def calculate_hole_bending_moments_correct(R, d0, D_matrix, M_remote, num_modes=8):
    """
    Calculates out-of-plane bending moments around a circular hole in an orthotropic 
    plate using Lekhnitskii's true plate curvatures and a Boundary Collocation solver.
    Includes Cartesian and tangential hoop moment transformations.
    """
    D11, D12, D16 = D_matrix[0, 0], D_matrix[0, 1], D_matrix[0, 2]
    D21, D22, D26 = D_matrix[1, 0], D_matrix[1, 1], D_matrix[1, 2]
    D61, D62, D66 = D_matrix[2, 0], D_matrix[2, 1], D_matrix[2, 2]
    
    # 1. Solve the true plate bending characteristic equation
    coeffs = [D22, 4*D26, 2*(D12 + 2*D66), 4*D16, D11]
    roots = np.roots(coeffs)
    mu = [r for r in roots if np.imag(r) > 0]
    if len(mu) != 2:
        mu = sorted(roots, key=lambda x: np.imag(x))[-2:]
    mu1, mu2 = mu[0], mu[1]
    
    Mxx_inf, Myy_inf, Mxy_inf = M_remote
    
    # 2. Map boundary collocation constraints directly on the contour
    num_pts = num_modes * 6
    theta_coll = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)
    
    A_mat = []
    B_vec = []
    
    for t in theta_coll:
        cos, sin = np.cos(t), np.sin(t)
        Mn_inf = Mxx_inf * cos**2 + Myy_inf * sin**2 + 2 * Mxy_inf * sin * cos
        
        row_Mn = []
        # Enforce basis equations for Phi1'' contributions
        for n in range(2, num_modes + 2):
            for complex_basis in [1, 1j]:
                val1 = complex_basis * np.exp(-1j * n * t)
                w_xx = 2 * np.real(val1)
                w_yy = 2 * np.real(mu1**2 * val1)
                w_xy = 2 * np.real(mu1 * val1)
                
                Mxx = -(D11 * w_xx + D12 * w_yy + 2 * D16 * w_xy)
                Myy = -(D12 * w_xx + D22 * w_yy + 2 * D26 * w_xy)
                Mxy = -(D16 * w_xx + D26 * w_yy + 2 * D66 * w_xy)
                
                Mn = Mxx * cos**2 + Myy * sin**2 + 2 * Mxy * sin * cos
                row_Mn.append(Mn)
                
        # Enforce basis equations for Phi2'' contributions
        for n in range(2, num_modes + 2):
            for complex_basis in [1, 1j]:
                val2 = complex_basis * np.exp(-1j * n * t)
                w_xx = 2 * np.real(val2)
                w_yy = 2 * np.real(mu2**2 * val2)
                w_xy = 2 * np.real(mu2 * val2)
                
                Mxx = -(D11 * w_xx + D12 * w_yy + 2 * D16 * w_xy)
                Myy = -(D12 * w_xx + D22 * w_yy + 2 * D26 * w_xy)
                Mxy = -(D16 * w_xx + D26 * w_yy + 2 * D66 * w_xy)
                
                Mn = Mxx * cos**2 + Myy * sin**2 + 2 * Mxy * sin * cos
                row_Mn.append(Mn)
                
        A_mat.append(row_Mn)
        B_vec.append(-Mn_inf)
        
    sol, _, _, _ = np.linalg.lstsq(np.array(A_mat), np.array(B_vec), rcond=None)
    
    # 3. Path space domain parsing at r = R + d0
    r = R + d0
    theta_eval = np.linspace(0, 2 * np.pi, 360)
    # Output structure expanded to 4 columns: [Mxx, Myy, Mxy, Mtheta]
    M_local = np.zeros((len(theta_eval), 4))
    
    for idx, t in enumerate(theta_eval):
        cos_t, sin_t = np.cos(t), np.sin(t)
        
        z1 = r * (cos_t + mu1 * sin_t)
        z2 = r * (cos_t + mu2 * sin_t)
        
        # Branch-cut stable conformal mapping selection
        term1_sqrt = np.sqrt(z1**2 - R**2 * (1 + mu1**2))
        zeta1 = (z1 + term1_sqrt) / (R * (1 - 1j * mu1))
        if np.abs(zeta1) < 0.999:
            zeta1 = (z1 - term1_sqrt) / (R * (1 - 1j * mu1))
            
        term2_sqrt = np.sqrt(z2**2 - R**2 * (1 + mu2**2))
        zeta2 = (z2 + term2_sqrt) / (R * (1 - 1j * mu2))
        if np.abs(zeta2) < 0.999:
            zeta2 = (z2 - term2_sqrt) / (R * (1 - 1j * mu2))
            
        Phi1_prime_prime = 0.0 + 0.0j
        Phi2_prime_prime = 0.0 + 0.0j
        
        c_idx = 0
        for n in range(2, num_modes + 2):
            a_n = sol[c_idx] + 1j * sol[c_idx + 1]
            c_idx += 2
            Phi1_prime_prime += a_n * (zeta1**(-n))
            
        for n in range(2, num_modes + 2):
            b_n = sol[c_idx] + 1j * sol[c_idx + 1]
            c_idx += 2
            Phi2_prime_prime += b_n * (zeta2**(-n))
            
        # Reconstruct verified Cartesian perturbation curvature metrics
        w_xx = 2 * np.real(Phi1_prime_prime + Phi2_prime_prime)
        w_yy = 2 * np.real(mu1**2 * Phi1_prime_prime + mu2**2 * Phi2_prime_prime)
        w_xy = 2 * np.real(mu1 * Phi1_prime_prime + mu2 * Phi2_prime_prime)
        
        dMxx = -(D11 * w_xx + D12 * w_yy + 2 * D16 * w_xy)
        dMyy = -(D12 * w_xx + D22 * w_yy + 2 * D26 * w_xy)
        dMxy = -(D16 * w_xx + D26 * w_yy + 2 * D66 * w_xy)
        
        mxx = Mxx_inf + dMxx
        myy = Myy_inf + dMyy
        mxy = Mxy_inf + dMxy
        
        # Calculate the Tangential Hoop Moment (M_theta) via tensor rotation
        m_theta = mxx * sin_t**2 + myy * cos_t**2 - 2 * mxy * sin_t * cos_t
        
        M_local[idx, 0] = mxx
        M_local[idx, 1] = myy
        M_local[idx, 2] = mxy
        M_local[idx, 3] = m_theta
        
    return theta_eval, M_local

if __name__ == "__main__":
    D_example = np.array([
        [145000.0,  45000.0,      0.0],
        [ 45000.0, 145000.0,      0.0],
        [     0.0,      0.0,  52000.0]
    ])
    R_hole = 5.0
    d0 = 0.0    # 0.383
    M_applied = [100.0, 100.0, 0.0]  
    
    angles, moments = calculate_hole_bending_moments_correct(R_hole, d0, D_example, M_applied)
    
    print(f"--- Bending Moments at Evaluation Path r = {R_hole + d0:.3f} mm ---")
    print(f"{'Angle (deg)':<12}{'Mxx':<14}{'Myy':<14}{'Mxy':<14}{'M_theta (Hoop)':<16}{'Mn (Normal)':<14}")
    
    for idx in range(0, len(angles), 30):
        deg = int(np.degrees(angles[idx]))
        mxx, myy, mxy, mtheta = moments[idx, 0], moments[idx, 1], moments[idx, 2], moments[idx, 3]
        t = angles[idx]
        mn = mxx * np.cos(t)**2 + myy * np.sin(t)**2 + 2 * mxy * np.sin(t) * np.cos(t)
        
        print(f"{deg:<12}{mxx:<14.2f}{myy:<14.2f}{mxy:<14.2f}{mtheta:<16.2f}{mn:<14.2e}")
        
