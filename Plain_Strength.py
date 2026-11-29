import numpy as np

def calculate_laminate_strength(ply_properties, layup, applied_N, applied_M):
    """
    Calculates the plain structural strength margins of a symmetric composite laminate 
    under combined membrane and bending loads using Classical Laminate Theory (CLT).
    
    Parameters:
    -----------
    ply_properties : dict
        Material properties: E1, E2, nu12, G12 (MPa or psi)
        Allowables: Xt, Xc, Yt, Yc, S (Strength values in matching units)
    layup : list of dicts
        List containing plies from bottom (negative z) to top (positive z).
        Each ply is a dict: {'angle': float (degrees), 'thickness': float}
    applied_N : list or ndarray
        Applied membrane forces per unit length [Nxx, Nyy, Nxy] (N/mm or lb/in)
    applied_M : list or ndarray
        Applied bending moments per unit length [Mxx, Myy, Mxy] (N*mm/mm or in*lb/in)
        
    Returns:
    --------
    results : list of dicts
        Layer-by-layer stress states, margins of safety, and failure indices.
    """
    E1 = ply_properties['E1']
    E2 = ply_properties['E2']
    nu12 = ply_properties['nu12']
    G12 = ply_properties['G12']
    nu21 = nu12 * E2 / E1
    
    # Allowables
    Xt, Xc = ply_properties['Xt'], ply_properties['Xc']
    Yt, Yc = ply_properties['Yt'], ply_properties['Yc']
    S = ply_properties['S']
    
    # 1. On-axis reduced compliance component matrix [Q]
    denom = 1.0 - nu12 * nu21
    Q11 = E1 / denom
    Q12 = nu12 * E2 / denom
    Q22 = E2 / denom
    Q66 = G12
    Q_matrix = np.array([[Q11, Q12, 0.0], [Q12, Q22, 0.0], [0.0, 0.0, Q66]])
    
    # Calculate ply coordinates through the thickness
    total_thickness = sum(p['thickness'] for p in layup)
    z_current = -total_thickness / 2.0
    
    A_mat = np.zeros((3, 3))
    D_mat = np.zeros((3, 3))
    ply_interfaces = []
    
    # 2. Build A and D matrices
    for ply in layup:
        thick = ply['thickness']
        z_next = z_current + thick
        ply_interfaces.append((z_current, z_next))
        
        # Transformation matrix to global coordinates
        theta = np.radians(ply['angle'])
        m, n = np.cos(theta), np.sin(theta)
        
        T = np.array([
            [m**2, n**2, 2*m*n],
            [n**2, m**2, -2*m*n],
            [-m*n, m*n, m**2 - n**2]
        ])
        
        # Strain transformation matrix (Reissner-Mindlin/Lekhnitskii strain mapping)
        T_eps = np.array([
            [m**2, n**2, m*n],
            [n**2, m**2, -m*n],
            [-2*m*n, 2*m*n, m**2 - n**2]
        ])
        
        # Transformed stiffness matrix [Q_bar]
        Q_bar = np.linalg.inv(T) @ Q_matrix @ T_eps
        
        # Integrate A and D components
        A_mat += Q_bar * (z_next - z_current)
        D_mat += (1.0 / 3.0) * Q_bar * (z_next**3 - z_current**3)
        
        z_current = z_next

    # 3. Solve for mid-plane strains (eps0) and curvatures (kappa)
    eps0 = np.linalg.inv(A_mat) @ np.array(applied_N)
    kappa = np.linalg.inv(D_mat) @ np.array(applied_M)
    
    # 4. Layer-by-layer stress evaluation and failure check
    analysis_report = []
    
    for idx, ply in enumerate(layup):
        z_bot, z_top = ply_interfaces[idx]
        theta = np.radians(ply['angle'])
        m, n = np.cos(theta), np.sin(theta)
        
        # Global-to-local transformation matrices
        T = np.array([[m**2, n**2, 2*m*n], [n**2, m**2, -2*m*n], [-m*n, m*n, m**2 - n**2]])
        T_eps = np.array([[m**2, n**2, m*n], [n**2, m**2, -m*n], [-2*m*n, 2*m*n, m**2 - n**2]])
        Q_bar = np.linalg.inv(T) @ Q_matrix @ T_eps
        
        # Evaluate stress states at both the bottom and top surfaces of the ply
        for location, z in [('Bottom', z_bot), ('Top', z_top)]:
            global_strain = eps0 + z * kappa
            global_stress = Q_bar @ global_strain
            
            # Transform global stress into ply principal axes (1-2 system)
            local_stress = T @ global_stress
            s1, s2, s12 = local_stress[0], local_stress[1], local_stress[2]
            
            # --- Maximum Stress Failure Criterion Check ---
            f1 = s1 / Xt if s1 >= 0 else -s1 / Xc
            f2 = s2 / Yt if s2 >= 0 else -s2 / Yc
            f12 = np.abs(s12) / S
            max_stress_fi = max(f1, f2, f12)
            
            # --- Tsai-Wu Failure Criterion Check ---
            F1 = 1.0/Xt - 1.0/Xc
            F11 = 1.0 / (Xt * Xc)
            F2 = 1.0/Yt - 1.0/Yc
            F22 = 1.0 / (Yt * Yc)
            F66 = 1.0 / (S**2)
            F12_interaction = -0.5 * np.sqrt(F11 * F22) # Mises-type normalized value
            
            tsai_wu_fi = (F1*s1 + F11*(s1**2) + F2*s2 + F22*(s2**2) + 
                          F66*(s12**2) + 2*F12_interaction*s1*s2)
            
            analysis_report.append({
                'ply_index': idx + 1,
                'angle': ply['angle'],
                'surface': location,
                'z_coord': z,
                'local_stress_12': [s1, s2, s12],
                'max_stress_FI': max_stress_fi,
                'tsai_wu_FI': tsai_wu_fi
            })
            
    return analysis_report

# --- EXAMPLE STRUCTURAL VALIDATION ---
if __name__ == "__main__":
    # Standard Carbon/Epoxy single ply system parameters (MPa)
    carbon_epoxy = {
        'E1': 145000.0, 'E2': 10000.0, 'nu12': 0.3, 'G12': 4800.0,
        'Xt': 1500.0,   'Xc': 1200.0,  'Yt': 50.0,    'Yc': 200.0,  'S': 80.0
    }
    
    # Define a symmetric quasi-isotropic laminate [0/45/-45/90]s configuration
    t_ply = 0.125 # mm
    ply_stack = [
        {'angle': 0.0, 'thickness': t_ply},
        {'angle': 45.0, 'thickness': t_ply},
        {'angle': -45.0, 'thickness': t_ply},
        {'angle': 90.0, 'thickness': t_ply},
        {'angle': 90.0, 'thickness': t_ply},
        {'angle': -45.0, 'thickness': t_ply},
        {'angle': 45.0, 'thickness': t_ply},
        {'angle': 0.0, 'thickness': t_ply},
    ]
    
    # Combined membrane and bending environment metrics
    N_applied = [400.0, 100.0, 50.0]   # Force resultants Nxx, Nyy, Nxy (N/mm)
    M_applied = [1500.0, 200.0, 100.0] # Moment resultants Mxx, Myy, Mxy (N*mm/mm)
    
    strength_report = calculate_laminate_strength(carbon_epoxy, ply_stack, N_applied, M_applied)
    
    print(f"=== Layer Plain Strength Evaluation (FPF Verification) ===")
    print(f"{'Ply #':<6}{'Angle':<8}{'Surface':<10}{'σ1 (MPa)':<12}{'σ2 (MPa)':<12}{'MaxStress FI':<14}{'Tsai-Wu FI':<12}")
    print("-" * 78)
    
    for r in strength_report:
        s1, s2, _ = r['local_stress_12']
        # Failure Index (FI) > 1 implies localized failure occurred
        print(f"{r['ply_index']:<6}{r['angle']:<8}{r['surface']:<10}"
              f"{s1:<12.1f}{s2:<12.1f}{r['max_stress_FI']:<14.3f}{r['tsai_wu_FI']:<12.3f}")

