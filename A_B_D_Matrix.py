import numpy as np

def calculate_abd_matrices(ply_properties, layup):
    """
    Calculates the ABD matrices for an arbitrary laminated composite plate.
    
    Parameters:
    -----------
    ply_properties : dict
        On-axis engineering constants of the material:
        E1   : Longitudinal Young's modulus
        E2   : Transverse Young's modulus
        nu12 : Major Poisson's ratio
        G12  : In-plane shear modulus
    layup : list of dicts
        The structural stacking sequence ordered from bottom (z_0) to top (z_n).
        Each ply is defined as: {'angle': float (degrees), 'thickness': float}
        
    Returns:
    --------
    A, B, D : ndarrays
        The 3x3 Extensional (A), Coupling (B), and Bending (D) stiffness matrices.
    """
    E1 = ply_properties['E1']
    E2 = ply_properties['E2']
    nu12 = ply_properties['nu12']
    G12 = ply_properties['G12']
    
    # 1. Compute minor Poisson's ratio and on-axis reduced stiffness matrix [Q]
    nu21 = nu12 * E2 / E1
    denom = 1.0 - nu12 * nu21
    
    Q11 = E1 / denom
    Q12 = nu12 * E2 / denom
    Q22 = E2 / denom
    Q66 = G12
    
    Q = np.array([
        [Q11, Q12, 0.0],
        [Q12, Q22, 0.0],
        [0.0, 0.0, Q66]
    ])
    
    # 2. Establish z-coordinate boundaries through the thickness
    total_thickness = sum(ply['thickness'] for ply in layup)
    z_coords = np.zeros(len(layup) + 1)
    z_coords[0] = -total_thickness / 2.0
    
    for i, ply in enumerate(layup):
        z_coords[i+1] = z_coords[i] + ply['thickness']
        
    # 3. Initialize ABD matrices
    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    D = np.zeros((3, 3))
    
    # 4. Global integration loop over the stackup layers
    for i, ply in enumerate(layup):
        angle_rad = np.radians(ply['angle'])
        m = np.cos(angle_rad)
        n = np.sin(angle_rad)
        
        # Stress-transformation tensor [T]
        T = np.array([
            [m**2, n**2, 2*m*n],
            [n**2, m**2, -2*m*n],
            [-m*n, m*n, m**2 - n**2]
        ])
        
        # Engineering strain-transformation tensor [T_epsilon]
        T_eps = np.array([
            [m**2, n**2, m*n],
            [n**2, m**2, -m*n],
            [-2*m*n, 2*m*n, m**2 - n**2]
        ])
        
        # Transformed off-axis ply stiffness matrix [Q_bar]
        # Equivalent to: Q_bar = inv(T) @ Q @ T_eps
        Q_bar = np.linalg.inv(T) @ Q @ T_eps
        
        # Bound definitions for the current layer
        z_bot = z_coords[i]
        z_top = z_coords[i+1]
        
        # Add contributions to the laminate integration metrics
        A += Q_bar * (z_top - z_bot)
        B += 0.5 * Q_bar * (z_top**2 - z_bot**2)
        D += (1.0 / 3.0) * Q_bar * (z_top**3 - z_bot**3)
        
    return A, B, D

# --- EXAMPLE USAGE AND VERIFICATION ---
if __name__ == "__main__":
    # Define generic high-modulus unidirectional carbon/epoxy properties
    material = {
        'E1': 145000.0,  # MPa
        'E2': 10000.0,   # MPa
        'nu12': 0.3,     # Dimensionless
        'G12': 4800.0    # MPa
    }
    
    # Stacking sequence definitions
    t_ply = 0.125  # mm
    
    # Example 1: Asymmetric Stacking Sequence [0/45] to test non-zero B matrix
    asymmetric_layup = [
        {'angle': 0.0, 'thickness': t_ply},
        {'angle': 45.0, 'thickness': t_ply}
    ]
    
    # Example 2: Symmetric Stacking Sequence [0/45]s to verify B matrix drops to zero
    symmetric_layup = [
        {'angle': 0.0, 'thickness': t_ply},
        {'angle': 45.0, 'thickness': t_ply},
        {'angle': 45.0, 'thickness': t_ply},
        {'angle': 0.0, 'thickness': t_ply}
    ]
    
    print("=== TESTING SYMMETRIC LAYUP [0/45]s ===")
    A_s, B_s, D_s = calculate_abd_matrices(material, symmetric_layup)
    
    np.set_printoptions(suppress=True, precision=2)
    print("\nA Matrix (Extensional Stiffness) [N/mm]:\n", A_s)
    print("\nB Matrix (Coupling Stiffness - Should be exactly zero) [N]:\n", B_s)
    print("\nD Matrix (Bending Stiffness) [N*mm]:\n", D_s)

