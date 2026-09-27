# =============================================================================
# Import libraries
# =============================================================================
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import random
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
import gc
from spatialmath import SE3
#from symbolic_fk import build_symbolic_fk
import sympy as sp
import sys
import robot_config_1
from robot_config_1 import RobotConfig 
# =============================================================================
# Robot configuration dataclass
# =============================================================================

from dataclasses import dataclass, field
from typing import List

config_options = {}
index = 1

for attribute_name in dir(robot_config_1):
    attribute = getattr(robot_config_1, attribute_name)
    
    # Filtriamo: prendiamo solo gli oggetti che sono istanze di RobotConfig
    if isinstance(attribute, RobotConfig):
        # Usiamo il nome della variabile come nome nel menu (es: "fanuc_config")
        config_options[str(index)] = (attribute_name, attribute)
        index += 1

# Se non troviamo configurazioni, interrompiamo lo script
if not config_options:
    print("Errore: Nessuna configurazione di tipo RobotConfig trovata in robot_config.py")
    sys.exit(1)

# =============================================================================
# 2. MOSTRA IL MENU INTERATTIVO AUTOMATICO
# =============================================================================
print("=== SELEZIONE CONFIGURAZIONE ROBOT ===")
for key, (name, _) in config_options.items():
    print(f"[{key}] {name}")
print("======================================")

# =============================================================================
# 3. GESTIONE INPUT UTENTE
# =============================================================================
while True:
    scelta = input("Seleziona il numero del robot desiderato: ").strip()
    
    if scelta in config_options:
        config_name, config = config_options[scelta]
        print(f"\n-> Caricata configurazione: {config_name}\n")
        break
    else:
        print("Scelta non valida. Riprova.")



# =============================================================================
# Workspace sampling parameters
# =============================================================================
desired_poses = 200      # Number of valid poses to generate
m = 200              # Number of poses used for observability analysis
angle_threshold_deg = 20  # Minimum angle between laser direction and TCP z-axis in degrees
TASK_DIM = 6



def apply_coupling(q, config):
    q_out = q.copy()

    c = config.coupling

    if not c.get("enabled", False):
        return q_out

    if c["type"] == "q2_plus_q1":
        q_out[c["target"]] += q_out[c["source"]]

    return q_out

def dh_transform_dispatch(a, alpha, d, theta, mdh=True):
    mdh = config.convention
    if mdh:
        return mdh_transform(a, alpha, d, theta)
    else:
        return dh_transform(a, alpha, d, theta)

# ====================================================
# MDH transform
# ====================================================
def mdh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    T = np.zeros((4, 4))
    T[0,0], T[0,1], T[0,3] = ct, -st, a
    T[1,0], T[1,1], T[1,2], T[1,3] = st*ca, ct*ca, -sa, -d*sa
    T[2,0], T[2,1], T[2,2], T[2,3] = st*sa, ct*sa, ca, d*ca
    T[3,3] = 1.0
    return T

# ====================================================
# DH transform
# ====================================================

def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    T = np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,      sa,     ca,    d],
        [0,       0,      0,    1]
    ])
    return T


# ====================================================
# Forward kinematics
# ====================================================
def forward_kinematics(q, config):

    T = config.T_base.copy()
    q = apply_coupling(q, config)

    for i in range(config.n_joints):

        qi = -q[i] if config.invert_joints[i] else q[i]

        if config.joint_type[i] == "R":
            theta = qi + config.theta_offset[i]
            d_i = config.d[i]
        else:  # P
            theta = config.theta_offset[i]
            d_i = config.d[i] + qi

        A = dh_transform_dispatch(
            config.a[i],
            config.alpha[i],
            d_i,
            theta
        )

        T = T @ A   

    return T

# ====================================================
# Converts a 3×3 rotation matrix into a rotation vector (axis × angle).
# ====================================================


def rotation_matrix_to_rotvec(R):
    """
    NumPy-only conversion R (3x3) -> rotvec (3,)
    Numerically stable for theta ~ 0 and theta ~ pi.
    """
    eps = 1e-6
    trace = np.trace(R)
    cos_theta = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    # theta ~ 0: small-angle approximation
    if theta < eps:
        rx = 0.5 * (R[2,1] - R[1,2])
        ry = 0.5 * (R[0,2] - R[2,0])
        rz = 0.5 * (R[1,0] - R[0,1])
        return np.array([rx, ry, rz])

    #source:https://en.wikipedia.org/wiki/Rotation_matrix#Determining_the_axis,https://en.wikipedia.org/wiki/Rotation_matrix#Conversion_to_and_from_axis%E2%80%93angle
    # theta ~ pi: eigenvector method
    if np.abs(theta - np.pi) < eps:
        eigvals, eigvecs = np.linalg.eigh(R)
        idx = np.argmin(np.abs(eigvals - 1.0))
        axis = eigvecs[:, idx]
        axis = axis / np.linalg.norm(axis)
        return axis * theta

    # General case
    r_vec = np.array([R[2,1] - R[1,2],
                      R[0,2] - R[2,0],
                      R[1,0] - R[0,1]])
    axis = r_vec / (2.0 * np.sin(theta))
    return axis * theta



def build_symbolic_jacobian_func(config):
    """
    Costruisce la funzione Jacobiana simbolica e la lambdifica.
    Restituisce una callable J_func(q_vals, a_vals, alpha_vals, d_vals, theta0_vals)
    che ritorna un array NumPy (TASK_DIM, n_params).
    """
    n = config.n_joints
    T_sym, (q, a, alpha, d, theta0) = build_symbolic_fk(config)

    p = T_sym[:3, 3]   # posizione TCP

    # parametri identificabili concatenati nell'ordine: a, alpha, d, theta_offset
    all_params = list(a) + list(alpha) + list(d) + list(theta0)

    # Jacobiano simbolico rispetto ai parametri (non ai giunti!)
    J_sym = sp.zeros(3, len(all_params))
    for j, par in enumerate(all_params):
        J_sym[:, j] = p.diff(par)

    #J_sym = sp.simplify(J_sym)   # opzionale ma utile per robot semplici

    args = list(q) + list(a) + list(alpha) + list(d) + list(theta0)
    J_func = sp.lambdify(args, J_sym, modules="numpy")
    return J_func



def symbolic_jacobian_params(q, params, selected_cols, config):
    """
    Valuta il Jacobiano simbolico per la posa q e i parametri params.
    Ritorna J_red (TASK_DIM, len(selected_cols)).
    """
    n = config.n_joints
    q_vals     = list(q)
    a_vals     = list(params[0:n])
    alpha_vals = list(params[n:2*n])
    d_vals     = list(params[2*n:3*n])
    theta0_vals= list(params[3*n:4*n])

    # J ha shape (3, n_params) — np.array
    J_full = np.array(J_func_symbolic(*q_vals, *a_vals, *alpha_vals, *d_vals, *theta0_vals),
                      dtype=np.float64)

    return J_full[:TASK_DIM, selected_cols]   # shape (TASK_DIM, len(selected_cols))



def numeric_jacobian_params(q, params, selected_cols, config, L=5.9):
    params = np.asarray(params, dtype=float)
    n = config.n_joints

    # Calcolo dello stato nominale (T0, p0, R0)
    T0 = forward_kinematics(q, config)
    p0 = T0[:3, 3]
    R0 = T0[:3, :3]

    J_red = np.zeros((TASK_DIM, len(selected_cols)))

    for j, col in enumerate(selected_cols):
        # Logica del passo adattativo (delta_use) basato sul valore del parametro
        params_p = params.copy()
        delta_use = max(abs(params_p[col]) * 1e-6, 1e-6)
        params_p[col] += delta_use

        # Calcolo cinematica diretta perturbata in avanti
        T_fwd = forward_kinematics(q, update_config_params(config, params_p))
        
        # 1. Calcolo del rapporto incrementale per la posizione (differenza in avanti)
        pos_deriv = (T_fwd[:3, 3] - p0) / delta_use

        # 2. Gestione dei flussi in base alla dimensione del task
        if TASK_DIM == 3:
            J_red[:, j] = pos_deriv
        else:
            # Calcolo dell'errore di rotazione rispetto allo stato nominale R0
            R_err = T_fwd[:3, :3] @ R0.T
            rot_diff = rotation_matrix_to_rotvec(R_err)
            rot_deriv = rot_diff / delta_use  # Rapporto incrementale per la rotazione
            
            # Assegnazione al Jacobiano (con adimensionalizzazione della posizione tramite L)
            J_red[:3, j] = pos_deriv 
            J_red[3:, j] = rot_deriv

    return J_red

def numeric_jacobian_params1(q, params, selected_cols, config, L=5.9, delta=1e-6):
    params = np.asarray(params, dtype=float)
    n = config.n_joints

    T0 = forward_kinematics(q, config)
    p0 = T0[:3, 3]
    R0 = T0[:3, :3]

    J_red = np.zeros((TASK_DIM, len(selected_cols)))

    for j, col in enumerate(selected_cols):

        # Perturbazione avanti e indietro
        params_fwd = params.copy(); params_fwd[col] += delta
        params_bwd = params.copy(); params_bwd[col] -= delta

        T_fwd = forward_kinematics(q, update_config_params(config, params_fwd))
        T_bwd = forward_kinematics(q, update_config_params(config, params_bwd))

        # Differenze centrali — posizione
        pos_diff = (T_fwd[:3, 3] - T_bwd[:3, 3]) / (2 * delta)

        # Differenze centrali — rotazione
        R_err = T_fwd[:3, :3] @ T_bwd[:3, :3].T
        rot_diff = rotation_matrix_to_rotvec(R_err) / (2 * delta)

        if TASK_DIM == 3:
            J_red[:, j] = pos_diff
        else:
            J_red[:3, j] = pos_diff / L
            J_red[3:, j] = rot_diff

    return J_red

def update_config_params(config, params):
    """
    Crea una copia leggera della config o aggiorna i valori 
    basandosi sull'indice del vettore params.
    """
    import copy
    new_config = copy.copy(config) # Shallow copy
    n = config.n_joints
    
    # Esempio di mappatura (modifica in base al tuo ordine in 'params')
    new_config.a            = params[0 : n]
    new_config.alpha        = params[n : 2*n]
    new_config.d            = params[2*n : 3*n]
    new_config.theta_offset = params[3*n : 4*n]
    
    return new_config



def remove_pose_from_list(lst, pose_to_remove, atol=1e-8):
    for i, p in enumerate(lst):
        if np.allclose(p, pose_to_remove, atol=atol):
            del lst[i]
            break


# =============================================================================
# Selects an optimal subset of joint angles from a given pool to maximize the observability index O1 for robot parameter identification.
# =============================================================================

# =============================================================================
# Cache-aware observability index
# =============================================================================

# =============================================================================
# Cache vettoriale (array-based) — sostituisce la cache a dizionario nel loop caldo
# =============================================================================

def build_J_from_cache(poses, cache):
    key = lambda q: tuple(np.round(q, 8))
    return np.vstack([cache[key(q)] for q in poses]).astype(np.float32)


def compute_O1_from_cache(poses, cache):
    m = len(poses)
    J = build_J_from_cache(poses, cache)
    try:
        _, S, _ = np.linalg.svd(J, full_matrices=False)
        S_nz = S[S > 1e-8]
        if len(S_nz) == 0:
            return -np.inf
        return float((np.prod(S_nz)) ** (1.0 / len(S_nz)) / np.sqrt(m))
    except np.linalg.LinAlgError:
        return -np.inf


def opt_cache(pool, nominal_params, selected_indices, config, L=2.9):
    """Cache a dizionario (invariata, per compatibilità con il resto dello script)."""
    cache = {}
    key = lambda q: tuple(np.round(q, 8))
    print(f"  Precalcolo cache: {len(pool)} Jacobiani...")
    for i, q in enumerate(pool):
        cache[key(q)] = numeric_jacobian_params(
            q, nominal_params, selected_indices, config, L=L
        ).astype(np.float32)
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(pool)}")
    print("  Cache pronta.")
    return cache


def build_indexed_cache(pool, cache):
    """
    Converte la cache a dizionario in un array NumPy indicizzato, riusando
    i Jacobiani già calcolati (nessun ricalcolo). Necessario per la SVD batched.
    """
    key = lambda q: tuple(np.round(q, 8))
    key2idx = {key(q): i for i, q in enumerate(pool)}
    all_J = np.stack([cache[key(q)] for q in pool], axis=0)  # (n_pool, TASK_DIM, n_params)
    return all_J, key2idx


def poses_to_indices(poses, key2idx):
    key = lambda q: tuple(np.round(q, 8))
    return np.array([key2idx[key(q)] for q in poses], dtype=np.int64)


def compute_O1_batch(all_J, idx_matrix, m):
    """
    Calcola O1 per N configurazioni candidate IN UNA SOLA chiamata SVD.
    idx_matrix: (n_candidati, n_poses_per_config) indici in all_J.
    """
    J_stack = all_J[idx_matrix]                      # (n_cand, n_poses, TASK_DIM, n_params)
    n_cand, n_poses, task_dim, n_params = J_stack.shape
    J_stack = J_stack.reshape(n_cand, n_poses * task_dim, n_params)

    S = np.linalg.svd(J_stack, full_matrices=False, compute_uv=False)  # (n_cand, k)

    mask   = S > 1e-8
    n_nz   = mask.sum(axis=1)
    S_safe = np.where(mask, S, 1.0)
    O1_all = np.exp(np.log(S_safe).sum(axis=1) / np.maximum(n_nz, 1)) / np.sqrt(m)
    O1_all = np.where(n_nz == 0, -np.inf, O1_all)
    return O1_all


def add_find_vectorized(gamma_idx, Omega_idx, all_J, m):
    mask = ~np.isin(Omega_idx, gamma_idx)
    candidates = Omega_idx[mask]
    if len(candidates) == 0:
        return gamma_idx, None

    idx_matrix = np.tile(gamma_idx, (len(candidates), 1))
    idx_matrix = np.concatenate([idx_matrix, candidates[:, None]], axis=1)

    O1_all = compute_O1_batch(all_J, idx_matrix, m)
    best_pos = np.argmax(O1_all)
    return np.append(gamma_idx, candidates[best_pos]), candidates[best_pos]


def remove_find_vectorized(gamma_idx, all_J, m):
    n = len(gamma_idx)
    idx_matrix = np.array([np.delete(gamma_idx, i) for i in range(n)])
    O1_all = compute_O1_batch(all_J, idx_matrix, m)
    best_pos = np.argmax(O1_all)
    return idx_matrix[best_pos], gamma_idx[best_pos]

def optimize_observability(joint_angles_pool, nominal_params, m, selected_indices,
                           config = config,
                           k_init=100, k_min=1, max_iter=70, patience=7,
                           early_stop_patience=21, max_while=200):

    cache = build_jacobian_cache(joint_angles_pool, nominal_params, selected_indices, config)
    all_J, key2idx = build_indexed_cache(joint_angles_pool, cache)   # ← NUOVO

    Omega   = [q.copy() for q in joint_angles_pool]
    Omega_idx = np.arange(len(Omega))                                 # ← NUOVO
    gamma_m = random.sample(Omega, m)
    gamma_idx = poses_to_indices(gamma_m, key2idx)                    # ← NUOVO

    O_best     = compute_O1_batch(all_J, gamma_idx[None, :], m)[0]
    gamma_best_idx = gamma_idx.copy()
    history       = [O_best]
    history_curr  = [O_best]
    k, no_improve = k_init, 0

    for it in range(max_iter):
        flag, it_while = True, 0

        while flag and it_while < max_while:
            it_while += 1
            gamma_idx, zeta_plus  = add_find_vectorized(gamma_idx, Omega_idx, all_J, m)
            gamma_idx, zeta_minus = remove_find_vectorized(gamma_idx, all_J, m)

            if zeta_plus == zeta_minus:
                O_curr = compute_O1_batch(all_J, gamma_idx[None, :], m)[0]
                flag = False
                history_curr.append(O_curr)
                if O_curr > O_best:
                    O_best, gamma_best_idx = O_curr, gamma_idx.copy()
                    no_improve, k = 0, k_init
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        k = max(k_min, k // 2)

        if it_while >= max_while:
            O_curr = compute_O1_batch(all_J, gamma_idx[None, :], m)[0]
            history_curr.append(O_curr)
            if O_curr > O_best:
                O_best, gamma_best_idx = O_curr, gamma_idx.copy()

        gamma_best_set = set(gamma_best_idx.tolist())
        Omega_R_idx = np.array([i for i in Omega_idx if i not in gamma_best_set])
        k_actual = min(k, len(gamma_best_idx), len(Omega_R_idx))

        out_pos  = np.random.choice(len(gamma_best_idx), k_actual, replace=False)
        in_pos   = np.random.choice(len(Omega_R_idx),   k_actual, replace=False)

        gamma_idx = np.delete(gamma_best_idx, out_pos)
        gamma_idx = np.append(gamma_idx, Omega_R_idx[in_pos])

        history.append(O_best)
        if no_improve >= early_stop_patience:
            break

    gamma_best = [Omega[i] for i in gamma_best_idx]   # torna a liste di array q, come prima
    return gamma_best, O_best, history, history_curr, cache

def split_params(params, n):
    return params[:n], params[n:2*n], params[2*n:3*n], params[3*n:4*n]

# =============================================================================
# Analyzes the identifiability of robot parameters from a Jacobian matrix J using singular value decomposition (SVD).
# =============================================================================

def analyze_identifiability(J_scaled, col_norms, relative_threshold=1e-12):
    """
    Esegue la SVD sullo Jacobiano SCALATO per la stabilità numerica e il calcolo
    del rango, ma riporta le 'magnitudes' e 'variances' nello spazio UNSCALED
    (reale), dividendo/moltiplicando per la norma di colonna col_norms.
    """
    U, S, Vh = np.linalg.svd(J_scaled, full_matrices=False)
    V = Vh.T

    threshold = relative_threshold * S[0]
    r = np.sum(S > threshold)
    cond = S[0] / S[-1] if S[-1] > 1e-12 else np.inf

    magnitudes_scaled = np.linalg.norm(S.reshape(1,-1) * V, axis=1)
    magnitudes = magnitudes_scaled * col_norms

    variances_scaled = np.linalg.norm(V / (S.reshape(1,-1) + 1e-12), axis=1)
    variances = variances_scaled / (col_norms + 1e-12)

    return magnitudes, variances, r, S, cond



def plot_identifiability(magnitudes, variances, config = config, selected_indices=None):
    """
    Plot magnitude and variance of kinematic parameters.
    If selected_indices is provided, plots only the selected subset with their labels.
    """
    n = config.n_joints
    n_params_full = 4 * n

    # Full parameter labels derived from config
    full_labels = (
        [f"a{i+1}"      for i in range(n)] +
        [f"alpha{i+1}"  for i in range(n)] +
        [f"d{i+1}"      for i in range(n)] +
        [f"offset{i+1}" for i in range(n)] +
        [f"t{i+1}"      for i in range(len(magnitudes) - n_params_full)]  # extra params
    )

    if selected_indices is not None:
        labels = [full_labels[i] for i in selected_indices]
    else:
        labels = full_labels[:len(magnitudes)]

    indices = np.arange(len(magnitudes))

    plt.figure(figsize=(16, 6))

    plt.subplot(1, 2, 1)
    plt.bar(indices, magnitudes, color='steelblue')
    plt.xticks(indices, labels, rotation=45, ha="right")
    plt.title("Magnitude of Parameters")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.bar(indices, variances, color='darkorange')
    plt.xticks(indices, labels, rotation=45, ha="right")
    plt.title("Variance of Parameters")
    plt.grid(True)

    plt.tight_layout()
    plt.show()



# =============================================================================
# Generate valid, laser-visible poses within workspace
# =============================================================================


poses = []
joint_angles_list = []

print("🚀 Generating poses visible to the laser...\n")

# Define nominal params from config
nominal_params = np.concatenate([
    config.a,
    config.alpha,
    config.d,
    config.theta_offset
])

## ============================================================
# Caricamento e Generalizzazione delle Pose dal CSV
# ============================================================
csv_filename = "giunti.csv"

# Carichiamo il CSV impostando la colonna 'id' come indice del DataFrame
# In questo modo isoliamo le colonne dei giunti ('q1_m', 'q2_deg', ecc.)
df = pd.read_csv(csv_filename, index_col="id")

print(f"✅ Loaded {len(df)} poses from '{csv_filename}'")

# 1. Generazione dinamica dei nomi delle colonne in base al tipo di giunto nel config
required_cols = []
for idx in range(config.n_joints):
    j_type = config.joint_type[idx]
    j_num = idx + 1
    
    if j_type == "R":
        required_cols.append(f"q{j_num}_deg")
    elif j_type == "P":
        required_cols.append(f"q{j_num}_m")
    else:
        raise ValueError(f"Tipo di giunto sconosciuto '{j_type}' al giunto {j_num}")

# Controllo di sicurezza sulle colonne del CSV
assert all(col in df.columns for col in required_cols), (
    f"❌ Errore! Colonne del CSV non corrispondenti.\n"
    f"Attese dal config: {required_cols}\n"
    f"Presenti nel CSV:   {list(df.columns)}"
)

# 2. Estrazione dei dati nell'ordine corretto richiesto dal robot
# df[required_cols] garantisce l'ordine q1, q2, q3... indipendentemente dall'ordine nel CSV
raw_data = df[required_cols].to_numpy()

# 3. Creazione della maschera booleana per i giunti rotazionali
is_rotational = np.array([j_type == "R" for j_type in config.joint_type])

# 4. Calcolo dei fattori di conversione (vettorizzato)
# Se il giunto è rotazionale (True) -> pi/180 (da deg a rad)
# Se il giunto è prismatico (False) -> 1.0 (resta in metri)
conversion_factors = np.where(is_rotational, np.pi / 180.0, 1.0)

# 5. Moltiplicazione element-wise per riga (Broadcasting di NumPy)
joint_angles_array = raw_data * conversion_factors

print(f"Shape finale della matrice dei giunti: {joint_angles_array.shape}")

# FK con config
poses = []
for q in joint_angles_array:
    T = forward_kinematics(q, config)   # ← config
    poses.append(T[:3, 3])
poses = np.vstack(poses)

print(f"Generated {len(poses)} valid poses.")


# ============================================================
# Jacobiano totale
# ============================================================
n_params = len(nominal_params)
N = len(joint_angles_array)
all_cols = np.arange(n_params)

J_total_array = np.empty((TASK_DIM*N, n_params), dtype=np.float32)

config.reach_max = 5.9

for i, q in enumerate(joint_angles_array):
    J_q = numeric_jacobian_params(   
        q, nominal_params, all_cols, config, L=config.reach_max
    )
    J_total_array[TASK_DIM*i : TASK_DIM*(i+1), :] = J_q

J_identification_tmp = J_total_array

current_row = 0

for k in range(len(joint_angles_list)):
    # 1. Dividiamo SOLO la posizione dell'End Effector (le prime 3 righe di questo passo) per il reach
    J_identification_tmp[current_row : current_row + 3, :] /= 5.9
    
    # Avanziamo oltre il blocco EE (se TASK_DIM=6, le tre righe di rotazione rimangono intatte)
    current_row += TASK_DIM

# ---- Preconditioning per colonne (come nella versione screw) ----
# Il preconditioning per colonna serve solo a stabilizzare la SVD e a
# rendere magnitudes/variances confrontabili tra loro.
col_norms = np.linalg.norm(J_identification_tmp, axis=0)
col_norms[col_norms == 0] = 1.0
H = np.diag(1.0 / col_norms)
J_identification = J_identification_tmp @ H

magnitudes, variances, rank, S, cond_num = analyze_identifiability(J_identification, col_norms)


# ============================================================
# Identifiability analysis
# ============================================================


print("\n================ IDENTIFICATION JACOBIAN ================")
print(f"Condition number: {cond_num:.2e}")
print(f"Effective rank  : {rank}")

# Mostriamo prima il grafico così l'utente può valutare visivamente le soglie
plot_identifiability(magnitudes, variances, config)

print("\n---------------- THRESHOLD SELECTION ----------------")
# Richiesta soglia per Magnitude
input_mag = input("Inserisci la soglia per MAGNITUDE [Default: 1]: ").strip()
threshold_mag = float(input_mag) if input_mag else 1.0

# Richiesta soglia per Varianza
input_var = input("Inserisci la soglia per VARIANCE  [Default: 10]: ").strip()
threshold_var = float(input_var) if input_var else 10.0

print(f"\n➔ Applicando le soglie: Magnitude < {threshold_mag} & Variance < {threshold_var}")

# Applicazione delle maschere con i nuovi valori inseriti
selected_mask    = (magnitudes > threshold_mag) & (variances < threshold_var)
selected_indices = np.where(selected_mask)[0]

print(f"➔ Parametri selezionati: {len(selected_indices)} su {len(magnitudes)}")

# ============================================================
# Manual parameter inclusion (Multiple)
# ============================================================
print("\n---------------- MANUAL PARAMETERS INCLUSION ----------------")
print("Inserisci gli indici dei parametri da includere forzatamente.")
print("Puoi inserire numeri singoli o separati da virgola (es: 14, 15, 22).")
input_indices = input("Indici [Premi INVIO per default 14]: ").strip()

indices_to_add = []

if not input_indices:
    indices_to_add = [] # Nessuna aggiunta forzata se premi invio, scelta più pulita e sicura
else:
    # Dividiamo la stringa sulle virgole e convertiamo in interi pulendo gli spazi
    for item in input_indices.split(","):
        item = item.strip()
        if item:  # Salta eventuali spazi vuoti causati da doppie virgole
            try:
                indices_to_add.append(int(item))
            except ValueError:
                print(f"⚠️ '{item}' non è un numero valido e verrà ignorato.")

# Rimuoviamo eventuali duplicati inseriti dall'utente nella stringa stessa
indices_to_add = list(set(indices_to_add))

# Aggiungiamo solo gli indici che non sono già presenti
nuovi_aggiunti = []
for idx in indices_to_add:
    if idx not in selected_indices:
        selected_indices = np.append(selected_indices, idx)
        nuovi_aggiunti.append(idx)

# Ordiniamo l'array finale se c'è stata almeno un'aggiunta
if nuovi_aggiunti:
    selected_indices = np.sort(selected_indices)
    print(f"✅ Indici aggiunti manualmente: {nuovi_aggiunti}")
else:
    print("ℹ️ Nessun nuovo indice aggiunto (tutti quelli inseriti erano già presenti o non validi).")

print(f"Indici selezionati finali: {selected_indices.tolist()}")

# ← Labels DOPO aver finalizzato selected_indices
n = config.n_joints
param_labels = (
    [f"a{i+1}"      for i in range(n)] +
    [f"alpha{i+1}"  for i in range(n)] +
    [f"d{i+1}"      for i in range(n)] +
    [f"offset{i+1}" for i in range(n)]
)
selected_labels = [param_labels[i] for i in selected_indices]  # ✅

print("Selected parameters indices:", selected_indices)
print("Selected labels            :", selected_labels)

# ============================================================
# Correlation analysis
# ============================================================
U, S, Vh = np.linalg.svd(J_identification, full_matrices=False)
V = Vh.T
corr_matrix_svd = np.corrcoef(J_identification, rowvar=False)  # ✅ shape (n_params, n_params)

# Label ordine: a1..alpha1..d1..theta1.. per ogni giunto

corr_labels = (
    [f"a{i+1}"      for i in range(n)] +
    [f"alpha{i+1}"  for i in range(n)] +
    [f"d{i+1}"      for i in range(n)] +
    [f"offset{i+1}" for i in range(n)]
)

plt.figure(figsize=(10, 8))
plt.imshow(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Correlation coefficient")
plt.xticks(np.arange(len(corr_labels)), corr_labels, rotation=90)
plt.yticks(np.arange(len(corr_labels)), corr_labels)
plt.title("Parameter Correlation Matrix from SVD")
plt.tight_layout()
plt.show()

print("\n================ STRONGLY CORRELATED PARAMETERS (|corr| > 0.7) ================")
strong_corr = np.where(np.abs(corr_matrix_svd) > 0.9)
for i, j in zip(*strong_corr):
    if i < j:
        print(f"{corr_labels[i]} ↔ {corr_labels[j]} : corr = {corr_matrix_svd[i,j]:.2f}")

# ============================================================
# Reduced matrix — full analysis
# ============================================================
J_reduced = J_identification[:, selected_indices]
col_norms_sel = col_norms[selected_indices]
magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced,col_norms_sel)

print("\n===== REDUCED JACOBIAN ANALYSIS =====")
print(f"Reduced shape : {J_reduced.shape}")
print(f"Condition number (reduced): {cond_r:.2e}")
print(f"Rank (reduced): {rank_r}")


plot_identifiability(magn_r, var_r, config, selected_indices=selected_indices)

# ============================================================
# Visualization — all poses
# ============================================================
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(poses[:, 0], poses[:, 1], poses[:, 2], c='b', s=20)
ax.set_title(f"{len(poses)} TCP Poses")
ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
plt.show()

# ============================================================
# Observability optimization
# ============================================================
# DOPO
γ_best, O_best, history, history_curr, cache = optimize_observability(
    joint_angles_array, nominal_params, m, selected_indices, config
)

print("\nOptimized subset of poses selected.")
print(f"Best observability index O1: {O_best:.6f}")



# ============================================================
# Save optimized joint angles with dynamic type check
# =============================================-==============
opt_joint_angles_raw = np.stack(γ_best)
num_joints = opt_joint_angles_raw.shape[1]

# Creiamo una copia per la conversione
opt_joint_angles_final = opt_joint_angles_raw.copy()

# Ciclo sui giunti per controllare il tipo (R = Revolute, P = Prismatic)
for i in range(num_joints):
    if config.joint_type[i] == "R":
        # Converte in gradi solo se è un giunto rotatoide
        opt_joint_angles_final[:, i] = np.degrees(opt_joint_angles_raw[:, i])
    else:
        # Se è "P" (Prismatico), mantiene il valore originale (metri/mm)
        # Non serve fare nulla perché abbiamo già copiato i dati, 
        # ma lo scriviamo come logica concettuale
        pass

# Creazione DataFrame e salvataggio
opt_joints_df = pd.DataFrame(
    opt_joint_angles_final,
    columns=[f"q{i+1}" for i in range(num_joints)]
)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
opt_joints_filename = f"optimized_joint_angles_{timestamp}.csv"
opt_joints_df.to_csv(opt_joints_filename, index=False)

print(f"File salvato: {opt_joints_filename}")

# ============================================================
# Plot O1 evolution
# ============================================================
history_best = np.array(history)
history_curr = np.array(history_curr)

plt.figure(figsize=(10, 6))
plt.plot(history_best, color='blue',   marker='o', linestyle='-',  linewidth=2, markersize=6, label='Best O1')
plt.plot(history_curr, color='orange', marker='s', linestyle='--', linewidth=2, markersize=5, alpha=0.8, label='Current O1')
plt.title("Evolution of the Observability Index O1", fontsize=14)
plt.xlabel("Iteration"); plt.ylabel("O1")
plt.grid(True, linestyle=':', linewidth=0.7, alpha=0.7)
plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
plt.tight_layout()
plt.show()

# ============================================================
# Visualization — optimized subset
# ============================================================
optimized_positions = np.array([
    forward_kinematics(q ,config)[:3, 3]   # ← config
    for q in γ_best
])

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(optimized_positions[:, 0], optimized_positions[:, 1], optimized_positions[:, 2],
           c='r', s=40, label='Optimized subset')
ax.scatter(poses[:, 0], poses[:, 1], poses[:, 2],
           c='lightgray', s=10, alpha=0.5, label='All poses')
ax.set_title("Optimized Pose Subset (Red) vs Full Workspace")
ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
ax.legend()
plt.show()

# ============================================================
# Save O1 history
# ============================================================
history_df = pd.DataFrame({"Best_O1": history_best, "Current_O1": history_curr})
history_filename = f"observability_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
history_df.to_csv(history_filename, index=True)
print(f"Saved observability evolution to '{history_filename}'")

# ============================================================
# Plot optimized joint angles
# ============================================================
n = config.n_joints
joint_labels = [rf'$\theta_{i+1}$' for i in range(n)]   # ← generico su n_joints
gamma_array  = np.array(γ_best)

fig, axes = plt.subplots(n, 1, figsize=(10, 2*n), sharex=True)
# Nel loop del plot finale
for i in range(n):
    is_rot = (config.joint_type[i] == "R")
    data_to_plot = np.degrees(gamma_array[:, i]) if is_rot else gamma_array[:, i]
    axes[i].scatter(range(len(gamma_array)), data_to_plot, marker='x')
    unit = "[°]" if is_rot else "[m]"
    axes[i].set_ylabel(f"{joint_labels[i]} {unit}")
axes[-1].set_xlabel("Optimized pose index")
plt.tight_layout()
plt.show()

# ============================================================
# Final Analysis of Optimized Subset
# ============================================================

# Ricostruiamo lo Jacobiano totale per il set ottimizzato (gamma_best)
# Usiamo i parametri nominali e solo gli indici selezionati
J_final_opt = np.vstack([
    numeric_jacobian_params(q, nominal_params, selected_indices, config, L=config.reach_max)
    for q in γ_best
])

# Calcolo SVD per ottenere il numero di condizionamento
_, S_final, _ = np.linalg.svd(J_final_opt, full_matrices=False)
cond_final = S_final[0] / S_final[-1] if S_final[-1] > 1e-12 else np.inf

print("\n================ FINAL OPTIMIZATION RESULTS ================")
print(f"Number of optimized poses : {len(γ_best)}")
print(f"Final Condition Number    : {cond_final:.4e}")
print(f"Final Observability (O1)  : {O_best:.6f}")
print("============================================================\n")