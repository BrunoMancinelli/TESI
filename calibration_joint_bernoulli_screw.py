# =============================================================================
# Import libraries
# =============================================================================
from scipy.linalg import expm, logm
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import csv
import sympy as sp
from spatialmath import SE3
from scipy.spatial.transform import Rotation as Rot
from robot_config_1 import planar_hyrman1   #  IMPORT CONFIG
#from symbolic_fk import build_symbolic_fk
import scipy.linalg
from dataclasses import dataclass, field
from typing import List


FIGDIR = "figures_vector"
os.makedirs(FIGDIR, exist_ok=True)

def save_fig(name, fmt="pdf"):
    """Save the current matplotlib figure as vector graphics (pdf/svg/eps)."""
    path = os.path.join(FIGDIR, f"{name}.{fmt}")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved vector figure: {path}")



# =============================================================================
#  TASK DIMENSION: 3 = position only | 6 = position + orientation
# =============================================================================
TASK_DIM = 6   # <--- change here

assert TASK_DIM in (3, 6), "TASK_DIM must be 3 (position only) or 6 (position + orientation)"

# =============================================================================
#  JACOBIAN MODE: "symbolic" or "numeric", USE NUMERIC
# =============================================================================
JACOBIAN_MODE = "numeric"  

assert JACOBIAN_MODE in ("symbolic", "numeric"), \
    "JACOBIAN_MODE must be 'symbolic' or 'numeric'"

# =============================================================================
# ACCELEROMETER SETTINGS
# =============================================================================
# Set to True to include accelerometer data in calibration.
# When False the code runs sexactly as before (no accelerometer effect).
USE_ACCELEROMETERS = False


# Gravity vector expressed in the world frame  [m/s²]
G_WORLD = np.array([0.0, 0.0, -9.81])

BLOCK = 10  # 6 twist + 4 compliance per giunto


# =============================================================================
# PAYLOAD SETTINGS (massa esterna fissata alla flangia utensile / EE)
# =============================================================================
# Se True, il carico viene iniettato come tip-wrench all'inizio della
# ricorsione backward in compute_internal_forces, PRIMA del giunto n-1.
# Cosi' la forza peso viene propagata con il braccio di leva corretto
# (comprensivo dell'offset T_tool) su tutti i link a monte, invece di
# essere sommata al baricentro locale dell'ultimo link.
USE_PAYLOAD = True

M_PAYLOAD = 72.0  # kg

# Baricentro del payload rispetto al frame della FLANGIA UTENSILE (T_tool),
# in metri, espresso negli assi locali della flangia. Se il carico e'
# appeso esattamente sul punto della flangia lascialo a zero; se pende
# sotto/oltre, misuralo (es. 0.15 m lungo z locale della flangia ->
# np.array([0.0, 0.0, 0.15])).
R_COM_PAYLOAD_TOOL = np.array([0.0, 0.0, 0.0])


# =============================================================================
# Robot configuration
# =============================================================================

config = planar_hyrman1

# Extract nominal parameters from config
a_n          = config.a.copy()
alpha_n      = config.alpha.copy()
d_n          = config.d.copy()
theta_offset = config.theta_offset.copy()

E_BEAM = config.link_beam_axis_real # asse link
E_BEAM1 = config.link_beam_axis_split # asse link er split
reach = config.workspace_limits.get("reach_max", 1)
T_TOOL_FOR_PAYLOAD = config.T_TOOL_FOR_PAYLOAD
ROBOT_MASSES = config.link_masses
MASSES = list(ROBOT_MASSES.values())
LINK_SPLIT_MAP = config.LINK_SPLIT_MAP #link che si devono splittare perche parametri dh diversi da posizione link
L_BEAM_REAL = config.L_BEAM_REAL #lunghezza link
R_COM_LOCAL = config.R_COM_LOCAL
R_COM_LOCAL_LINK = config.R_COM_LOCAL_LINK
EA_LIST = config.EA_LIST
GJ_LIST  = config.GJ_LIST
EITRANS1_LIST = config.EITRANS1_LIST
EITRANS2_LIST = config.EITRANS2_LIST
N = config.n_joints
ACCEL_LINK_INDICES = config.ACCEL_LINK_INDICES
CYLINDRICAL_LINKS = config.CYLINDRICAL_LINKS
EQUAL_LINKS = config.EQUAL_LINKS
#EQUAL_LINKS = []
MASTER = config.MASTER
#MASTER = {}

_AXIS_NAMES = ['1', '2', '3']

# =============================================================================
# JOINT STIFFNESS MATRICES (FEM nominale — non calibrate)
# Matrici fornite in unità FEM: [Fx,Fy,Fz] in N/mm, [Mx,My,Mz] in N*mm/rad.
# Vengono convertite in SI (N/m, N*m/rad) con convert_K_to_SI, ESATTAMENTE
# come in simulated_poses_flex.py, per evitare il disallineamento di unità
# che altrimenti farebbe assorbire ai c_links (calibrati) un bias dovuto
# alla cedevolezza di giunto (fissa, non calibrata) mal scalata.
# Giunto 1 (prismatico su carrello): trascurato → None
# =============================================================================

def convert_K_to_SI(K_mm):
    """N/mm, N, N*mm/rad (FEM) -> N/m, N, N*m/rad (SI). Identica a simulated_poses_flex.py."""
    K_si = K_mm.copy()
    K_si[0:3, 0:3] *= 1e3    # N/mm -> N/m
    K_si[0:3, 3:6] *= 1.0    # N/rad invariato
    K_si[3:6, 0:3] *= 1.0    # N invariato
    K_si[3:6, 3:6] *= 1e-3   # N*mm/rad -> N*m/rad
    return K_si




#K_joints = [convert_K_to_SI(K) if K is not None else None for K in K_joints_FEM]
K_joints = [None] + [None for _ in range(N - 1)]

C_joints = []
for K in K_joints:#
    if K is not None:
        try:
            C_joints.append(np.linalg.inv(K))
        except np.linalg.LinAlgError:
            C_joints.append(np.linalg.pinv(K))
    else:
        C_joints.append(None)

def apply_joint_preprocessing(q_raw):
    """Portata da split.py: accoppiamento q2_plus_q1 + inversione segno."""
    q_eff = q_raw.copy()
    c = config.coupling
    if c.get("enabled", False) and c["type"] == "q2_plus_q1":
        q_eff[c["target"]] += q_eff[c["source"]]
    q_eff = np.array([-q_eff[i] if config.invert_joints[i] else q_eff[i]
                       for i in range(len(q_eff))])
    return q_eff


def _pure_translation(vec):
    T = np.eye(4)
    T[:3, 3] = vec
    return T

def compute_zero_pos(a, alpha, d, theta):
    n_joints = len(a)
    T = config.T_base.copy()
    T_mid = config.T_base.copy()
    frames = [T.copy()]
    frames_mid = [T.copy()]

    for i in range(n_joints):
        if config.convention:   # MDH
            A_h1 = mdh_half1(a[i], alpha[i], d[i], theta[i])
            A_h2 = mdh_half2(a[i], alpha[i], d[i], theta[i])
        else:                   # DH
            A_h1 = dh_half1(a[i], alpha[i], d[i], theta[i])
            A_h2 = dh_half2(a[i], alpha[i], d[i], theta[i])        
        if config.convention == False:
            A = dh_transform(a[i], alpha[i], d[i], theta[i])
        else:
            A = mdh_transform(a[i], alpha[i], d[i], theta[i])
        T = T @ A
        T_mid = T_mid @ A_h1
        frames_mid.append(T_mid.copy())
        frames.append(T.copy())
    return frames, T


def compute_twist(joint_type, R, p):
    z = R[:, 2]
    if joint_type == "R":
        omega = z
        v = -np.cross(omega, p)
    else:
        omega = np.zeros(3)
        v = z
    return np.concatenate([omega, v])


def compute_twist_hat(twist):
    xihat = np.zeros((4, 4))
    xihat[:3, :3] = skew(twist[:3])
    xihat[:3, 3] = twist[3:]
    return xihat

def compute_rigid_frames(q, twists, corr_mats, frames):
    """
    Ricostruisce le pose fisiche correnti dei frame di giunto (forma screw)
    e le trasformazioni relative locali T_local[i] (frame i -> i+1),
    """    
    n = len(twists)
    T_cum = np.eye(4)
    T_actual = [frames[0].copy()]
    T_local = []
    for i in range(n):
        T_cum = T_cum @ se3_exp(twists[i][:3]*q[i], twists[i][3:]*q[i]) @ corr_mats[i]
        T_i_actual = T_cum @ frames[i+1]
        T_local.append(np.linalg.inv(T_actual[i]) @ T_i_actual)
        T_actual.append(T_i_actual)

    return T_local, T_actual
    
def compute_kinematics_poe(params, q, corr_mats = None):
    a, alpha, d, theta = split_params(params)
    n_joints = len(a)
    frames, M = compute_zero_pos(a, alpha, d, theta)
    if corr_mats is None:
        corr_mats = [np.eye(4)] * n_joints
    T = np.eye(4)
    for i in range(n_joints):
        R = frames[i][:3, :3]
        p = frames[i][:3, 3]
        twist = compute_twist(config.joint_type[i], R, p)
        xi_hat = compute_twist_hat(twist)
        T = T @ se3_exp(twist[:3]*q[i], twist[3:]*q[i]) @ corr_mats[i]

    T = T @ M
    return T





def _step_for_bernoulli_param(local_col, value,
                               eps_lin=1e-6, floor_lin=1e-9,
                               eps_ang=1e-6, floor_ang=1e-9,
                               eps_compliance=1e-11, floor_compliance=1e-12):
    """
    local_col dentro il blocco a 10 del singolo giunto:
      [0,3)  -> componenti lineari del twist
      [3,6)  -> componenti angolari del twist
      [6,10) -> compliance dirette [c_EA, c_GJ, c_EItrans1, c_EItrans2]
    """
    if local_col < 3:
        return max(abs(value) * eps_lin, floor_lin)
    elif local_col < 6:
        return max(abs(value) * eps_ang, floor_ang)
    else:
        return max(abs(value) * eps_compliance, floor_compliance)


def numeric_jacobian_full(q, twists, corr_mats, frames, stiff_c, xi_cumulative,
                           accel_data_k, selected_indices, task_dim=TASK_DIM):
    T0, joint_frames0 = fkine_gpoe_bernoulli(q, twists, corr_mats, frames, stiff_c)
    p0, R0 = T0[:3, 3], T0[:3, :3]

    accel_links_k = [li for li in ACCEL_LINK_INDICES if li in accel_data_k]
    n_acc_rows = 3 * len(accel_links_k)
    n_sel = len(selected_indices)

    J_ee  = np.zeros((task_dim, n_sel))
    J_acc = np.zeros((n_acc_rows, n_sel))

    g_nom = {li: joint_frames0[li][:3, :3].T @ G_WORLD for li in accel_links_k}

    def _fill_columns(col_local, Tp, jfp, delta_use):
        pos_diff = (Tp[:3, 3] - p0) / delta_use
        if task_dim == 3:
            J_ee[:, col_local] = pos_diff
        else:
            R_err = Tp[:3, :3] @ R0.T
            J_ee[:3, col_local] = pos_diff
            J_ee[3:, col_local] = rotation_matrix_to_rotvec(R_err) / delta_use
        for row, li in enumerate(accel_links_k):
            g_p = jfp[li][:3, :3].T @ G_WORLD
            J_acc[3*row:3*row+3, col_local] = (g_p - g_nom[li]) / delta_use / G_NORM

    for col_local, col_global in enumerate(selected_indices):
        i, k = divmod(int(col_global), BLOCK)

        if k < 6:
            delta_use = _step_for_bernoulli_param(k, xi_cumulative[col_global])
            dx = np.zeros(6); dx[k] = delta_use
            corr_pert = list(corr_mats)
            corr_pert[i] = corr_mats[i] @ se3_exp(dx[3:], dx[:3])
            Tp, jfp = fkine_gpoe_bernoulli(q, twists, corr_pert, frames, stiff_c)
        else:
            kk = k - 6
            delta_use = _step_for_bernoulli_param(k, stiff_c[i][kk])
            stiff_pert = stiff_c.copy()
            stiff_pert[i] = stiff_pert[i].copy()
            if i in CYLINDRICAL_LINKS and kk in (2, 3):
                stiff_pert[i][2] += delta_use
                stiff_pert[i][3] += delta_use
            else:
                stiff_pert[i][kk] += delta_use
            Tp, jfp = fkine_gpoe_bernoulli(q, twists, corr_mats, frames, stiff_pert)

        _fill_columns(col_local, Tp, jfp, delta_use)

    return J_ee, J_acc, accel_links_k


def build_full_jacobian(q_list, twists, frames, corr_mats, accel_data, stiff_c,
                         xi_cumulative, selected_indices):
    J_blocks = []
    for k, q in enumerate(q_list):
        accel_data_k = (accel_data[k]
                         if (USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data))
                         else {})
        J_ee, J_acc, _ = numeric_jacobian_full(
            q, twists, corr_mats, frames, stiff_c, xi_cumulative, accel_data_k, selected_indices)
        J_blocks.append(J_ee)
        if J_acc.shape[0] > 0:
            J_blocks.append(J_acc)
    return np.vstack(J_blocks)   

def skew(w):
    return np.array([
        [0,    -w[2],  w[1]],
        [w[2],  0,    -w[0]],
        [-w[1], w[0],  0   ],
    ])

def se3_exp(w, v):
    """
    Esponenziale in forma chiusa di un elemento se(3):
        hat = [[skew(w), v],
               [  0   ,  0]]
    Equivalente a scipy.linalg.expm(hat) ma analitico (niente decomposizione
    numerica), quindi molto più veloce. Valido per qualunque w (anche w=0,
    caso prismatico) e qualunque v.
    """
    theta = np.linalg.norm(w)
    T = np.eye(4)

    if theta < 1e-9:
        # w ~ 0: nessuna rotazione, solo traslazione (es. giunto prismatico)
        T[:3, 3] = v
        return T

    w_hat = skew(w)
    w_hat2 = w_hat @ w_hat

    if theta < 1e-4:
        # serie di Taylor per evitare cancellazione numerica quando theta è
        # piccolo ma non zero (es. piccole perturbazioni)
        A = 1.0 - theta**2 / 6.0
        B = 0.5 - theta**2 / 24.0
        C = 1.0/6.0 - theta**2 / 120.0
    else:
        A = np.sin(theta) / theta
        B = (1 - np.cos(theta)) / theta**2
        C = (theta - np.sin(theta)) / theta**3

    R = np.eye(3) + A * w_hat + B * w_hat2
    V = np.eye(3) + B * w_hat + C * w_hat2

    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def twist_to_se3(xi):
    v, w = xi[:3], xi[3:]
    M = np.zeros((4, 4))
    M[:3, :3] = skew(w)
    M[:3, 3]  = v
    return M

COMPLIANCE_MIN = 1e-12   # coerente col floor_compliance (era 1e13 per errore di segno)

def apply_full_correction(corr_mats, stiff_c, xi_vec, selected_indices=None):
    """
    selected_indices: indici GLOBALI (0..n_params_total-1) dei parametri
    effettivamente ottimizzati in questa iterazione. Se forniti, il floor
    COMPLIANCE_MIN (e qualunque modifica) viene applicato SOLO alle
    componenti di compliance il cui indice globale e' in selected_indices;
    le compliance "bloccate" restano identiche al valore precedente,
    invece di essere comunque riscritte dal clip.
    Se None (compatibilita' con chiamate esistenti), il comportamento e'
    quello di prima: tutte le componenti vengono clippate.
    """
    n = len(corr_mats)
    corr_out = []
    stiff_c_out = stiff_c.copy()

    if selected_indices is not None:
        selected_set = set(int(k) for k in selected_indices)

    for i in range(n):
        dx = xi_vec[BLOCK*i : BLOCK*i + BLOCK]
        dx_twist = dx[:6]
        dc = dx[6:10]

        if selected_indices is None:
            stiff_c_out[i] = np.maximum(stiff_c_out[i] + dc, COMPLIANCE_MIN)   # <-- clip
        else:
            updated = stiff_c_out[i] + dc
            clipped = np.maximum(updated, COMPLIANCE_MIN)
            for k in range(4):
                global_idx = BLOCK*i + 6 + k
                if global_idx in selected_set:
                    stiff_c_out[i][k] = clipped[k]

            # Vincolo sezione circolare: EItrans2 segue sempre EItrans1
            if i in CYLINDRICAL_LINKS:
                stiff_c_out[i][3] = stiff_c_out[i][2]

        if np.allclose(dx_twist, 0.0):
            corr_out.append(corr_mats[i].copy())
        else:
            
            corr_out.append(corr_mats[i] @ se3_exp(dx_twist[3:], dx_twist[:3]))

    return corr_out, stiff_c_out





def accel_residual1(joint_frames, link_idx, a_meas):
    T_mid = joint_frames[link_idx]
    R_mid = T_mid[:3, :3]
    g_pred = R_mid.T @ G_WORLD
    g_pred_norm = g_pred / (np.linalg.norm(g_pred) + 1e-12)
    a_meas_norm = a_meas / (np.linalg.norm(a_meas) + 1e-12)
    return a_meas_norm - g_pred_norm

G_NORM = np.linalg.norm(G_WORLD)

def accel_residual(joint_frames, link_idx, a_meas):
  # costante, es. 9.81
    T_mid = joint_frames[link_idx]
    R_mid = T_mid[:3, :3]
    g_pred = R_mid.T @ G_WORLD          # niente normalizzazione per-vettore
    return (a_meas - g_pred) / G_NORM   # scaling fisso, non "self-referenziale"

# =============================================================================
# Build residual vector for one pose  (TASK_DIM-aware)
# =============================================================================

def pose_residual(T_pred, T_meas):
    # Ritorna l'errore cinematica puro: XYZ in metri, assi di rotazione in radianti
    pos_err = T_meas[:3, 3] - T_pred[:3, 3]
    if TASK_DIM == 3:
        return pos_err
    rot_err = rotation_matrix_to_rotvec(T_meas[:3, :3] @ T_pred[:3, :3].T)
    return np.hstack([pos_err, rot_err])

def build_full_residual(q_list, measured_poses, twists, corr_mats, frames, accel_data, stiff_c):
    residuals = []
    for k, (q, T_meas) in enumerate(zip(q_list, measured_poses)):
        T_pred, joint_frames =  fkine_gpoe_bernoulli(q, twists, corr_mats, frames, stiff_c)

        residuals.append(pose_residual(T_pred, T_meas))

        if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
            for link_idx in ACCEL_LINK_INDICES:
                if link_idx in accel_data[k]:
                    r_acc = accel_residual(joint_frames, link_idx, accel_data[k][link_idx])
                    residuals.append(r_acc)
    return np.hstack(residuals)


# =============================================================================
# Plot identifiability
# =============================================================================

def plot_identifiability_twist(magnitudes, variances, title_suffix=""):
    n_params = len(magnitudes)
    indices  = np.arange(n_params)
    plt.figure(figsize=(16, 6))
    plt.subplot(1, 2, 1)
    plt.bar(indices, magnitudes, color='steelblue')
    if n_params == n_params_total:
        plt.xticks(indices, param_labels, rotation=90)
    plt.title(f"Magnitude of Twist Parameters {title_suffix}"); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.bar(indices, variances, color='darkorange')
    if n_params == n_params_total:
        plt.xticks(indices, param_labels, rotation=90)
    plt.title(f"Variance of Twist Parameters {title_suffix}"); plt.grid(True)
    plt.tight_layout(); plt.show()

# =============================================================================
# DH / MDH transforms
# =============================================================================

def mdh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    T = np.zeros((4, 4))
    T[0,0], T[0,1], T[0,3] = ct, -st, a
    T[1,0], T[1,1], T[1,2], T[1,3] = st*ca, ct*ca, -sa, -d*sa
    T[2,0], T[2,1], T[2,2], T[2,3] = st*sa, ct*sa,  ca,  d*ca
    T[3,3] = 1.0
    return T

def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,      sa,     ca,    d],
        [0,       0,      0,    1]
    ])

# =============================================================================
# DH / MDH half-transforms (decomposizione corretta)
# =============================================================================

def dh_half1(a, alpha, d, theta):
    """
    Prima metà DH: Rz(theta) + Tx(a/2) + Tz(d/2)
    Ordine DH: Rz(theta) -> Tx(a) -> Rx(alpha) -> Tz(d)
    La prima metà porta solo la rotazione di giunto e metà delle traslazioni,
    SENZA applicare alpha (che va nella seconda metà).
    """
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0.0, a/2*ct],
        [st,  ct, 0.0, a/2*st],
        [0.0, 0.0, 1.0, d/2  ],
        [0.0, 0.0, 0.0, 1.0  ]
    ])

def dh_half2(a, alpha, d, theta):
    """
    Seconda metà DH: Tx(a/2) + Rx(alpha) + Tz(d/2)
    Completa il link con twist alpha e seconda metà delle traslazioni.
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [1.0, 0.0,  0.0, a/2],
        [0.0,  ca,  -sa, 0.0],
        [0.0,  sa,   ca, d/2],
        [0.0, 0.0,  0.0, 1.0]
    ])

def mdh_half1(a, alpha, d, theta):
    """
    Prima metà MDH: Rx(alpha) + Tx(a/2) + Tz(d/2)
    Ordine MDH: Rx(alpha) -> Tx(a) -> Rz(theta) -> Tz(d)
    La prima metà porta alpha e metà traslazioni, SENZA theta.
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [1.0, 0.0,  0.0, a/2],
        [0.0,  ca,  -sa, 0.0],
        [0.0,  sa,   ca, d/2],
        [0.0, 0.0,  0.0, 1.0]
    ])

def mdh_half2(a, alpha, d, theta):
    """
    Seconda metà MDH: Tx(a/2) + Rz(theta) + Tz(d/2)
    Completa il link con rotazione di giunto e seconda metà traslazioni.
    """
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ ct, -st, 0.0, a/2],
        [ st,  ct, 0.0, 0.0],
        [0.0, 0.0, 1.0, d/2],
        [0.0, 0.0, 0.0, 1.0]
    ])


# =============================================================================
# BERNOULLI VETTORIALE — funzioni identiche a simulated_poses_flex.py
# (necessario per coerenza fisica fra modello di generazione dati e modello
#  usato in calibrazione: stessa formula, stesso uso di n_tip come M0).
# =============================================================================

def _perp(v, axis):
    """Componente di v perpendicolare ad axis (normalizzato). vperp = v - vparallelo"""
    axis = axis / (np.linalg.norm(axis) + 1e-15)
    return v - np.dot(v, axis) * axis


def _skew_sym_rotation(omega):
    """Rotazione linearizzata (piccoli angoli): R ≈ I + [omega]×."""
    wx, wy, wz = omega
    return np.array([
        [1.0,  -wz,   wy],
        [wz,   1.0,  -wx],
        [-wy,   wx,  1.0]
    ])


def transform_from_delta_theta(delta, theta):
    T = np.eye(4)
    T[:3, 3] = delta
    T[:3, :3] = Rot.from_rotvec(theta).as_matrix()
    return T



def build_K_tip_direct(EA, GJ, EI_trans1, EI_trans2, L, beam_axis='1'):
    if L <= 1e-6:
        return None

    K = np.zeros((6, 6))
    axis = beam_axis.strip().lower()[-1]
    sign = 1.0 if '-' in beam_axis else -1.0

    if axis == '1':  # Asse longitudinale X (0)
        K[0, 0], K[3, 3] = EA / L, GJ / L

        # Piano XY: traslazione Y (1), rotazione Z (5)
        K[1, 1], K[5, 5] = (12 * EI_trans1) / (L**3), (4 * EI_trans1) / L
        K[1, 5] = K[5, 1] = sign * (6 * EI_trans1) / (L**2)   # era: +sign

        # Piano XZ: traslazione Z (2), rotazione Y (4)
        K[2, 2], K[4, 4] = (12 * EI_trans2) / (L**3), (4 * EI_trans2) / L
        K[2, 4] = K[4, 2] = -sign * (6 * EI_trans2) / (L**2)    # era: -sign

    elif axis == '2':  # Asse longitudinale Y (1)
        K[1, 1], K[4, 4] = EA / L, GJ / L

        # Piano YZ: traslazione Z (2), rotazione X (3)
        K[2, 2], K[3, 3] = (12 * EI_trans1) / (L**3), (4 * EI_trans1) / L
        K[2, 3] = K[3, 2] = sign * (6 * EI_trans1) / (L**2)   # era: +sign

        # Piano YX: traslazione X (0), rotazione Z (5)
        K[0, 0], K[5, 5] = (12 * EI_trans2) / (L**3), (4 * EI_trans2) / L
        K[0, 5] = K[5, 0] = -sign * (6 * EI_trans2) / (L**2)    # era: -sign

    elif axis == '3':  # Asse longitudinale Z (2)
        K[2, 2], K[5, 5] = EA / L, GJ / L

        # Piano ZX: traslazione X (0), rotazione Y (4)
        K[0, 0], K[4, 4] = (12 * EI_trans1) / (L**3), (4 * EI_trans1) / L
        K[0, 4] = K[4, 0] = sign * (6 * EI_trans1) / (L**2)   # era: +sign

        # Piano ZY: traslazione Y (1), rotazione X (3)
        K[1, 1], K[3, 3] = (12 * EI_trans2) / (L**3), (4 * EI_trans2) / L
        K[1, 3] = K[3, 1] = -sign * (6 * EI_trans2) / (L**2)    # era: -sign

    return K


def build_K_tip_direct_from_compliance(c_EA, c_GJ, c_EItrans1, c_EItrans2, L, beam_axis_str,
                                        eps=1e-12):
    """
    Converte le compliance dirette (c = 1/EA, 1/GJ, 1/EItrans1, 1/EItrans2)
    in rigidezze e costruisce K_link tramite build_K_tip_direct (identica
    a split.py). c -> 0 equivale a link infinitamente rigido (K -> inf),
    coerente con lo stato nominale c_link = 0 del vecchio modello Bernoulli.
    """
    EA       = 1.0 / max(c_EA,       eps)
    GJ       = 1.0 / max(c_GJ,       eps)
    EItrans1 = 1.0 / max(c_EItrans1, eps)
    EItrans2 = 1.0 / max(c_EItrans2, eps)
    return build_K_tip_direct(EA, GJ, EItrans1, EItrans2, L, beam_axis_str)



def _bending_pairs(beam_axis_str):
    """Ritorna le coppie (idx_trasl, idx_rot, quale_EI) per i due piani
    di flessione, nello stesso ordine/convenzione di build_K_tip_direct."""
    axis = beam_axis_str.strip().lower()[-1]
    if axis == '1':
        return [(1, 5, 'EItrans1'), (2, 4, 'EItrans2')]
    elif axis == '2':
        return [(2, 3, 'EItrans1'), (0, 5, 'EItrans2')]
    elif axis == '3':
        return [(0, 4, 'EItrans1'), (1, 3, 'EItrans2')]
    else:
        raise ValueError(f"Asse beam non riconosciuto: {beam_axis_str}")
    

# =============================================================================
# Forward kinematics with custom parameter vector
# =============================================================================
MAX_ITER_ELASTIC = 6
TOL_ELASTIC_POS = 1e-6
TOL_ELASTIC_RAD = 1e-6
DEBUG_ELASTIC_LOOP = False  # metti True per stampare errore ad ogni iterazione elastica
DEBUG_LINK_DEFLECTION = False # metti True per stampare forze/K/deflessione per ogni link (solo it=0)

def fkine_gpoe_bernoulli(q_raw, twists, corr_mats, frames, stiff_c,max_iter = MAX_ITER_ELASTIC, tol_pos = TOL_ELASTIC_POS,tol_rad = TOL_ELASTIC_RAD):
    n = config.n_joints
    q_eff = apply_joint_preprocessing(q_raw)
    
    T = None
    joint_frames = None
    prev_tip_pos = None
    prev_tip_R = None
    T_actual_override = None
    T_actual_current = None
    T_local_current = None
    converged = False
    error_pos = None
    error_or = None
    for iter in range(max(1,MAX_ITER_ELASTIC)):
        T = config.T_base.copy()
        forces, T_local, T_actual = compute_internal_forces(q_eff, twists, corr_mats, frames,T_actual_override=T_actual_current,T_local_override=T_local_current)
        joint_frames = {}
        T_actual_new = [frames[0].copy()]
        T_local_new = []
        for i in range(n):
            T_rigid = T_local[i]
            R_rigid = T_rigid[:3, :3]

            e_beam = E_BEAM[i]
            beam_idx = int(np.argmax(np.abs(e_beam)))
            sign_str = '-' if e_beam[beam_idx] < 0 else ''
            beam_axis_str = f"{sign_str}{_AXIS_NAMES[beam_idx]}"

            # --- Correzione SPLIT (target): sottrai il tratto reale dei source
            # dalla traslazione, lungo l'asse del beam (stesso criterio di split.py) ---
            split_sources = [src for src, tgt in LINK_SPLIT_MAP.items() if tgt == i]
            if split_sources:
                L_prev = sum(L_BEAM_REAL[src] for src in split_sources)
                t_in_next = R_rigid.T @ T_rigid[:3, 3]
                if abs(t_in_next[beam_idx]) > 1e-9:
                    t_in_next[beam_idx] -= np.sign(t_in_next[beam_idx]) * L_prev
                else:
                    #t_in_next[beam_idx] -= L_prev
                    t_in_next[beam_idx] -= np.sign(e_beam[beam_idx]) * L_prev
                T_rigid = T_rigid.copy()
                T_rigid[:3, 3] = R_rigid @ t_in_next   # rotazione invariata

            # --- Lunghezza fisica del beam (usa la T_rigid gia' eventualmente corretta) ---

            L_beam = L_BEAM_REAL[i]

            F_tip_vec  = forces[i]["f_tip"]
            F_grav_vec = forces[i]["f_grav"]
            M0_vec     = forces[i]["n_tip"]
            r_com_loc  = forces[i]["r_com"]

            # --- Cedevolezza di link (K_link matriciale, valutata a x = L_beam) ---
            T_elastic = np.eye(4)
            if L_beam > 1e-6:
                c_EA, c_GJ, c_EItrans1, c_EItrans2 = stiff_c[i]
                EA       = 1.0 / max(c_EA,       1e-12)
                GJ       = 1.0 / max(c_GJ,       1e-12)
                EItrans1 = 1.0 / max(c_EItrans1, 1e-12)
                EItrans2 = 1.0 / max(c_EItrans2, 1e-12)
                K_link = build_K_tip_direct(EA, GJ, EItrans1, EItrans2, L_beam, beam_axis_str)
                Diag = np.block([[T_actual[i][:3,:3], np.zeros((3,3))],
                                [np.zeros((3,3)), T_actual[i][:3,:3]]])
                K_link_temp = Diag.T @ K_link @ Diag             
                if K_link is not None:
                    try:
                        C_link = np.linalg.inv(K_link)
                    except np.linalg.LinAlgError:
                        C_link = np.linalg.pinv(K_link)

                    a_com = float(np.dot(R_COM_LOCAL_LINK[i], e_beam))
                    ratio = np.clip(abs(a_com) / L_beam, 0.0, 1.0)
                    '''
                    scale_flex = (ratio ** 2) * (1.5 - 0.5 * ratio)
                    scale_lin  = ratio
                    scale_rot  = ratio ** 2

                    f_grav_axial = np.dot(F_grav_vec, e_beam) * e_beam
                    f_grav_trans = F_grav_vec - f_grav_axial

                    f_tot_tip = F_tip_vec + (f_grav_trans * scale_flex) + (f_grav_axial * scale_lin)
                    n_tot_tip = M0_vec + (np.cross(r_com_loc, F_grav_vec) * scale_rot)

                    W_tip = np.concatenate([f_tot_tip, n_tot_tip])
                    disp = C_link @ W_tip
                    T_elastic = transform_from_delta_theta(disp[0:3], disp[3:6])'''
                    x          = ratio * L_beam

                    f_grav_axial = np.dot(F_grav_vec, e_beam) * e_beam
                    f_grav_trans = F_grav_vec - f_grav_axial

                    # Contributo assiale: resta disaccoppiato, nessuna correzione serve
                    f_tot_tip = F_tip_vec + f_grav_axial * ratio
                    n_tot_tip = M0_vec.copy()                    
                    EI_map = {'EItrans1': EItrans1, 'EItrans2': EItrans2}
                    for (t_idx, r_idx, ei_name) in _bending_pairs(beam_axis_str):
                        F = f_grav_trans[t_idx]
                        EI = EI_map[ei_name]
                        if abs(F) < 1e-12 or EI <= 0:
                            continue
                        K_sub = K_link[np.ix_([t_idx, r_idx], [t_idx, r_idx])]
                        off_diag_sign = np.sign(K_sub[0, 1])        
                        w_target     = F * x**2 * (3 * L_beam - x) / (6 * EI)
                        theta_target = -off_diag_sign*F * x**2 / (2 * EI)

                        
                        F_eq, M_eq = K_sub @ np.array([w_target, theta_target])

                        f_tot_tip[t_idx] += F_eq
                        n_tot_tip[r_idx-3] -= M_eq      

                    W_tip = np.concatenate([f_tot_tip, n_tot_tip])
                    disp_full = C_link @ W_tip       
                    T_elastic = transform_from_delta_theta(disp_full[0:3], disp_full[3:6])                                      
            # --- Cedevolezza concentrata al giunto (FEM nominale, invariata) ---
            T_joint_elastic = np.eye(4)
            if C_joints[i] is not None:
                R_curr = T[:3, :3]
                f6_world = np.concatenate([R_curr @ forces[i]["f_base"],
                                            R_curr @ forces[i]["n_base"]])
                x_world = C_joints[i] @ f6_world
                delta_j = R_curr.T @ x_world[:3]
                theta_j = R_curr.T @ x_world[3:]
                T_joint_elastic = transform_from_delta_theta(delta_j, theta_j)

            # --- Composizione: se SOURCE di split, inserisci T_split (tratto
            # fisico reale) tra la rotazione pura T_rigid e la deflessione ---
            if i in LINK_SPLIT_MAP and L_beam > 1e-6:
                e_beam = E_BEAM1[i]
                axis_local = e_beam / np.linalg.norm(e_beam)
                T_split = _pure_translation(axis_local * L_beam)
                T = T @ T_joint_elastic @ T_rigid @ T_split @ T_elastic
                T_local_new.append( T_joint_elastic @ T_rigid @ T_split @ T_elastic)
            else:
                T = T @ T_joint_elastic @ T_rigid @ T_elastic
                T_local_new.append( T_joint_elastic @ T_rigid @ T_elastic)

            T_actual_new.append(T.copy())
            if i == n - 1:
                        T = T @ T_TOOL_FOR_PAYLOAD
                       

            joint_frames[i] = T.copy()

        tip_pos = T[:3,3]
        tip_R = T[:3,:3]
        if prev_tip_pos is not None:
            error_pos = np.linalg.norm(tip_pos-prev_tip_pos)
            error_or = np.linalg.norm(rotation_matrix_to_rotvec(tip_R @ prev_tip_R.T))
            if DEBUG_ELASTIC_LOOP:
                print(f"    [elastic it={iter}] err_pos={error_pos:.6e}  err_or={error_or:.6e}")
            if error_pos < tol_pos and error_or <tol_rad:
                converged = True
                break
        prev_tip_pos = tip_pos.copy()
        prev_tip_R = tip_R
        T_actual_current =  T_actual_new
        T_local_current = T_local_new


           
    if converged == False:
        print(f"non ho raggiunto convergenza, errore: {error_pos}, {error_or}")
    return T, joint_frames


def compute_internal_forces(q, twists, corr_mats, frames,T_actual_override = None, T_local_override = None):
    n = config.n_joints
    T_local, T_actual_rigid = compute_rigid_frames(q, twists, corr_mats, frames)
    T_actual = T_actual_override if T_actual_override is not None else T_actual_rigid
    T_used = T_local_override if T_local_override is not None else T_local
    # --- Payload esterno appeso alla flangia utensile ---------------------
    if USE_PAYLOAD:
        R_n = T_actual[n][:3, :3]
        g_local_n = R_n.T @ G_WORLD
        f_payload = M_PAYLOAD * g_local_n

        r_payload_in_n = (T_TOOL_FOR_PAYLOAD[:3, :3] @ R_COM_PAYLOAD_TOOL
                           + T_TOOL_FOR_PAYLOAD[:3, 3])
        n_payload = np.cross(r_payload_in_n, f_payload)

        f_next, n_next = f_payload, n_payload
    else:
        f_next, n_next = np.zeros(3), np.zeros(3)

    forces_at_links = {}

    for i in reversed(range(n)):
        R_iw = T_actual[i + 1][:3, :3]
        g_local = R_iw.T @ G_WORLD

        if i < n - 1:
            # Rotazione di forza/momento dal frame i+1 al frame i
            R_next = T_used[i + 1][:3, :3]
            f_tip = R_next @ f_next
            n_tip_rotated = R_next @ n_next

            if T_local_override is None:
                r_local = L_BEAM_REAL[i + 1] * E_BEAM[i + 1]
                r_transport_world = R_next @ r_local
            else:
                r_transport_world = T_used[i+1][:3,3]

            n_tip = n_tip_rotated + np.cross(r_transport_world, f_tip)
        else:
            f_tip = np.zeros(3)
            n_tip = np.zeros(3)

        m_i   = MASSES[i]
        r_com = R_COM_LOCAL[i]   # gia' coerente: usata allo stesso modo di R_COM_LOCAL_LINK in split.py

        f_base = f_tip + m_i * g_local
        n_base = n_tip + np.cross(r_com, m_i * g_local)

        forces_at_links[i] = {
            "f_tip": f_tip, "n_tip": n_tip,
            "f_grav": m_i * g_local, "r_com": r_com,
            "f_base": f_base, "n_base": n_base,
            "g_local": g_local, "m_i": m_i,
            "wrench_joint": np.concatenate([f_base, n_base]),
        }

        f_next, n_next = f_base, n_base

    return forces_at_links, T_local, T_actual_rigid


#
# =============================================================================
# Rotation matrix -> rotation vector
# =============================================================================

def rotation_matrix_to_rotvec(R):
    eps = 1e-6
    trace = np.trace(R)
    cos_theta = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < eps:
        return np.array([0.5*(R[2,1]-R[1,2]),
                         0.5*(R[0,2]-R[2,0]),
                         0.5*(R[1,0]-R[0,1])])
    if np.abs(theta - np.pi) < eps:
        eigvals, eigvecs = np.linalg.eigh(R)
        idx = np.argmin(np.abs(eigvals - 1.0))
        axis = eigvecs[:, idx] / np.linalg.norm(eigvecs[:, idx])
        return axis * theta
    r_vec = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    return r_vec / (2.0 * np.sin(theta)) * theta

# =============================================================================
# Split flat parameter vector -> (a, alpha, d, theta_offset)
# =============================================================================
def split_params(b):
    n = config.n_joints
    return b[:n], b[n:2*n], b[2*n:3*n], b[3*n:4*n], b[4*n:5*n]

# =============================================================================
# Identifiability analysis (SVD)

# =============================================================================

def analyze_identifiability(J_scaled, col_norms, relative_threshold=1e-12):
    """
    Esegue la SVD sullo Jacobiano SCALATO per la stabilità numerica e il calcolo del rango,
    ma riporta le 'magnitudes' e 'variances' nello spazio UNSCALED (reale).
    """
    # 1. SVD sullo Jacobiano Scalato (corretto per condizionamento numerico)
    U, S, Vh = np.linalg.svd(J_scaled, full_matrices=False)
    V = Vh.T
    
    threshold = relative_threshold * S[0]
    r = np.sum(S > threshold)
    cond = S[0] / S[-1] if S[-1] > 1e-12 else np.inf
    
    # 2. Calcolo Magnitudo (Identificabilità dei parametri reali)
    # Nello spazio scalato: np.linalg.norm(S.reshape(1,-1) * V, axis=1)
    # Per portarlo nello spazio reale, dividiamo per la norma della colonna (moltiplichiamo per H^-1)
    magnitudes_scaled = np.linalg.norm(S.reshape(1,-1) * V, axis=1)
    magnitudes = magnitudes_scaled * col_norms  # Relativo all'impatto sul task reale
    
    # 3. Calcolo Varianza (Incertezza dei parametri reali)
    # Nello spazio scalato: np.linalg.norm(V / (S.reshape(1,-1) + 1e-12), axis=1)
    # Per portarlo nello spazio reale, moltiplichiamo per l'elemento di H (dividiamo per col_norms)
    variances_scaled = np.linalg.norm(V / (S.reshape(1,-1) + 1e-12), axis=1)
    variances = variances_scaled / (col_norms + 1e-12) # Incertezza fisica effettiva
    
    return magnitudes, variances, r, S, cond


# =============================================================================
# Correlazione "vera" dei parametri stimati (da matrice di covarianza)
# =============================================================================
def compute_estimation_correlation(J, reg=1e-10):
    """
    Calcola la matrice di correlazione tra i parametri STIMATI, a partire
    dalla covarianza della stima ai minimi quadrati Cov = pinv(J^T J).

    A differenza di np.corrcoef(J, rowvar=False) — che misura la
    correlazione PAIRWISE tra le colonne grezze dello Jacobiano — questa
    tiene conto di TUTTE le colonne simultaneamente durante l'inversione,
    quindi cattura anche l'aliasing distribuito su 3+ parametri (es. una
    combinazione lineare tra EItrans2 di piu' giunti che si compensano a
    vicenda), che una correlazione a coppie puo' non vedere.
    """
    JTJ = J.T @ J
    Cov = np.linalg.pinv(JTJ + reg * np.eye(JTJ.shape[0]))
    d = np.sqrt(np.clip(np.diag(Cov), 1e-30, None))
    Corr_est = Cov / np.outer(d, d)
    return Corr_est, Cov


def print_strong_estimation_correlations(Corr_est, labels, threshold=0.90):
    """Stampa le coppie con |corr_est| > threshold, stile identico al blocco esistente."""
    print(f"\n================ CORRELAZIONE STIMATA PARAMETRI (|corr_est| > {threshold}) ================")
    strong = np.where(np.abs(Corr_est) > threshold)
    found = False
    for i, j in zip(*strong):
        if i < j:
            print(f"  {labels[i]} ↔ {labels[j]} : corr_est = {Corr_est[i, j]:.2f}")
            found = True
    if not found:
        print("  Nessuna coppia sopra soglia (controlla comunque le direzioni deboli sotto).")


def print_near_null_directions(J, labels, rel_tol=1e-3, top_k=5):
    """
    Ispeziona i vettori singolari destri (V) associati a valori singolari
    piccoli: mostra QUALI parametri condividono la stessa direzione debole
    (quasi non identificabile) anche quando nessuna coppia supera 0.90
    di correlazione pairwise.
    """
    _, S, Vh = np.linalg.svd(J, full_matrices=False)
    tol = rel_tol * S[0]
    near_null = np.where(S < tol)[0]
    print(f"\n---- Direzioni quasi non-identificabili (S < {rel_tol:.0e} * S_max) ----")
    if len(near_null) == 0:
        print(f"  Nessuna direzione trovata con questa soglia (rel_tol={rel_tol}).")
        return
    for k in near_null:
        v = Vh[k]
        top = np.argsort(-np.abs(v))[:top_k]
        print(f"  Direzione debole (S={S[k]:.3e}, rel={S[k]/S[0]:.2e}):")
        for idx in top:
            print(f"      {labels[idx]:<18} peso = {v[idx]:+.3f}")


# =============================================================================
# Plot identifiability
# =============================================================================

def plot_identifiability(magnitudes, variances, title_suffix=""):
    n = config.n_joints
    n_params = len(magnitudes)
    indices = np.arange(n_params)
    
    # Nuovi label allineati al modello strutturale di Bernoulli
    param_labels_full = (
        [f"a{i+1}"     for i in range(n)] +
        [f"alpha{i+1}" for i in range(n)] +
        [f"d{i+1}"     for i in range(n)] +
        [f"theta{i+1}" for i in range(n)] +
        [f"c_link{i+1}"for i in range(n)]   # Coefficienti di flessione strutturale 1/EI
    )
    
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.bar(indices, magnitudes, color='steelblue')
    if n_params == len(param_labels_full):
        plt.xticks(indices, param_labels_full, rotation=45)
    plt.title(f"Magnitude of Parameters {title_suffix}"); plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.bar(indices, variances, color='darkorange')
    if n_params == len(param_labels_full):
        plt.xticks(indices, param_labels_full, rotation=45)
    plt.title(f"Variance of Parameters {title_suffix}"); plt.grid(True)
    plt.tight_layout(); plt.show()

# =============================================================================
# Euler angles -> rotation matrix
# =============================================================================

def euler_to_matrix(roll, pitch, yaw):
    cr, sr = np.cos(roll),  np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw),   np.sin(yaw)
    return np.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [-sp,    cp*sr,             cp*cr            ]
    ])

# =============================================================================
# Load identification joint angles
# =============================================================================


file_path = "optimized_joint_angles_80_1.csv"
# Controllo esistenza file
if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found: {file_path}")

# Carichiamo il CSV in modo flessibile
df_joints = pd.read_csv(file_path)

# Gestione ed eliminazione pulita di eventuali indici o colonne id residui
for col_to_drop in ["id", "ID", "Unnamed: 0"]:
    if col_to_drop in df_joints.columns:
        df_joints = df_joints.drop(columns=[col_to_drop])

print(f"✅ Loaded {len(df_joints)} identification configurations from '{file_path}'")

# Controllo di sicurezza sulle dimensioni geometriche (colonne rimaste == numero giunti)
if len(df_joints.columns) != config.n_joints:
    raise ValueError(
        f"❌ Errore Dimensioni! Il file CSV ha {len(df_joints.columns)} colonne dei giunti, "
        f"ma il robot ne richiede esattamente {config.n_joints}.\n"
        f"Colonne trovate: {list(df_joints.columns)}"
    )

# Estrazione sequenziale pura (Indipendente dai nomi esatti delle stringhe come q1_deg o q1_m)
raw_data = df_joints.to_numpy()

# Creazione della maschera booleana per i giunti rotazionali dal config
is_rotational = np.array([j_type == "R" for j_type in config.joint_type])

# Calcolo dei fattori di conversione (vettorizzato)
conversion_factors = np.where(is_rotational, np.pi / 180.0, 1.0)

# Moltiplicazione element-wise per riga (Broadcasting di NumPy)
joint_angles_array = raw_data * conversion_factors

# Ricostruiamo la lista originale per garantire retrocompatibilità totale con il resto dello script
joint_angles_list = [row for row in joint_angles_array]

print(f"✅ Joint angles array ready: {joint_angles_array.shape}")
# =============================================================================
# Load identification measured poses
# =============================================================================

pose_file = "synthetized_ident_poses_150.csv"
if not os.path.exists(pose_file):
    raise FileNotFoundError(f"File not found: {pose_file}")

df_poses = pd.read_csv(
    pose_file, sep=';',
    usecols=["Translation X (m)", "Translation Y (m)", "Translation Z (m)",
             "W_deg", "P_deg", "R_deg"]
)
measured_np = df_poses.to_numpy(dtype=float)
measured_np[:, 3:] = np.deg2rad(measured_np[:, 3:])
print(f"✅ Loaded {measured_np.shape[0]} measured poses from '{pose_file}'")

measured_poses = []
for pose in measured_np:
    x, y, z = pose[:3]
    R = euler_to_matrix(pose[3], pose[4], pose[5])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3]  = [x, y, z]
    measured_poses.append(T)
measured_poses = np.stack(measured_poses)
print(f"Loaded {measured_poses.shape[0]} measured poses as 4×4 matrices.")

# =============================================================================
#  — Load accelerometer data
# =============================================================================
# Expected CSV format:
#   pose_idx, link_idx, ax, ay, az
# One row per (pose, link) pair. Units: m/s²  (raw sensor output, quasi-static).
# -----------------------------------------------------------------------------

accel_data = None   # will remain None if USE_ACCELEROMETERS is False

if USE_ACCELEROMETERS:
    accel_file = "accelerometer_data.csv"
    if not os.path.exists(accel_file):
        print(f"⚠️  Accelerometer file '{accel_file}' not found — running WITHOUT accelerometer data.")
        USE_ACCELEROMETERS = False
    else:
        df_acc = pd.read_csv(accel_file)
        required_cols = {"pose_idx", "link_idx", "ax", "ay", "az", "dataset"}
        if not required_cols.issubset(df_acc.columns):
            raise ValueError(
                f"accelerometer_data.csv must have columns: {required_cols}\n"
                f"Found: {set(df_acc.columns)}"
            )

        # Tu usi validazione.csv / synthetic_tcp_poses_validation.csv come set di
        # IDENTIFICAZIONE -> prendi solo il blocco "val" da accelerometer_data.csv
        df_acc = df_acc[df_acc["dataset"] == "val"].reset_index(drop=True)   # <-- NUOVO

        n_poses = len(joint_angles_list)
        accel_data = [{} for _ in range(n_poses)]

        for _, row in df_acc.iterrows():
            pidx = int(row["pose_idx"])          # ora è già locale al blocco "val", 0-based
            lidx = int(row["link_idx"])
            if pidx < n_poses:
                accel_data[pidx][lidx] = np.array(
                    [row["ax"], row["ay"], row["az"]], dtype=float
                )

        total_readings = sum(len(d) for d in accel_data)
        print(f"✅ Loaded {total_readings} accelerometer readings from '{accel_file}' (dataset='val')")
       

joint_types = planar_hyrman1.joint_type
T_base      = planar_hyrman1.T_base
n_joints    = config.n_joints

corr_mats_nominal = [np.eye(4) for _ in range(n_joints)]
# stiff_c_nominal: (n_joints, 4) -> [c_EA, c_GJ, c_EItrans1, c_EItrans2] per link,
# compliance dirette (c = 1/K), si parte da zero (link nominalmente rigido).
stiff_c_nominal = np.column_stack([
    EA_LIST,
    GJ_LIST,
    EITRANS1_LIST,
    EITRANS2_LIST
])

twist_components = ["vx", "vy", "vz", "wx", "wy", "wz",
                     "c_EA", "c_GJ", "c_EItrans1", "c_EItrans2"]
param_labels = [
    f"j{i+1}_{comp}" for i in range(n_joints) for comp in twist_components
]
n_params_total = BLOCK * n_joints   # BLOCK = 10 (6 twist + 4 compliance)
all_cols = np.arange(n_params_total)

frames, M = compute_zero_pos(a_n, alpha_n, d_n, theta_offset)   # geometria nominale, q=0

twists    = [compute_twist(config.joint_type[i], frames[i][:3,:3], frames[i][:3,3])
             for i in range(config.n_joints)]

# =============================================================================
# Identification TOTAL Jacobian + identifiability analysis
# =============================================================================

print(f"\n[INFO] TASK_DIM          = {TASK_DIM}")
print(f"[INFO] JACOBIAN_MODE     = {JACOBIAN_MODE}")
print(f"[INFO] USE_ACCELEROMETERS= {USE_ACCELEROMETERS}")



# Generiamo il Jacobiano COMPLETO (EE + Accel) usando tutti i parametri disponibili
# 1. Generi il Jacobiano temporaneo (senza toccare le funzioni interne)
xi_cumulative_id = np.zeros(n_params_total)
J_identification_tmp = build_full_jacobian(
    joint_angles_list, twists, frames, corr_mats_nominal, accel_data,
    stiff_c_nominal, xi_cumulative_id, all_cols
)

# 2. --- POST-PROCESSING: Scaling delle Righe di Posizione ---
current_row = 0
J_identification_raw = J_identification_tmp.copy()

for k in range(len(joint_angles_list)):
    # 1. Dividiamo SOLO la posizione dell'End Effector (le prime 3 righe di questo passo) per il reach
    J_identification_tmp[current_row : current_row + 3, :] /= reach
    
    # Avanziamo oltre il blocco EE (se TASK_DIM=6, le tre righe di rotazione rimangono intatte)
    current_row += TASK_DIM
    
    # 2. Avanziamo oltre i blocchi degli accelerometri (ogni accelerometro occupa esattamente 3 righe)
    if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
        for link_idx in ACCEL_LINK_INDICES:
            if link_idx in accel_data[k]:
                # Dividiamo per 2 le 3 righe relative a questo accelerometro
                J_identification_tmp[current_row : current_row + 3, :] /= 2.0
                
                # Incrementiamo il puntatore delle righe
                current_row += 3

# 3. --- POST-PROCESSING: Scaling delle Colonne ---
# Ora che le righe sono bilanciate e adimensionali, facciamo lo scaling finale delle colonne
col_norms = np.linalg.norm(J_identification_raw, axis=0)
col_norms[col_norms == 0] = 1.0

H = np.diag(1.0 / col_norms)

J_identification = J_identification_tmp @ H




# =============================================================================
# 1. MASCHERAMENTO A MONTE: Isolamento dei soli blocchi di stiffness
# =============================================================================
stiffness_base_indices = []
for i in range(n_joints):
    base_idx = BLOCK * i
    stiffness_base_indices.extend([base_idx + 6, base_idx + 7, base_idx + 8, base_idx + 9])
    #stiffness_base_indices.extend([base_idx,base_idx + 1, base_idx + 2, base_idx + 3, base_idx + 4,base_idx + 5])
stiffness_base_indices = np.array(stiffness_base_indices, dtype=int)

# Link cilindrici: EItrans2 (base_idx+9) è vincolato a EItrans1 (base_idx+8),
# quindi non deve mai comparire come parametro libero indipendente.
cylindrical_eitrans2_indices = {BLOCK * i + 9 for i in CYLINDRICAL_LINKS}
stiffness_base_indices = np.array(
    [idx for idx in stiffness_base_indices if idx not in cylindrical_eitrans2_indices],
    dtype=int
)

# Estraiamo il giacobiano e le norme solo per la stiffness
J_stiffness_only = J_identification[:, stiffness_base_indices]
col_norms_stiff = col_norms[stiffness_base_indices]
magn_s, var_s, rank_s, S_s, cond_s = analyze_identifiability(J_stiffness_only, col_norms_stiff)

print("\n================ STIFFNESS-ONLY IDENTIFICATION ANALYSIS ================")
print(f"Condition number : {cond_s:.2e}")
print(f"Effective rank   : {rank_s}")

# Mostriamo il grafico iniziale limitato alla stiffness
plot_identifiability_twist(magn_s, var_s, title_suffix="(Stiffness Only)")



corr_matrix_svd = np.corrcoef(J_stiffness_only, rowvar=False)

plt.figure(figsize=(10, 8))
plt.imshow(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Correlation coefficient")
plt.xticks(np.arange(len(stiffness_base_indices)), stiffness_base_indices, rotation=90)
plt.yticks(np.arange(len(stiffness_base_indices)), stiffness_base_indices)
plt.title("Parameter Correlation Matrix (Stiffness SVD)")
plt.tight_layout()
plt.show()

print("\n================ STRONGLY CORRELATED PARAMETERS (|corr| > 0.90) ================")
strong_corr = np.where(np.abs(corr_matrix_svd) > 0.90)
for i, j in zip(*strong_corr):
    if i < j:
        print(f"  {stiffness_base_indices[i]} ↔ {stiffness_base_indices[j]} : corr = {corr_matrix_svd[i,j]:.2f}")

# --- Correlazione "vera" (da covarianza di stima) + direzioni deboli ---
_labels_stiff_only = [param_labels[i] for i in stiffness_base_indices]
Corr_est_s, Cov_est_s = compute_estimation_correlation(J_stiffness_only)
print_strong_estimation_correlations(Corr_est_s, _labels_stiff_only, threshold=0.90)
print_near_null_directions(J_stiffness_only, _labels_stiff_only, rel_tol=1e-3)

print("\n===== ANALISI J_REDUCED CORRENTE (Stiffness) =====")
print(f"Dimensioni ridotte : {J_stiffness_only.shape} | Condizionamento: {cond_s:.2e} | Rango: {rank_s}")

print("\nMappa dei parametri attualmente presenti nel sistema ridotto:")
print(f"{'Pos. Ridotta':<15}{'Indice Globale':<15}{'Nome Label':<15}{'Varianza Corrente':<20}")
print("-" * 65)
for pos_ridotta, idx_globale in enumerate(stiffness_base_indices):
    label = param_labels[idx_globale]
    varianza = var_s[pos_ridotta]
    alert = "⚠️ ALTA" if varianza > 10000 else "✅ OK"
    print(f"{pos_ridotta:<15}{idx_globale:<15}{label:<15}{varianza:<20.5f} {alert}")




# ============================================================
# 2. SELEZIONE INTERATTIVA DELLE SOGLIE (Sulla stiffness)
# ============================================================
print("\n---------------- THRESHOLD SELECTION (STIFFNESS) ----------------")
input_mag = input("Inserisci la soglia per MAGNITUDE [Default: 0.1]: ").strip()
threshold_mag = float(input_mag) if input_mag else 0.1

input_var = input("Inserisci la soglia per VARIANCE  [Default: 10000]: ").strip()
threshold_var = float(input_var) if input_var else 10000.0

print(f"\n➔ Applicando le soglie sui parametri di stiffness: Magnitude > {threshold_mag} & Variance < {threshold_var}")

# Filtraggio basato su magnitudini e varianze dei soli parametri di stiffness
selected_mask = (magn_s > threshold_mag) & (var_s < threshold_var)
selected_indices = stiffness_base_indices[selected_mask]

print(f"➔ Parametri di stiffness selezionati da soglia: {len(selected_indices)} su {len(stiffness_base_indices)}")

# ============================================================
# 3. INCLUSIONE MANUALE MULTIPLA (Tra quelli di stiffness)
# ============================================================
print("\n---------------- MANUAL PARAMETERS INCLUSION ----------------")
print("Inserisci gli indici globali dei parametri di stiffness da includere forzatamente.")
print("Puoi inserire numeri singoli o separati da virgola (es: 6, 16, 26).")
input_indices = input("Indici [Premi INVIO per non aggiungere nulla]: ").strip()

indices_to_add = []
if input_indices:
    for item in input_indices.split(","):
        item = item.strip()
        if item:
            try:
                indices_to_add.append(int(item))
            except ValueError:
                print(f"⚠️ '{item}' non è un numero valido e verrà ignorato.")

indices_to_add = list(set(indices_to_add))
nuovi_aggiunti = []
for idx in indices_to_add:
    # Permettiamo l'aggiunta solo se fa parte del gruppo stiffness consentito
    if idx not in selected_indices and idx in stiffness_base_indices:
        selected_indices = np.append(selected_indices, idx)
        nuovi_aggiunti.append(idx)

if nuovi_aggiunti:
    selected_indices = np.sort(selected_indices)
    print(f"✅ Indici aggiunti manualmente: {nuovi_aggiunti}")
else:
    print("ℹ️ Nessun nuovo indice aggiunto.")

# Calcolo indici non selezionati (ristretto all'universo della stiffness)
selected_indices_set = set(selected_indices)
unselected_indices = sorted(list(set(stiffness_base_indices) - selected_indices_set))

selected_labels = [param_labels[i] for i in selected_indices]

print("\nSelected stiffness indices:", selected_indices)
print("Selected labels           :", selected_labels)
print("Not selected indices      :", unselected_indices)

# =============================================================================
# 4. MATRICE DI CORRELAZIONE (Sulla stiffness selezionata)
# =============================================================================
J_reduced = J_identification[:, selected_indices]
corr_matrix_svd = np.corrcoef(J_reduced, rowvar=False)

plt.figure(figsize=(10, 8))
plt.imshow(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Correlation coefficient")
plt.xticks(np.arange(len(selected_labels)), selected_labels, rotation=90)
plt.yticks(np.arange(len(selected_labels)), selected_labels)
plt.title("Parameter Correlation Matrix (Stiffness SVD)")
plt.tight_layout()
plt.show()

print("\n================ STRONGLY CORRELATED PARAMETERS (|corr| > 0.90) ================")
strong_corr = np.where(np.abs(corr_matrix_svd) > 0.90)
for i, j in zip(*strong_corr):
    if i < j:
        print(f"  {selected_labels[i]} ↔ {selected_labels[j]} : corr = {corr_matrix_svd[i,j]:.2f}")

# --- Correlazione "vera" (da covarianza di stima) + direzioni deboli ---
Corr_est, Cov_est = compute_estimation_correlation(J_reduced)
print_strong_estimation_correlations(Corr_est, selected_labels, threshold=0.90)
print_near_null_directions(J_reduced, selected_labels, rel_tol=1e-3)

plt.figure(figsize=(10, 8))
plt.imshow(Corr_est, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Estimated parameter correlation")
plt.xticks(np.arange(len(selected_labels)), selected_labels, rotation=90)
plt.yticks(np.arange(len(selected_labels)), selected_labels)
plt.title("True Estimation Correlation Matrix (pinv(J^T J))")
plt.tight_layout()
plt.show()

# =============================================================================
# 5. PRIMO CALCOLO DEL SISTEMA RIDOTTO (Tabella Varianze e Alert)
# =============================================================================
col_norms_reduced = col_norms[selected_indices]
magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced, col_norms_reduced)

print("\n===== ANALISI J_REDUCED CORRENTE (Stiffness) =====")
print(f"Dimensioni ridotte : {J_reduced.shape} | Condizionamento: {cond_r:.2e} | Rango: {rank_r}")

print("\nMappa dei parametri attualmente presenti nel sistema ridotto:")
print(f"{'Pos. Ridotta':<15}{'Indice Globale':<15}{'Nome Label':<15}{'Varianza Corrente':<20}")
print("-" * 65)
for pos_ridotta, idx_globale in enumerate(selected_indices):
    label = param_labels[idx_globale]
    varianza = var_r[pos_ridotta]
    alert = "⚠️ ALTA" if varianza > threshold_var else "✅ OK"
    print(f"{pos_ridotta:<15}{idx_globale:<15}{label:<15}{varianza:<20.5f} {alert}")

try:
    plot_identifiability_twist(magn_r, var_r, selected_indices=selected_indices)
except TypeError:
    plot_identifiability_twist(magn_r, var_r, title_suffix="(Stiffness Reduced)")
    
# =============================================================================
# 6. ULTERIORE RIMOZIONE MIRATA E ANALISI FINALE (Invariata nella forma)
# =============================================================================
# [Da qui in poi puoi mantenere la tua logica di pulizia finale con 'r' o indici globali]

'''
magnitudes, variances, rank, S, cond_num = analyze_identifiability(J_identification, col_norms)

print("\n================ IDENTIFICATION JACOBIAN (EE + ACCEL) ================")
print(f"Condition number: {cond_num:.2e}")
print(f"Effective rank  : {rank}")

# Mostriamo prima il grafico così l'utente può valutare visivamente le soglie
plot_identifiability_twist(magnitudes, variances)

# ============================================================
# SELEZIONE INTERATTIVA DELLE SOGLIE
# ============================================================
print("\n---------------- THRESHOLD SELECTION ----------------")
# Richiesta soglia per Magnitude
input_mag = input("Inserisci la soglia per MAGNITUDE [Default: 0.1]: ").strip()
threshold_mag = float(input_mag) if input_mag else 0.1

# Richiesta soglia per Varianza
input_var = input("Inserisci la soglia per VARIANCE  [Default: 10000]: ").strip()
threshold_var = float(input_var) if input_var else 10000.0

print(f"\n➔ Applicando le soglie: Magnitude > {threshold_mag} & Variance < {threshold_var}")

# Applicazione delle maschere con i valori inseriti
selected_mask    = (magnitudes > threshold_mag) & (variances < threshold_var)
selected_indices = np.where(selected_mask)[0]

print(f"➔ Parametri selezionati da soglia: {len(selected_indices)} su {len(magnitudes)}")

# ============================================================
# INCLUSIONE MANUALE MULTIPLA PARAMETRI
# ============================================================
print("\n---------------- MANUAL PARAMETERS INCLUSION ----------------")
print("Inserisci gli indici dei parametri da includere forzatamente.")
print("Puoi inserire numeri singoli o separati da virgola (es: 14, 15, 22).")
input_indices = input("Indici [Premi INVIO per non aggiungere nulla]: ").strip()

indices_to_add = []
if input_indices:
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
    if idx not in selected_indices and idx in all_cols:
        selected_indices = np.append(selected_indices, idx)
        nuovi_aggiunti.append(idx)

# Ordiniamo l'array finale se c'è stata almeno un'aggiunta
if nuovi_aggiunti:
    selected_indices = np.sort(selected_indices)
    print(f"✅ Indici aggiunti manualmente: {nuovi_aggiunti}")
else:
    print("ℹ️ Nessun nuovo indice aggiunto (tutti quelli inseriti erano già presenti o fuori range).")

# Calcolo indici non selezionati per completezza
all_indices_set      = set(all_cols)
selected_indices_set = set(selected_indices)
unselected_indices   = sorted(list(all_indices_set - selected_indices_set))


selected_labels = [param_labels[i] for i in selected_indices]

print("\nSelected parameters indices:", selected_indices)
print("Selected labels            :", selected_labels)
print("Not selected indices       :", unselected_indices)

# =============================================================================
# Parameter correlation matrix
# =============================================================================
corr_matrix_svd = np.corrcoef(J_identification, rowvar=False)

plt.figure(figsize=(10, 8))
plt.imshow(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Correlation coefficient")
plt.xticks(np.arange(len(param_labels)), param_labels, rotation=90)
plt.yticks(np.arange(len(param_labels)), param_labels)
plt.title("Parameter Correlation Matrix from SVD")
plt.tight_layout()
plt.show()

print("\n================ STRONGLY CORRELATED PARAMETERS (|corr| > 0.90) ================")
strong_corr = np.where(np.abs(corr_matrix_svd) > 0.90)
for i, j in zip(*strong_corr):
    if i < j:
        print(f"  {param_labels[i]} ↔ {param_labels[j]} : corr = {corr_matrix_svd[i,j]:.2f}")

# --- Correlazione "vera" (da covarianza di stima) + direzioni deboli ---
Corr_est_full, Cov_est_full = compute_estimation_correlation(J_identification)
print_strong_estimation_correlations(Corr_est_full, param_labels, threshold=0.90)
print_near_null_directions(J_identification, param_labels, rel_tol=1e-3)

# =============================================================================
# PRIMO CALCOLO DEL SISTEMA RIDOTTO (Per vedere le varianze alte)
# =============================================================================
J_reduced = J_identification[:, selected_indices]
col_norms_reduced = col_norms[selected_indices]
magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced, col_norms_reduced)

print("\n===== ANALISI J_REDUCED CORRENTE (Prima della pulizia) =====")
print(f"Dimensioni ridotte : {J_reduced.shape} | Condizionamento: {cond_r:.2e} | Rango: {rank_r}")

# Stampiamo una mappa chiarissima per l'utente
print("\nMappa dei parametri attualmente presenti nel sistema ridotto:")
print(f"{'Pos. Ridotta':<15}{'Indice Globale':<15}{'Nome Label':<15}{'Varianza Corrente':<20}")
print("-" * 65)
for pos_ridotta, idx_globale in enumerate(selected_indices):
    label = param_labels[idx_globale]
    varianza = var_r[pos_ridotta]
    # Mettiamo un alert visivo se la varianza è critica (es. > threshold_var)
    alert = "⚠️ ALTA" if varianza > threshold_var else "✅ OK"
    print(f"{pos_ridotta:<15}{idx_globale:<15}{label:<15}{varianza:<20.5f} {alert}")

# Mostriamo il plot ridotto così vedi visivamente quali colonne hanno la varianza alta
try:
    plot_identifiability_twist(magn_r, var_r, selected_indices=selected_indices)
except TypeError:
    plot_identifiability_twist(magn_r, var_r, title_suffix="(Reduced)")
'''

'''
# =============================================================================
# SECONDA RIMOZIONE MIRATA (Per abbattere le varianze alte)
# =============================================================================
print("\n---------------- ULTERIORE ELIMINAZIONE PARAMETRI CRITICI ----------------")
print("Puoi inserire gli INDICI GLOBALI (es. 14) oppure le POSIZIONI RIDOTTE precedute da 'r' (es. r2).")
input_clean = input("Inserisci cosa rimuovere (separati da virgola) [INVIO per mantenere tutto]: ").strip()

indices_to_remove = []
if input_clean:
    for item in input_clean.split(","):
        item = item.strip()
        if not item:
            continue
        
        if item.lower().startswith('r'):
            # L'utente ha inserito la posizione ridotta (es: r2)
            try:
                pos_r = int(item[1:])
                if 0 <= pos_r < len(selected_indices):
                    idx_g = selected_indices[pos_r]
                    indices_to_remove.append(idx_g)
                else:
                    print(f"⚠️ Posizione ridotta '{item}' fuori range.")
            except ValueError:
                print(f"⚠️ Formato non valido per '{item}'.")
        else:
            # L'utente ha inserito l'indice globale (es: 14)
            try:
                idx_g = int(item)
                indices_to_remove.append(idx_g)
            except ValueError:
                print(f"⚠️ '{item}' non riconosciuto.")

# Applichiamo la rimozione definitiva
if indices_to_remove:
    rimossi_effettivi = [idx for idx in indices_to_remove if idx in selected_indices]
    selected_indices = np.array([idx for idx in selected_indices if idx not in rimossi_effettivi])
    selected_indices = np.sort(selected_indices)
    print(f"❌ Rimossi dal sistema: {[param_labels[i] for i in rimossi_effettivi]} (Indici globali: {rimossi_effettivi})")
else:
    print("ℹ️ Nessuna rimozione ulteriore effettuata.")

# =============================================================================
# ANALISI FINALE POST-PULIZIA
# =============================================================================
J_reduced = J_identification[:, selected_indices]
col_norms_reduced = col_norms[selected_indices]
magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced, col_norms_reduced)

selected_labels = [param_labels[i] for i in selected_indices]
unselected_indices = sorted(list(set(all_cols) - set(selected_indices)))

print("\n===== VALUTAZIONE FINALE DEL SISTEMA DEPURATO =====")
print(f"Matrice Finale Shape : {J_reduced.shape}")
print(f"Numero di Condizionamento Finale: {cond_r:.2e}")
print(f"Rango Finale         : {rank_r}")
print("Indici finali selezionati:", selected_indices)
print("Parametri finali selezionati:", selected_labels)

# Nota: se plot_identifiability_twist accetta l'argomento per tracciare gli indici selezionati 
# come nel secondo script, puoi passarglielo, altrimenti usa la chiamata standard.
try:
    plot_identifiability_twist(magn_r, var_r, selected_indices=selected_indices)
except TypeError:
    plot_identifiability_twist(magn_r, var_r, title_suffix="(Reduced)")

'''
Resta = True
while Resta:

    corr_matrix_svd = np.corrcoef(J_reduced, rowvar=False)

    plt.figure(figsize=(10, 8))
    plt.imshow(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(label="Correlation coefficient")
    plt.xticks(np.arange(len(selected_labels)), selected_labels, rotation=90)
    plt.yticks(np.arange(len(selected_labels)), selected_labels)
    plt.title("Parameter Correlation Matrix (Stiffness SVD)")
    plt.tight_layout()
    plt.show()

    print("\n================ STRONGLY CORRELATED PARAMETERS (|corr| > 0.90) ================")
    strong_corr = np.where(np.abs(corr_matrix_svd) > 0.90)
    for i, j in zip(*strong_corr):
        if i < j:
            print(f"  {selected_labels[i]} ↔ {selected_labels[j]} : corr = {corr_matrix_svd[i,j]:.2f}")

    # --- Correlazione "vera" (da covarianza di stima) + direzioni deboli ---
    Corr_est, Cov_est = compute_estimation_correlation(J_reduced)
    print_strong_estimation_correlations(Corr_est, selected_labels, threshold=0.90)
    print_near_null_directions(J_reduced, selected_labels, rel_tol=1e-3)

    plt.figure(figsize=(10, 8))
    plt.imshow(Corr_est, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(label="Estimated parameter correlation")
    plt.xticks(np.arange(len(selected_labels)), selected_labels, rotation=90)
    plt.yticks(np.arange(len(selected_labels)), selected_labels)
    plt.title("True Estimation Correlation Matrix (pinv(J^T J))")
    plt.tight_layout()
    plt.show()

    # =============================================================================
    # 5. PRIMO CALCOLO DEL SISTEMA RIDOTTO (Tabella Varianze e Alert)
    # =============================================================================
    col_norms_reduced = col_norms[selected_indices]
    magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced, col_norms_reduced)

    print("\n===== ANALISI J_REDUCED CORRENTE (Stiffness) =====")
    print(f"Dimensioni ridotte : {J_reduced.shape} | Condizionamento: {cond_r:.2e} | Rango: {rank_r}")

    print("\nMappa dei parametri attualmente presenti nel sistema ridotto:")
    print(f"{'Pos. Ridotta':<15}{'Indice Globale':<15}{'Nome Label':<15}{'Varianza Corrente':<20}")
    print("-" * 65)
    for pos_ridotta, idx_globale in enumerate(selected_indices):
        label = param_labels[idx_globale]
        varianza = var_r[pos_ridotta]
        alert = "⚠️ ALTA" if varianza > threshold_var else "✅ OK"
        print(f"{pos_ridotta:<15}{idx_globale:<15}{label:<15}{varianza:<20.5f} {alert}")


    print("\n---------------- ULTERIORE ELIMINAZIONE PARAMETRI CRITICI ----------------")
    print("Puoi inserire gli INDICI GLOBALI (es. 14) oppure le POSIZIONI RIDOTTE precedute da 'r' (es. r2).")
    input_clean = input("Inserisci cosa rimuovere (separati da virgola) [INVIO per mantenere tutto]: ").strip()

    indices_to_remove = []
    if input_clean:
        for item in input_clean.split(","):
            item = item.strip()
            if not item:
                continue
            
            if item.lower().startswith('r'):
                # L'utente ha inserito la posizione ridotta (es: r2)
                try:
                    pos_r = int(item[1:])
                    if 0 <= pos_r < len(selected_indices):
                        idx_g = selected_indices[pos_r]
                        indices_to_remove.append(idx_g)
                    else:
                        print(f"⚠️ Posizione ridotta '{item}' fuori range.")
                except ValueError:
                    print(f"⚠️ Formato non valido per '{item}'.")
            else:
                # L'utente ha inserito l'indice globale (es: 14)
                try:
                    idx_g = int(item)
                    indices_to_remove.append(idx_g)
                except ValueError:
                    print(f"⚠️ '{item}' non riconosciuto.")

    # Applichiamo la rimozione definitiva
    if indices_to_remove:
        rimossi_effettivi = [idx for idx in indices_to_remove if idx in selected_indices]
        selected_indices = np.array([idx for idx in selected_indices if idx not in rimossi_effettivi])
        selected_indices = np.sort(selected_indices)
        print(f"❌ Rimossi dal sistema: {[param_labels[i] for i in rimossi_effettivi]} (Indici globali: {rimossi_effettivi})")
    else:
        print("ℹ️ Nessuna rimozione ulteriore effettuata.")




    # =============================================================================
    # ANALISI FINALE POST-PULIZIA
    # =============================================================================
    J_reduced = J_identification[:, selected_indices]
    col_norms_reduced = col_norms[selected_indices]
    magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced, col_norms_reduced)

    selected_labels = [param_labels[i] for i in selected_indices]
    unselected_indices = sorted(list(set(all_cols) - set(selected_indices)))

    print("\n===== VALUTAZIONE FINALE DEL SISTEMA DEPURATO =====")
    print(f"Matrice Finale Shape : {J_reduced.shape}")
    print(f"Numero di Condizionamento Finale: {cond_r:.2e}")
    print(f"Rango Finale         : {rank_r}")
    print("Indici finali selezionati:", selected_indices)
    print("Parametri finali selezionati:", selected_labels)

    # Nota: se plot_identifiability_twist accetta l'argomento per tracciare gli indici selezionati 
    # come nel secondo script, puoi passarglielo, altrimenti usa la chiamata standard.
    try:
        plot_identifiability_twist(magn_r, var_r, selected_indices=selected_indices)
    except TypeError:
        plot_identifiability_twist(magn_r, var_r, title_suffix="(Reduced)")

    input_resta = input("Vuoi continuare a eliminare parametri? scrivi si o no: ").strip().lower()

    if input_resta == "si":
        Resta = True
    elif input_resta == "no":
        Resta = False
    

# 2. rigid vs flex diff deve essere ~0
# 3. FK con q=0 deve coincidere col codice 1
# =============================================================================
# Levenberg–Marquardt calibration  (EE + accelerometers)
# =============================================================================

max_iter  = 15
tolerance = 1e-8

corr_mats_current = [m.copy() for m in corr_mats_nominal]
stiff_c_current   = stiff_c_nominal.copy()
xi_cumulative     = np.zeros(n_params_total)   # per lo scaling adattivo del passo (non è l'esatta composizione di Lie)

error_history  = []

# ---- Costruzione della diagonale di W (Task Scaling secondo il paper) ----
w_diagonal = []
n_poses = len(joint_angles_list)

n_ee_rows = TASK_DIM
n_acc_rows_per_pose = 3 * len(ACCEL_LINK_INDICES)  # tipico, salvo pose con meno link strumentati

weight_pos_sq = (1.0 / 5.9)
weight_rot_sq = 1.0
weight_acc_sq = 0.2 / n_acc_rows_per_pose * n_ee_rows   # riscalato per bilanciare i blocchi
print(f"weight_acc_sq {0.2 / n_acc_rows_per_pose * n_ee_rows}")


for k in range(n_poses):
    # Blocco End-Effector
    w_diagonal.extend([weight_pos_sq] * 3)  # XYZ posizione
    if TASK_DIM == 6:
        w_diagonal.extend([weight_rot_sq] * 3)  # Angoli di rotazione
        
    # Blocco Accelerometri
    if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
        for link_idx in ACCEL_LINK_INDICES:
            if link_idx in accel_data[k]:
                w_diagonal.extend([weight_acc_sq] * 3)  # Accelerometro XYZ

# Trasformiamo in matrice diagonale sparsa o array per broadcasting efficiente
W_diag = np.array(w_diagonal)
# Per comodità di calcolo: W_mat = np.diag(W_diag) 

print("\n================ STARTING CALIBRATION ================")
print(f"Optimizing {len(selected_indices)} parameters | "
      f"TASK_DIM={TASK_DIM} | JACOBIAN={JACOBIAN_MODE} | "
      f"ACCELEROMETERS={'ON' if USE_ACCELEROMETERS else 'OFF'}")

for iteration in range(max_iter):


    error = build_full_residual(joint_angles_list, measured_poses, twists, corr_mats_current, frames, accel_data, stiff_c_current)
    error_norm = np.linalg.norm(error)
    error_history.append(error_norm)
    if iteration % 10 == 0 or iteration < 25:
        error_ee_list = [
            pose_residual(
                fkine_gpoe_bernoulli(q, twists, corr_mats_current, frames, stiff_c_current)[0],
                T_meas
            )
            for q, T_meas in zip(joint_angles_list, measured_poses)
        ]
        pos_rmse = np.sqrt(np.mean([np.sum(e[:3]**2) for e in error_ee_list])) * 1000
        msg = (f"Iter {iteration:3d} | Error: {error_norm:.4e} | "
            f"Pos RMSE: {pos_rmse:.3f} mm")
        if TASK_DIM == 6:
            rot_rmse = np.sqrt(np.mean([np.sum(e[3:]**2) for e in error_ee_list]))
            msg += f" | Rot RMSE: {np.rad2deg(rot_rmse):.3f} deg"
        print(msg)
    J = build_full_jacobian(joint_angles_list, twists, frames, corr_mats_current, accel_data, stiff_c_current, xi_cumulative, selected_indices)
 
    
    # ---- RMSE di monitoraggio (usando lo stato corrente, non tmp_params) ----
    error_ee_list = [
        pose_residual(
            fkine_gpoe_bernoulli(q, twists, corr_mats_current, frames, stiff_c_current)[0],
            T_meas
        )
        for q, T_meas in zip(joint_angles_list, measured_poses)
    ]
    if iteration % 10 == 0 or iteration < 25:
            acc_res_list = []
            if USE_ACCELEROMETERS and accel_data is not None:
                for k, q in enumerate(joint_angles_list):
                    if k < len(accel_data):
                        _, joint_frames_k = fkine_gpoe_bernoulli(q, twists, corr_mats_current, frames, stiff_c_current)
                        for link_idx in ACCEL_LINK_INDICES:
                            if link_idx in accel_data[k]:
                                acc_res_list.append(
                                    accel_residual(joint_frames_k, link_idx, accel_data[k][link_idx])
                                )
            if acc_res_list:
                acc_rmse = np.sqrt(np.mean(np.hstack(acc_res_list)**2))
                print(f"Acc_res_norm: {acc_rmse:.4f}")

    # Calcoliamo la norma di ogni colonna sullo Jacobiano già pesato da W,
    # così lo scaling riflette il vero peso di ciascun parametro nel problema
    # che stiamo effettivamente risolvendo (non solo la sensibilità grezza).
    J_weighted = np.sqrt(W_diag)[:, None] * J
    col_norms_now = np.linalg.norm(J, axis=0)
    col_norms_now[col_norms_now == 0] = 1.0

    # Floor storico: evitiamo che una colonna temporaneamente poco eccitata
    # venga "resettata" a scala 1 e causi oscillazioni tra iterazioni.
    if iteration == 0:
        col_norms = col_norms_now.copy()
    else:
        col_norms = np.maximum(col_norms, col_norms_now)

    # H è la matrice di scaling diagonale
    H = np.diag(1.0 / col_norms)

    # Jacobiano Scalato (J_scaled) — scaliamo J "puro", non quello pesato:
    # il peso W va applicato alle RIGHE al momento di formare JTWJ, non qui.
    J_scaled = J @ H
    #J_scaled = J


    # Ora calcoliamo le matrici pesate usando il J_scaled DEFINITIVO
    W_J_scaled = W_diag[:, None] * J_scaled
    JTWJ_scaled = J_scaled.T @ W_J_scaled
    JTWe_scaled = J_scaled.T @ (W_diag * error)

    # ---- 4. Calcolo dello smorzamento sulla matrice SCALATA ----
    _, S_lm, _ = np.linalg.svd(JTWJ_scaled, full_matrices=False)
    lambda_damping = 0.001 * S_lm[0]
    magn_s, var_s, rank_s, S_s, cond_s = analyze_identifiability(W_J_scaled, col_norms)
    print(f"COND: {cond_s}")

    # ---- 5. Risoluzione del sistema SCALATO, con ACCEPT/REJECT (backtracking LM) ----
    # Non applichiamo mai un delta "alla cieca": lo calcoliamo, valutiamo l'errore
    # CANDIDATO che produrrebbe (senza sovrascrivere ancora lo stato corrente), e lo
    # accettiamo solo se non peggiora l'errore attuale. Se peggiora, aumentiamo lo
    # smorzamento e ritentiamo (classico backtracking di Levenberg-Marquardt) invece
    # di applicarlo comunque e scoprirlo solo all'iterazione successiva -- quel
    # comportamento e' la causa dei "miglioramenti" non validati visti finora.
    MAX_LM_RETRIES = 6
    accepted = False
    lam = lambda_damping
    error_cand_norm = None

    for retry in range(MAX_LM_RETRIES):
        try:
            delta_params_scaled = np.linalg.solve(
                JTWJ_scaled + lam**2 * np.eye(JTWJ_scaled.shape[0]),
                JTWe_scaled
            )
            delta_b = H @ delta_params_scaled
        except np.linalg.LinAlgError:
            print("⚠ Singular system, stopping"); break

        full_delta = np.zeros(n_params_total)
        full_delta[selected_indices] = delta_b

        corr_cand, stiff_c_cand = apply_full_correction(
            corr_mats_current, stiff_c_current, full_delta, selected_indices=selected_indices)

        error_cand = build_full_residual(
            joint_angles_list, measured_poses, twists, corr_cand, frames, accel_data, stiff_c_cand)
        error_cand_norm = np.linalg.norm(error_cand)

        if error_cand_norm <= error_norm + 1e-9:
            accepted = True
            break
        else:
            lam *= 4.0   # backtracking: passo piu' conservativo, non applicato ancora
            print(f"  step rifiutato (err candidato {error_cand_norm:.4e} > attuale {error_norm:.4e}), "
                  f"retry {retry+1}/{MAX_LM_RETRIES} con damping aumentato (lambda={lam:.3e})")

    if not accepted:
        print(f"Stopping: nessun passo migliorativo trovato dopo {MAX_LM_RETRIES} tentativi di backtracking")
        break

    stiff_c_prev = stiff_c_current.copy()
    corr_mats_current, stiff_c_current = corr_cand, stiff_c_cand

    # ricostruisci il delta REALMENTE applicato sulla parte di compliance
    applied_delta = full_delta.copy()
    for i in range(n_joints):
        base = BLOCK*i + 6
        applied_delta[base:base+4] = stiff_c_current[i] - stiff_c_prev[i]

    xi_cumulative = xi_cumulative + applied_delta

    # Convergenza "soft": il passo e' stato accettato (non peggiora), ma se il
    # miglioramento e' trascurabile ha senso fermarsi qui invece di continuare
    # a inseguire rumore numerico.
    if iteration > 0 and (error_norm - error_cand_norm) < 1e-9:
        print(f"Stopping: miglioramento trascurabile all'iter {iteration} (converged)")
        break

stiff_c_update = stiff_c_current.copy()
print("stiff_c calibrati [c_EA, c_GJ, c_EItrans1, c_EItrans2] per link:")
for i in range(n_joints):
    print(f"  link{i+1}: {np.round(stiff_c_update[i], 6)}")


print("\n================ CALIBRATION COMPLETED ================")
print(f"Total iterations: {iteration + 1}")

# =============================================================================
# Helper: compute errors for a set of poses
# =============================================================================





def compute_errors(q_list, pose_list, twists, corr_mats, frames, stiff_c):
    errors_pos, errors_rot = [], []
    for q, T_meas in zip(q_list, pose_list):
        T_pred, _ = fkine_gpoe_bernoulli(q, twists, corr_mats, frames, stiff_c)
        errors_pos.append(T_pred[:3, 3] - T_meas[:3, 3])
        errors_rot.append(rotation_matrix_to_rotvec(T_meas[:3,:3] @ T_pred[:3,:3].T))
    return np.array(errors_pos), np.array(errors_rot)

# =============================================================================
# Identification error metrics
# =============================================================================
errors_pos_ident,      errors_rot_ident      = compute_errors(joint_angles_list, measured_poses, twists, corr_mats_current, frames, stiff_c_current)
errors_pos_ident_init, errors_rot_ident_init = compute_errors(joint_angles_list, measured_poses, twists, corr_mats_nominal, frames, stiff_c_nominal)

for idx, ep in enumerate(errors_pos_ident):
    if np.linalg.norm(ep) > 0.03:
        print(f"\n⚠️  Large position error at identification pose #{idx}: {np.linalg.norm(ep)*1000:.1f} mm")

rmse_pos_ident      = np.sqrt(np.mean(np.sum(errors_pos_ident**2,      axis=1))) * 1000
std_pos_ident       = np.std(np.linalg.norm(errors_pos_ident,           axis=1)) * 1000
rmse_pos_ident_init = np.sqrt(np.mean(np.sum(errors_pos_ident_init**2,  axis=1))) * 1000
std_pos_ident_init  = np.std(np.linalg.norm(errors_pos_ident_init,      axis=1)) * 1000

rmse_rot_ident      = np.sqrt(np.mean(np.sum(errors_rot_ident**2,      axis=1)))
std_rot_ident       = np.std(np.linalg.norm(errors_rot_ident,           axis=1))
rmse_rot_ident_init = np.sqrt(np.mean(np.sum(errors_rot_ident_init**2,  axis=1)))
std_rot_ident_init  = np.std(np.linalg.norm(errors_rot_ident_init,      axis=1))




rot_err_deg_ident = np.rad2deg(np.linalg.norm(errors_rot_ident, axis=1))
pos_err_mm_ident   = np.linalg.norm(errors_pos_ident, axis=1) * 1000.0

order = np.argsort(rot_err_deg_ident)[::-1]

print("\n===== POSE ORDINATE PER ERRORE DI ORIENTAMENTO (identification set) =====")
print(f"{'idx':>4} | {'rot_err [deg]':>13} | {'pos_err [mm]':>12}")
print("-" * 36)
for i in order[:10]:
    print(f"{i:>4} | {rot_err_deg_ident[i]:>13.3f} | {pos_err_mm_ident[i]:>12.2f}")

mediana = np.median(rot_err_deg_ident)
print(f"\nMediana errore rotazione: {mediana:.3f} deg")
rapporto = rot_err_deg_ident[order[0]] / (mediana + 1e-9)
print(f"Posa peggiore (idx={order[0]}): {rot_err_deg_ident[order[0]]:.3f} deg "
      f"-> {rapporto:.1f}x la mediana")

# Stampa la configurazione di giunti di quella posa, per capire se e' una
# zona anomala (vicino a un limite meccanico, singolarita', gimbal lock nella
# parsing euleriana, ecc.)
idx_worst = int(order[0])
q_bad = joint_angles_list[idx_worst]
print(f"\n--- Config. giunti posa idx={idx_worst} (rot_err={rot_err_deg_ident[idx_worst]:.3f} deg) ---")
for j in range(n_joints):
    unit = "deg" if config.joint_type[j] == "R" else "m"
    val = np.rad2deg(q_bad[j]) if config.joint_type[j] == "R" else q_bad[j]
    print(f"  q{j+1} = {val:+10.4f} {unit}")

# Pose reale misurata: guarda se e' vicino a pitch=+-90 deg, dove
# matrix_to_euler() ha un ramo speciale (gimbal lock) che azzera r
# arbitrariamente -- se la posa e' li' vicino, l'errore "enorme" potrebbe
# essere un artefatto di parsing, non un vero errore fisico.
T_meas_bad = measured_poses[idx_worst]
import split as sim  # se disponibile nel path; altrimenti commenta questo blocco
w_m, p_m, r_m = sim.matrix_to_euler(T_meas_bad[:3, :3])
print(f"\nEulero della posa misurata: W={np.rad2deg(w_m):+.2f} deg, "
      f"P={np.rad2deg(p_m):+.2f} deg, R={np.rad2deg(r_m):+.2f} deg")
if abs(abs(np.rad2deg(p_m)) - 90) < 5:
    print("  !!! ATTENZIONE: pitch vicino a +-90 deg -> possibile gimbal lock "
          "nella convenzione euleriana, verifica la posa a monte prima di "
          "considerarla un vero outlier fisico.")


print("\n================ IDENTIFICATION RESULTS =================")
print(f"Position RMSE  (updated): {rmse_pos_ident:.3f} mm | STD: {std_pos_ident:.3f} mm")
print(f"Position RMSE  (init)   : {rmse_pos_ident_init:.3f} mm | STD: {std_pos_ident_init:.3f} mm")
if TASK_DIM == 6:
    print(f"Orient. RMSE (updated): {rmse_rot_ident:.4f} rad ({np.rad2deg(rmse_rot_ident):.2f}°) | STD: {np.rad2deg(std_rot_ident):.2f}°")
    print(f"Orient. RMSE (init)   : {rmse_rot_ident_init:.4f} rad ({np.rad2deg(rmse_rot_ident_init):.2f}°) | STD: {np.rad2deg(std_rot_ident_init):.2f}°")

pos_err_ident_mm       = np.linalg.norm(errors_pos_ident,      axis=1) * 1000
pos_err_ident_mm_init  = np.linalg.norm(errors_pos_ident_init, axis=1) * 1000
rot_err_ident_deg      = np.rad2deg(np.linalg.norm(errors_rot_ident,      axis=1))
rot_err_ident_deg_init = np.rad2deg(np.linalg.norm(errors_rot_ident_init, axis=1))

improvement_rmse     = (rmse_pos_ident_init - rmse_pos_ident) / rmse_pos_ident_init * 100
improvement_rmse_rot = (rmse_rot_ident_init - rmse_rot_ident) / rmse_rot_ident_init * 100 \
                       if TASK_DIM == 6 else float('nan')

print("\n================ EXTRA IDENTIFICATION METRICS =================")
print(f"Max pos error (updated): {np.max(pos_err_ident_mm):.3f} mm")
print(f"Max pos error (init)   : {np.max(pos_err_ident_mm_init):.3f} mm")
print(f"P85/P90/P95 pos        : {np.percentile(pos_err_ident_mm,85):.3f} / "
      f"{np.percentile(pos_err_ident_mm,90):.3f} / "
      f"{np.percentile(pos_err_ident_mm,95):.3f} mm")
print(f"RMSE improvement (pos) : {improvement_rmse:.1f}%")
if TASK_DIM == 6:
    print(f"RMSE improvement (rot) : {improvement_rmse_rot:.1f}%")

# --- Identification plots ---
plt.figure(figsize=(10,4))
plt.hist(pos_err_ident_mm, bins=20, alpha=0.8, edgecolor='black')
plt.xlabel("Position error [mm]"); plt.ylabel("Frequency")
plt.title("Position Error Distribution (Identification, Updated)")
plt.grid(alpha=0.5); plt.tight_layout(); plt.show()

if TASK_DIM == 6:
    plt.figure(figsize=(10,4))
    plt.hist(rot_err_ident_deg, bins=20, alpha=0.8, edgecolor='black')
    plt.xlabel("Orientation error [deg]"); plt.ylabel("Frequency")
    plt.title("Orientation Error Distribution (Identification, Updated)")
    plt.grid(alpha=0.5); plt.tight_layout(); plt.show()

plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([pos_err_ident_mm_init, pos_err_ident_mm])
ax.set_xticklabels(["Init", "Updated"])
plt.ylabel("Position error [mm]"); plt.title("Position Error (Identification)")
if TASK_DIM == 6:
    plt.subplot(1,2,2)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([rot_err_ident_deg_init, rot_err_ident_deg])
    ax.set_xticklabels(["Init", "Updated"])    
    plt.ylabel("Orientation error [deg]"); plt.title("Orientation Error (Identification)")
plt.tight_layout(); plt.show()

fig = plt.figure(figsize=(7,6))
ax  = fig.add_subplot(111, projection='3d')
ax.scatter(errors_pos_ident[:,0]*1000, errors_pos_ident[:,1]*1000,
           errors_pos_ident[:,2]*1000, s=18)
ax.set_xlabel("Ex [mm]"); ax.set_ylabel("Ey [mm]"); ax.set_zlabel("Ez [mm]")
ax.set_title("3D Position Error (Identification, Updated)")
plt.tight_layout(); plt.show()

ex_id = errors_pos_ident[:,0]*1000
ey_id = errors_pos_ident[:,1]*1000
ez_id = errors_pos_ident[:,2]*1000
ec_id = np.linalg.norm(errors_pos_ident, axis=1)*1000

plt.figure(figsize=(12,5))
plt.plot(ex_id,'r-o',label='X'); plt.plot(ey_id,'y-o',label='Y')
plt.plot(ez_id,'b-o',label='Z'); plt.plot(ec_id,'k-s',label='Cartesian')
plt.xlabel("Pose index"); plt.ylabel("Position error [mm]")
plt.title("Position Errors – Identification"); plt.grid(True,alpha=0.4); plt.legend()
plt.tight_layout(); plt.show()

for label, err_arr in [("Position", pos_err_ident_mm),
                        ("Orientation (deg)", rot_err_ident_deg) if TASK_DIM == 6
                        else (None, None)]:
    if label is None:
        continue
    Q1, Q3  = np.percentile(err_arr, [25, 75])
    thresh  = Q3 + (Q3 - Q1)
    outliers = np.where(err_arr > thresh)[0]
    print(f"\n================ IDENTIFICATION OUTLIERS: {label} ================")
    if len(outliers) == 0:
        print("  None.")
    else:
        for idx in outliers:
            print(f"  Pose #{idx} | {label}: {err_arr[idx]:.2f}")

mean_x, std_x = np.mean(ex_id), np.std(ex_id)
mean_y, std_y = np.mean(ey_id), np.std(ey_id)
mean_z, std_z = np.mean(ez_id), np.std(ez_id)
plt.figure(figsize=(14,4))
for k, (data, col, lbl, mu, sigma) in enumerate(zip(
        [ex_id, ey_id, ez_id], ['r','g','b'],
        ['X','Y','Z'], [mean_x,mean_y,mean_z], [std_x,std_y,std_z])):
    plt.subplot(1,3,k+1)
    plt.hist(data, bins=20, alpha=0.8, edgecolor='black', color=col)
    plt.xlabel(f"{lbl} error [mm]"); plt.ylabel("Frequency")
    plt.title(f"{lbl}-axis Error (Identification)\nμ={mu:.3f} mm, σ={sigma:.3f} mm")
    plt.grid(alpha=0.4)
plt.tight_layout(); plt.show()
print("Mean errors [mm] (identification):",
      [round(mean_x,4), round(mean_y,4), round(mean_z,4)])
print("Std deviation [mm] (identification):",
      [round(std_x,4), round(std_y,4), round(std_z,4)])

# =============================================================================
# Load validation data
# =============================================================================

q_val_file    = "validazione100.csv"
pose_val_file = "synthetized_val_poses_100.csv"

if not os.path.exists(q_val_file):
    raise FileNotFoundError(f"File not found: {q_val_file}")

# Carichiamo il CSV (gestendo in modo flessibile la presenza o meno dell'indice 'id')
df_q_val = pd.read_csv(q_val_file)
if "id" in df_q_val.columns:
    df_q_val = df_q_val.set_index("id")
elif "ID" in df_q_val.columns:
    df_q_val = df_q_val.set_index("ID")

print(f"\n✅ Loaded {len(df_q_val)} validation configurations from '{q_val_file}'")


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

# Controllo di sicurezza sulle colonne del CSV di validazione
assert all(col in df_q_val.columns for col in required_cols), (
    f"❌ Errore! Colonne del CSV di validazione non corrispondenti.\n"
    f"Attese dal config: {required_cols}\n"
    f"Presenti nel CSV:   {list(df_q_val.columns)}"
)

# 2. Estrazione dei dati nell'ordine corretto richiesto dal robot
raw_data_val = df_q_val[required_cols].to_numpy()

# 3. Creazione della maschera booleana per i giunti rotazionali
is_rotational = np.array([j_type == "R" for j_type in config.joint_type])

# 4. Calcolo dei fattori di conversione (vettorizzato)
conversion_factors = np.where(is_rotational, np.pi / 180.0, 1.0)

# 5. Moltiplicazione element-wise rapida tramite Broadcasting di NumPy
q_val = raw_data_val * conversion_factors

# Ricostruiamo la lista se per caso ti servisse come iterabile nel resto del codice
q_val_list = [row for row in q_val]

print(f"✅ Validation joint array ready: {q_val.shape}")

df_pose_val = pd.read_csv(
    pose_val_file, sep=';',
    usecols=["Translation X (m)", "Translation Y (m)", "Translation Z (m)",
             "W_deg", "P_deg", "R_deg"]
)
pose_val_np = df_pose_val.to_numpy(dtype=float)
pose_val_np[:, 3:] = np.deg2rad(pose_val_np[:, 3:])

measured_val_poses = []
for pose in pose_val_np:
    R = euler_to_matrix(pose[3], pose[4], pose[5])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3]  = pose[:3]
    measured_val_poses.append(T)
print(f"✅ Loaded {len(measured_val_poses)} validation poses.")

# =============================================================================
# Validation error metrics
# =============================================================================
errors_pos,      errors_rot      = compute_errors(q_val_list, measured_val_poses, twists, corr_mats_current, frames, stiff_c_current)
errors_pos_init, errors_rot_init = compute_errors(q_val_list, measured_val_poses, twists, corr_mats_nominal, frames, stiff_c_nominal)


for i, ep in enumerate(errors_pos):
    if np.linalg.norm(ep) > 0.5:
        print(f"\n⚠️  Large validation error at pose #{i}: {np.linalg.norm(ep)*1000:.1f} mm")

rmse_pos_mean      = np.sqrt(np.mean(np.sum(errors_pos**2,      axis=1))) * 1000
std_pos_mean       = np.std(np.linalg.norm(errors_pos,           axis=1)) * 1000
rmse_pos_mean_init = np.sqrt(np.mean(np.sum(errors_pos_init**2,  axis=1))) * 1000
std_pos_mean_init  = np.std(np.linalg.norm(errors_pos_init,      axis=1)) * 1000

rmse_rot_mean      = np.sqrt(np.mean(np.sum(errors_rot**2,      axis=1)))
std_rot_mean       = np.std(np.linalg.norm(errors_rot,           axis=1))
rmse_rot_mean_init = np.sqrt(np.mean(np.sum(errors_rot_init**2,  axis=1)))
std_rot_mean_init  = np.std(np.linalg.norm(errors_rot_init,      axis=1))

print("\n================ VALIDATION RESULTS =================")
print(f"Position RMSE (updated): {rmse_pos_mean:.3f} mm | STD: {std_pos_mean:.3f} mm")
print(f"Position RMSE (init)   : {rmse_pos_mean_init:.3f} mm | STD: {std_pos_mean_init:.3f} mm")
if TASK_DIM == 6:
    print(f"Orient. RMSE (updated): {rmse_rot_mean:.4f} rad ({np.rad2deg(rmse_rot_mean):.2f}°)")
    print(f"Orient. RMSE (init)   : {rmse_rot_mean_init:.4f} rad ({np.rad2deg(rmse_rot_mean_init):.2f}°)")

pos_err_mm       = np.linalg.norm(errors_pos,      axis=1) * 1000
pos_err_mm_init  = np.linalg.norm(errors_pos_init, axis=1) * 1000
rot_err_deg      = np.rad2deg(np.linalg.norm(errors_rot,      axis=1))
rot_err_deg_init = np.rad2deg(np.linalg.norm(errors_rot_init, axis=1))

improvement_rmse_val = (rmse_pos_mean_init - rmse_pos_mean) / rmse_pos_mean_init * 100

print("\n================ EXTRA VALIDATION METRICS =================")
print(f"Max pos error (updated): {np.max(pos_err_mm):.3f} mm")
print(f"Max pos error (init)   : {np.max(pos_err_mm_init):.3f} mm")
print(f"P85/P90/P95 pos        : {np.percentile(pos_err_mm,85):.3f} / "
      f"{np.percentile(pos_err_mm,90):.3f} / "
      f"{np.percentile(pos_err_mm,95):.3f} mm")
print(f"RMSE improvement (pos) : {improvement_rmse_val:.1f}%")

if TASK_DIM == 6:
    rmse_rot_deg      = np.rad2deg(rmse_rot_mean)
    rmse_rot_deg_init = np.rad2deg(rmse_rot_mean_init)
    improvement_rot_val = (rmse_rot_deg_init - rmse_rot_deg) / rmse_rot_deg_init * 100
    print(f"\n================ EXTRA ORIENTATION METRICS =================")
    print(f"Max orient error (updated): {np.max(rot_err_deg):.3f}°")
    print(f"Max orient error (init)   : {np.max(rot_err_deg_init):.3f}°")
    print(f"P85/P90/P95 orient        : {np.percentile(rot_err_deg,85):.3f} / "
          f"{np.percentile(rot_err_deg,90):.3f} / "
          f"{np.percentile(rot_err_deg,95):.3f}°")
    print(f"RMSE improvement (rot)    : {improvement_rot_val:.1f}%")

# --- Validation plots ---
plt.figure(figsize=(10,4))
plt.hist(pos_err_mm, bins=20, alpha=0.8, edgecolor='black')
plt.xlabel("Position error [mm]"); plt.ylabel("Frequency")
plt.title("Position Error Distribution (Validation, Updated)")
plt.grid(alpha=0.5); plt.tight_layout(); plt.show()

if TASK_DIM == 6:
    plt.figure(figsize=(10,4))
    plt.hist(rot_err_deg, bins=20, alpha=0.8, edgecolor='black')
    plt.xlabel("Orientation error [deg]"); plt.ylabel("Frequency")
    plt.title("Orientation Error Distribution (Validation, Updated)")
    plt.grid(alpha=0.5); plt.tight_layout(); plt.show()

plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([pos_err_mm_init, pos_err_mm])
ax.set_xticklabels(["Init", "Updated"])
plt.ylabel("Position error [mm]"); plt.title("Position Error (Validation)")
if TASK_DIM == 6:
    plt.subplot(1,2,2)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([rot_err_deg_init, rot_err_deg])
    ax.set_xticklabels(["Init", "Updated"])
    plt.ylabel("Orientation error [deg]"); plt.title("Orientation Error (Validation)")
plt.tight_layout(); plt.show()

fig = plt.figure(figsize=(7,6))
ax  = fig.add_subplot(111, projection='3d')
ax.scatter(errors_pos[:,0]*1000, errors_pos[:,1]*1000, errors_pos[:,2]*1000, s=18)
ax.set_xlabel("Ex [mm]"); ax.set_ylabel("Ey [mm]"); ax.set_zlabel("Ez [mm]")
ax.set_title("3D Position Error (Validation, Updated)")
plt.tight_layout(); plt.show()

ex = errors_pos[:,0]*1000; ey = errors_pos[:,1]*1000
ez = errors_pos[:,2]*1000; ec = np.linalg.norm(errors_pos, axis=1)*1000
plt.figure(figsize=(12,5))
plt.plot(ex,'r-o',label='X'); plt.plot(ey,'y-o',label='Y')
plt.plot(ez,'b-o',label='Z'); plt.plot(ec,'k-s',label='Cartesian')
plt.xlabel("Pose index"); plt.ylabel("Position error [mm]")
plt.title("Position Errors – Validation"); plt.grid(True,alpha=0.4); plt.legend()
plt.tight_layout(); plt.show()

for label, err_arr in [("Position", pos_err_mm),
                        ("Orientation (deg)", rot_err_deg) if TASK_DIM == 6
                        else (None, None)]:
    if label is None:
        continue
    Q1, Q3  = np.percentile(err_arr, [25, 75])
    thresh  = Q3 + (Q3 - Q1)
    outliers = np.where(err_arr > thresh)[0]
    print(f"\n================ VALIDATION OUTLIERS: {label} ================")
    if len(outliers) == 0:
        print("  None.")
    else:
        for idx in outliers:
            print(f"  Pose #{idx} | {label}: {err_arr[idx]:.2f}")

# per-axis histograms + statistics (validation)
ex_v = errors_pos[:,0]*1000; ey_v = errors_pos[:,1]*1000; ez_v = errors_pos[:,2]*1000
mean_x_v, std_x_v = np.mean(ex_v), np.std(ex_v)
mean_y_v, std_y_v = np.mean(ey_v), np.std(ey_v)
mean_z_v, std_z_v = np.mean(ez_v), np.std(ez_v)

plt.figure(figsize=(14,4))
for k, (data, col, lbl, mu, sigma) in enumerate(zip(
        [ex_v, ey_v, ez_v], ['r','g','b'],
        ['X','Y','Z'],
        [mean_x_v, mean_y_v, mean_z_v],
        [std_x_v,  std_y_v,  std_z_v])):
    plt.subplot(1,3,k+1)
    plt.hist(data, bins=20, alpha=0.8, edgecolor='black', color=col)
    plt.xlabel(f"{lbl} error [mm]"); plt.ylabel("Frequency")
    plt.title(f"{lbl}-axis Error (Validation)\nμ={mu:.3f} mm, σ={sigma:.3f} mm")
    plt.grid(alpha=0.4)
plt.tight_layout(); plt.show()
print("Mean errors [mm] (validation):",
      [round(mean_x_v,4), round(mean_y_v,4), round(mean_z_v,4)])
print("Std deviation [mm] (validation):",
      [round(std_x_v,4), round(std_y_v,4), round(std_z_v,4)])

# =============================================================================
# Save updated parameters
# =============================================================================
print("\n================ UPDATED PARAMETERS =================")
for i in range(n_joints):
    xi_corr = logm(corr_mats_current[i]).real
    v_corr  = np.array([xi_corr[0,3], xi_corr[1,3], xi_corr[2,3]])
    w_corr  = np.array([xi_corr[2,1], xi_corr[0,2], xi_corr[1,0]])  # skew -> vettore
    print(f"  giunto {i+1}:")
    print(f"    correzione twist  v={np.round(v_corr, 8)}  w={np.round(w_corr, 8)}")
    print(f"    stiff_c_upd [c_EA, c_GJ, c_EItrans1, c_EItrans2] = {np.round(stiff_c_update[i], 13)}")