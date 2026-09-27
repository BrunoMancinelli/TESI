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
import sys
import robot_config_1
from robot_config_1 import RobotConfig
from dataclasses import dataclass, field
from typing import List

# =============================================================================
# Selezione interattiva della configurazione robot
# =============================================================================
config_options = {}
index = 1

for attribute_name in dir(robot_config_1):
    attribute = getattr(robot_config_1, attribute_name)
    if isinstance(attribute, RobotConfig):
        config_options[str(index)] = (attribute_name, attribute)
        index += 1

if not config_options:
    print("Errore: Nessuna configurazione di tipo RobotConfig trovata in robot_config.py")
    sys.exit(1)

print("=== SELEZIONE CONFIGURAZIONE ROBOT ===")
for key, (name, _) in config_options.items():
    print(f"[{key}] {name}")
print("======================================")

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
m = 100                  # Number of poses used for observability analysis
angle_threshold_deg = 20
TASK_DIM = 6              # 3 = solo posizione | 6 = posizione + orientamento
assert TASK_DIM in (3, 6), "TASK_DIM deve essere 3 (solo posizione) o 6 (posizione+orientamento)"

# =============================================================================
# Estrazione dei parametri nominali (rigidi + elastici) dalla config
# =============================================================================
a_n          = config.a.copy()
alpha_n      = config.alpha.copy()
d_n          = config.d.copy()
theta_offset = config.theta_offset.copy()

E_BEAM             = config.link_beam_axis_real       # asse link
E_BEAM1            = config.link_beam_axis_split       # asse link per split
reach              = config.workspace_limits.get("reach_max", 1)
T_TOOL_FOR_PAYLOAD = config.T_TOOL_FOR_PAYLOAD
ROBOT_MASSES       = config.link_masses
MASSES             = list(ROBOT_MASSES.values())
LINK_SPLIT_MAP     = config.LINK_SPLIT_MAP              # link splittati per parametri DH diversi dalla posizione fisica del link
L_BEAM_REAL        = config.L_BEAM_REAL                 # lunghezza reale del link
R_COM_LOCAL        = config.R_COM_LOCAL
R_COM_LOCAL_LINK   = config.R_COM_LOCAL_LINK
EA_LIST            = config.EA_LIST
GJ_LIST            = config.GJ_LIST
EITRANS1_LIST      = config.EITRANS1_LIST
EITRANS2_LIST      = config.EITRANS2_LIST
N                  = config.n_joints
ACCEL_LINK_INDICES = config.ACCEL_LINK_INDICES
CYLINDRICAL_LINKS  = config.CYLINDRICAL_LINKS

n = config.n_joints  # alias usato nel resto dello script (etichette, split, ecc.)

# =============================================================================
# Payload / gravita' (allineato a calibration_joint_bernoulli_dh.py)
# =============================================================================
G_WORLD = np.array([0.0, 0.0, -9.81])

USE_PAYLOAD = True
M_PAYLOAD = 72.0  # kg
R_COM_PAYLOAD_TOOL = np.array([0.0, 0.0, 0.0])

MAX_ITER_ELASTIC = 1
TOL_ELASTIC_POS = 1e-6
TOL_ELASTIC_RAD = 1e-6
DEBUG_ELASTIC_LOOP = False
DEBUG_LINK_DEFLECTION = False

# Nessuna cedevolezza FEM di giunto modellata qui (solo elasticita' di link).
# Se in futuro serve, popolare K_joints[i] con la 6x6 del giunto i.
K_joints = [None] + [None for _ in range(N - 1)]


# =============================================================================
# DH / MDH transform (usate per la FK rigida di sola visualizzazione)
# =============================================================================
def mdh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    T = np.zeros((4, 4))
    T[0,0], T[0,1], T[0,3] = ct, -st, a
    T[1,0], T[1,1], T[1,2], T[1,3] = st*ca, ct*ca, -sa, -d*sa
    T[2,0], T[2,1], T[2,2], T[2,3] = st*sa, ct*sa, ca, d*ca
    T[3,3] = 1.0
    return T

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

def dh_transform_dispatch(a, alpha, d, theta, mdh=True):
    mdh = config.convention
    if mdh:
        return mdh_transform(a, alpha, d, theta)
    else:
        return dh_transform(a, alpha, d, theta)

def apply_coupling(q, config):
    q_out = q.copy()
    c = config.coupling
    if not c.get("enabled", False):
        return q_out
    if c["type"] == "q2_plus_q1":
        q_out[c["target"]] += q_out[c["source"]]
    return q_out

def forward_kinematics(q, config):
    """FK rigida (DH/MDH), usata solo per la visualizzazione del workspace."""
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

        A = dh_transform_dispatch(config.a[i], config.alpha[i], d_i, theta)
        T = T @ A

    return T


# =============================================================================
# Rotation matrix -> rotation vector (axis*angle), stabile per theta~0/pi
# =============================================================================
def rotation_matrix_to_rotvec(R):
    eps = 1e-6
    trace = np.trace(R)
    cos_theta = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if theta < eps:
        rx = 0.5 * (R[2,1] - R[1,2])
        ry = 0.5 * (R[0,2] - R[2,0])
        rz = 0.5 * (R[1,0] - R[0,1])
        return np.array([rx, ry, rz])

    if np.abs(theta - np.pi) < eps:
        eigvals, eigvecs = np.linalg.eigh(R)
        idx = np.argmin(np.abs(eigvals - 1.0))
        axis = eigvecs[:, idx]
        axis = axis / np.linalg.norm(axis)
        return axis * theta

    r_vec = np.array([R[2,1] - R[1,2],
                      R[0,2] - R[2,0],
                      R[1,0] - R[0,1]])
    axis = r_vec / (2.0 * np.sin(theta))
    return axis * theta


# =============================================================================
# Catena cinematica ELASTICA (portata da calibration_joint_bernoulli_dh.py)
# =============================================================================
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

    if axis == '1':
        K[0, 0], K[3, 3] = EA / L, GJ / L
        K[1, 1], K[5, 5] = (12 * EI_trans1) / (L**3), (4 * EI_trans1) / L
        K[1, 5] = K[5, 1] = sign * (6 * EI_trans1) / (L**2)
        K[2, 2], K[4, 4] = (12 * EI_trans2) / (L**3), (4 * EI_trans2) / L
        K[2, 4] = K[4, 2] = -sign * (6 * EI_trans2) / (L**2)

    elif axis == '2':
        K[1, 1], K[4, 4] = EA / L, GJ / L
        K[2, 2], K[3, 3] = (12 * EI_trans1) / (L**3), (4 * EI_trans1) / L
        K[2, 3] = K[3, 2] = sign * (6 * EI_trans1) / (L**2)
        K[0, 0], K[5, 5] = (12 * EI_trans2) / (L**3), (4 * EI_trans2) / L
        K[0, 5] = K[5, 0] = -sign * (6 * EI_trans2) / (L**2)

    elif axis == '3':
        K[2, 2], K[5, 5] = EA / L, GJ / L
        K[0, 0], K[4, 4] = (12 * EI_trans1) / (L**3), (4 * EI_trans1) / L
        K[0, 4] = K[4, 0] = sign * (6 * EI_trans1) / (L**2)
        K[1, 1], K[3, 3] = (12 * EI_trans2) / (L**3), (4 * EI_trans2) / L
        K[1, 3] = K[3, 1] = -sign * (6 * EI_trans2) / (L**2)

    return K


def _bending_pairs(beam_axis_str):
    axis = beam_axis_str.strip().lower()[-1]
    if axis == '1':
        return [(1, 5, 'EItrans1'), (2, 4, 'EItrans2')]
    elif axis == '2':
        return [(2, 3, 'EItrans1'), (0, 5, 'EItrans2')]
    elif axis == '3':
        return [(0, 4, 'EItrans1'), (1, 3, 'EItrans2')]
    else:
        raise ValueError(f"Asse beam non riconosciuto: {beam_axis_str}")


def _pure_translation(vec):
    T = np.eye(4)
    T[:3, 3] = vec
    return T


def apply_joint_preprocessing(q_raw):
    q_eff = np.asarray(q_raw, dtype=float).copy()
    c = config.coupling
    if c.get("enabled", False) and c["type"] == "q2_plus_q1":
        q_eff[c["target"]] += q_eff[c["source"]]
    q_eff = np.array([-q_eff[i] if config.invert_joints[i] else q_eff[i]
                       for i in range(len(q_eff))])
    return q_eff


def compute_rigid_frames_dh(q_raw, a, alpha, d, theta):
    n_local = config.n_joints
    q_eff = apply_joint_preprocessing(q_raw)

    T_local = []
    dh_used = []
    for i in range(n_local):
        if config.joint_type[i] == "R":
            theta_tot = theta[i] + q_eff[i]
            d_tot     = d[i]
        else:  # "P"
            theta_tot = theta[i]
            d_tot     = d[i] + q_eff[i]

        a_i, alpha_i = a[i], alpha[i]
        T_i = dh_transform(a_i, alpha_i, d_tot, theta_tot)

        T_local.append(T_i)
        dh_used.append((a_i, alpha_i, d_tot, theta_tot))

    return T_local, dh_used, q_eff


def compute_internal_forces(T_local, q, T_actual_override=None, T_local_override=None):
    n_local = config.n_joints

    T_actual_rigid = [config.T_base.copy()]
    T_cum = config.T_base.copy()
    for j in range(n_local):
        T_cum = T_cum @ T_local[j]
        T_actual_rigid.append(T_cum.copy())

    T_actual = T_actual_override if T_actual_override is not None else T_actual_rigid
    T_used = T_local_override if T_local_override is not None else T_local

    if USE_PAYLOAD:
        R_n = T_actual[n_local][:3, :3]
        g_local_n = R_n.T @ G_WORLD
        f_payload = M_PAYLOAD * g_local_n

        r_payload_in_n = (T_TOOL_FOR_PAYLOAD[:3, :3] @ R_COM_PAYLOAD_TOOL
                           + T_TOOL_FOR_PAYLOAD[:3, 3])
        n_payload = np.cross(r_payload_in_n, f_payload)

        f_next, n_next = f_payload, n_payload
    else:
        f_next, n_next = np.zeros(3), np.zeros(3)

    forces_at_links = {}

    for i in reversed(range(n_local)):
        R_iw = T_actual[i + 1][:3, :3]
        g_local = R_iw.T @ G_WORLD

        if i < n_local - 1:
            R_next = T_used[i + 1][:3, :3]
            f_tip = R_next @ f_next
            n_tip_rotated = R_next @ n_next
            if T_local_override is None:
                r_local = L_BEAM_REAL[i + 1] * E_BEAM[i + 1]
                r_transport_world = R_next @ r_local
            else:
                r_transport_world = T_used[i + 1][:3, 3]

            n_tip = n_tip_rotated + np.cross(r_transport_world, f_tip)
        else:
            f_tip = np.zeros(3)
            n_tip = np.zeros(3)

        m_i   = MASSES[i]
        r_com = R_COM_LOCAL[i]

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


def forward_elastic_chain(T_local, T_actual, L_beams, dh_used, q_eff, stiff_c,
                           max_iter=MAX_ITER_ELASTIC, tol_pos=TOL_ELASTIC_POS,
                           tol_rad=TOL_ELASTIC_RAD):
    n_local = config.n_joints
    joint_frames = None
    prev_tip_pos = None
    prev_tip_R = None
    T_actual_current = None
    T_local_current = None

    for it in range(max(1, MAX_ITER_ELASTIC)):
        joint_frames = {}
        forces, T_local, T_actual = compute_internal_forces(
            T_local, q_eff, T_actual_override=T_actual_current, T_local_override=T_local_current)
        T_flex = config.T_base.copy()
        T_actual_new = [config.T_base.copy()]
        T_local_new = []

        for i in range(n_local):
            a_i, alpha_i, d_tot, theta_tot = dh_used[i]
            T_r = dh_transform(a_i, alpha_i, d_tot, theta_tot)
            R_r = T_r[:3, :3]

            e_beam = E_BEAM[i]
            beam_idx = int(np.argmax(np.abs(e_beam)))

            split_sources = [src for src, tgt in LINK_SPLIT_MAP.items() if tgt == i]
            if split_sources:
                L_prev = sum(L_BEAM_REAL[src] for src in split_sources)
                t_in_next = R_r.T @ T_r[:3, 3]
                if abs(t_in_next[beam_idx]) > 1e-9:
                    t_in_next[beam_idx] -= np.sign(t_in_next[beam_idx]) * L_prev
                else:
                    t_in_next[beam_idx] -= np.sign(e_beam[beam_idx]) * L_prev
                T_r = T_r.copy()
                T_r[:3, 3] = R_r @ t_in_next
                R_r = T_r[:3, :3]

            e_beam = E_BEAM[i]
            beam_idx = int(np.argmax(np.abs(e_beam)))

            L_beam = L_BEAM_REAL[i]
            axis_names = ['1', '2', '3']
            sign_str = '-' if e_beam[beam_idx] < 0 else ''
            beam_axis_str = f"{sign_str}{axis_names[beam_idx]}"

            K_i = K_joints[i]
            if K_i is not None:
                R_curr = T_flex[:3, :3]
                f6_world = np.concatenate([R_curr @ forces[i]["f_base"],
                                            R_curr @ forces[i]["n_base"]])
                try:
                    C_fem = np.linalg.inv(K_i)
                except np.linalg.LinAlgError:
                    C_fem = np.linalg.pinv(K_i)
                x_world = C_fem @ f6_world
                delta_j = R_curr.T @ x_world[:3]
                theta_j = R_curr.T @ x_world[3:]
                T_el_joint = transform_from_delta_theta(delta_j, theta_j)
            else:
                T_el_joint = np.eye(4)

            if L_beam > 1e-6:
                c_EA, c_GJ, c_EItrans1, c_EItrans2 = stiff_c[i]
                EA       = 1.0 / max(c_EA,       1e-12)
                GJ       = 1.0 / max(c_GJ,       1e-12)
                EItrans1 = 1.0 / max(c_EItrans1, 1e-12)
                EItrans2 = 1.0 / max(c_EItrans2, 1e-12)

                K_link = build_K_tip_direct(EA, GJ, EItrans1, EItrans2, L_beam, beam_axis_str)
                try:
                    C_link = np.linalg.inv(K_link)
                except (np.linalg.LinAlgError, TypeError):
                    C_link = np.linalg.pinv(K_link) if K_link is not None else np.zeros((6, 6))

                f_tip_loc  = forces[i]["f_tip"]
                n_tip_loc  = forces[i]["n_tip"]
                f_grav_loc = forces[i]["f_grav"]

                a_com      = float(np.dot(R_COM_LOCAL_LINK[i], e_beam))
                ratio      = np.clip(np.abs(a_com) / L_beam, 0.0, 1.0)
                x          = ratio * L_beam

                f_grav_axial = np.dot(f_grav_loc, e_beam) * e_beam
                f_grav_trans = f_grav_loc - f_grav_axial

                f_tot_tip = f_tip_loc + f_grav_axial * ratio
                n_tot_tip = n_tip_loc.copy()

                EI_map = {'EItrans1': EItrans1, 'EItrans2': EItrans2}
                for (t_idx, r_idx, ei_name) in _bending_pairs(beam_axis_str):
                    F = f_grav_trans[t_idx]
                    EI = EI_map[ei_name]
                    if abs(F) < 1e-12 or EI <= 0:
                        continue
                    K_sub = K_link[np.ix_([t_idx, r_idx], [t_idx, r_idx])]
                    off_diag_sign = np.sign(K_sub[0, 1])
                    w_target     = F * x**2 * (3 * L_beam - x) / (6 * EI)
                    theta_target = off_diag_sign * F * x**2 / (2 * EI)

                    F_eq, M_eq = K_sub @ np.array([w_target, theta_target])

                    f_tot_tip[t_idx] += F_eq
                    n_tot_tip[r_idx - 3] -= M_eq

                W_tip = np.concatenate([f_tot_tip, n_tot_tip])
                disp_full = C_link @ W_tip
                T_el_link_full = transform_from_delta_theta(disp_full[0:3], disp_full[3:6])
            else:
                T_el_link_full = np.eye(4)

            if L_beam > 1e-6:
                if i in LINK_SPLIT_MAP:
                    axis_local = E_BEAM1[i] / np.linalg.norm(E_BEAM1[i])
                    T_split = _pure_translation(axis_local * L_beam)
                    T_flex = T_flex @ T_el_joint @ T_r @ T_split @ T_el_link_full
                    T_local_new.append(T_el_joint @ T_r @ T_split @ T_el_link_full)
                else:
                    T_flex = T_flex @ T_el_joint @ T_r @ T_el_link_full
                    T_local_new.append(T_el_joint @ T_r @ T_el_link_full)
            else:
                T_flex = T_flex @ T_el_joint @ T_r
                T_local_new.append(T_el_joint @ T_r)

            T_actual_new.append(T_flex.copy())

            if i == n_local - 1:
                T_flex = T_flex @ T_TOOL_FOR_PAYLOAD

            joint_frames[i] = T_flex.copy()

        tip_pos = T_flex[:3, 3]
        tip_R = T_flex[:3, :3]
        if prev_tip_pos is not None:
            error_pos = np.linalg.norm(tip_pos - prev_tip_pos)
            error_or = np.linalg.norm(rotation_matrix_to_rotvec(tip_R @ prev_tip_R.T))
            if DEBUG_ELASTIC_LOOP:
                print(f"    [elastic it={it}] err_pos={error_pos:.6e}  err_or={error_or:.6e}")
            if error_pos < tol_pos and error_or < tol_rad:
                break
        prev_tip_pos = tip_pos.copy()
        prev_tip_R = tip_R
        T_actual_current = T_actual_new
        T_local_current = T_local_new

    return T_flex, joint_frames


def split_params_elastic(b):
    """[a | alpha | d | theta | (c_EA,c_GJ,c_EItrans1,c_EItrans2) per giunto] -> tuple."""
    n_local = config.n_joints
    a      = b[0:n_local]
    alpha  = b[n_local:2*n_local]
    d      = b[2*n_local:3*n_local]
    theta  = b[3*n_local:4*n_local]
    stiff_c = np.asarray(b[4*n_local:8*n_local]).reshape(n_local, 4)
    return a, alpha, d, theta, stiff_c


def fkine_custom_params(q_raw, params):
    """FK elastica completa: params = [a(n)|alpha(n)|d(n)|theta(n)|stiff_c(4n)]."""
    a, alpha, d, theta, stiff_c = split_params_elastic(params)
    T_local, dh_used, q_eff = compute_rigid_frames_dh(q_raw, a, alpha, d, theta)
    T_actual_placeholder = [config.T_base.copy()] * (config.n_joints + 1)
    T, joint_frames = forward_elastic_chain(T_local, T_actual_placeholder, L_BEAM_REAL,
                                             dh_used, q_eff, stiff_c)
    return T, joint_frames


# =============================================================================
# Vettore parametri nominali: 4n geometrici (fissi) + 4n di elasticita'
# =============================================================================
nominal_params_rigid = np.concatenate([a_n, alpha_n, d_n, theta_offset])

c_links_nominal = np.column_stack([
    EA_LIST,
    GJ_LIST,
    EITRANS1_LIST,
    EITRANS2_LIST
]).ravel()

nominal_params = np.concatenate([nominal_params_rigid, c_links_nominal])

n_params_rigid       = len(nominal_params_rigid)          # 4n
n_params_compliance  = len(c_links_nominal)                # 4n
n_params             = len(nominal_params)                 # 8n
compliance_start     = n_params_rigid
compliance_cols_all  = np.arange(compliance_start, n_params)   # colonne di sola elasticita'

param_labels = (
    [f"a{i+1}"      for i in range(n)] +
    [f"alpha{i+1}"  for i in range(n)] +
    [f"d{i+1}"      for i in range(n)] +
    [f"offset{i+1}" for i in range(n)]
)
for i in range(n):
    param_labels.append(f"c_EA{i+1}")
    param_labels.append(f"c_GJ{i+1}")
    param_labels.append(f"c_EItrans1_{i+1}")
    param_labels.append(f"c_EItrans2_{i+1}")

print(f"\n[INFO] TASK_DIM              = {TASK_DIM}")
print(f"[INFO] N giunti               = {n}")
print(f"[INFO] Parametri geometrici   = {n_params_rigid} (fissi ai valori nominali)")
print(f"[INFO] Parametri elasticita'  = {n_params_compliance} (oggetto dell'analisi)")


# =============================================================================
# Jacobiano numerico RISPETTO ALLA SOLA ELASTICITA'
# =============================================================================
def _step_for_compliance(value, eps_compliance=1e-11, floor_compliance=1e-12):
    return max(abs(value) * eps_compliance, floor_compliance)


def numeric_jacobian_compliance(q, params, selected_cols, config):
    """
    Jacobiano numerico rispetto alle sole 4n colonne di compliance
    (c_EA, c_GJ, c_EItrans1, c_EItrans2 per giunto). I parametri geometrici
    DH restano fissi ai valori nominali; la FK usata e' quella elastica
    completa (fkine_custom_params), quindi la sensibilita' misurata e'
    l'effetto reale della cedevolezza sulla posa del TCP.
    """
    params = np.asarray(params, dtype=float)

    T0, _ = fkine_custom_params(q, params)
    R0 = T0[:3, :3]
    p0 = T0[:3, 3]

    J_red = np.zeros((TASK_DIM, len(selected_cols)))

    for j, col in enumerate(selected_cols):
        if col < compliance_start:
            raise ValueError(
                f"Colonna {col} non e' un parametro di elasticita' "
                f"(range valido: [{compliance_start}, {n_params}))."
            )

        params_p = params.copy()
        delta_use = _step_for_compliance(params_p[col])
        params_p[col] += delta_use

        # Link cilindrici: EItrans1 e EItrans2 sono vincolati uguali,
        # quindi vanno perturbati insieme (stessa convenzione usata in
        # calibration_joint_bernoulli_dh.py / _numeric_jacobian).
        k_local = col - compliance_start
        link = k_local // 4
        k = k_local % 4
        if link in CYLINDRICAL_LINKS and k in (2, 3):
            idx1 = compliance_start + 4 * link + 2
            idx2 = compliance_start + 4 * link + 3
            params_p[idx1] += delta_use
            params_p[idx2] += delta_use

        Tp, _ = fkine_custom_params(q, params_p)

        pos_deriv = (Tp[:3, 3] - p0) / delta_use

        if TASK_DIM == 3:
            J_red[:, j] = pos_deriv
        else:
            R_err = Tp[:3, :3] @ R0.T
            rot_diff = rotation_matrix_to_rotvec(R_err)
            rot_deriv = rot_diff / delta_use

            J_red[:3, j] = pos_deriv
            J_red[3:, j] = rot_deriv

    return J_red


# =============================================================================
# Cache-aware observability index (indice O1)
# =============================================================================
def build_J_from_cache(poses, cache):
    key = lambda q: tuple(np.round(q, 8))
    return np.vstack([cache[key(q)] for q in poses]).astype(np.float32)


def compute_O1_from_cache(poses, cache):
    m_local = len(poses)
    J = build_J_from_cache(poses, cache)
    try:
        _, S, _ = np.linalg.svd(J, full_matrices=False)
        S_nz = S[S > 1e-8]
        if len(S_nz) == 0:
            return -np.inf
        return float((np.prod(S_nz)) ** (1.0 / len(S_nz)) / np.sqrt(m_local))
    except np.linalg.LinAlgError:
        return -np.inf


def build_jacobian_cache(pool, nominal_params, selected_indices, config):
    cache = {}
    key = lambda q: tuple(np.round(q, 8))
    print(f"  Precalcolo cache: {len(pool)} Jacobiani (elasticita')...")
    for i, q in enumerate(pool):
        cache[key(q)] = numeric_jacobian_compliance(
            q, nominal_params, selected_indices, config
        ).astype(np.float32)
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(pool)}")
    print("  Cache pronta.")
    return cache


def build_indexed_cache(pool, cache):
    key = lambda q: tuple(np.round(q, 8))
    key2idx = {key(q): i for i, q in enumerate(pool)}
    all_J = np.stack([cache[key(q)] for q in pool], axis=0)  # (n_pool, TASK_DIM, n_params_sel)
    return all_J, key2idx


def poses_to_indices(poses, key2idx):
    key = lambda q: tuple(np.round(q, 8))
    return np.array([key2idx[key(q)] for q in poses], dtype=np.int64)


def compute_O1_batch(all_J, idx_matrix, m):
    J_stack = all_J[idx_matrix]
    n_cand, n_poses, task_dim, n_params_sel = J_stack.shape
    J_stack = J_stack.reshape(n_cand, n_poses * task_dim, n_params_sel)

    S = np.linalg.svd(J_stack, full_matrices=False, compute_uv=False)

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
    n_g = len(gamma_idx)
    idx_matrix = np.array([np.delete(gamma_idx, i) for i in range(n_g)])
    O1_all = compute_O1_batch(all_J, idx_matrix, m)
    best_pos = np.argmax(O1_all)
    return idx_matrix[best_pos], gamma_idx[best_pos]


def optimize_observability(joint_angles_pool, nominal_params, m, selected_indices,
                           config=config,
                           k_init=50, k_min=1, max_iter=50, patience=7,
                           early_stop_patience=14, max_while=200):

    cache = build_jacobian_cache(joint_angles_pool, nominal_params, selected_indices, config)
    all_J, key2idx = build_indexed_cache(joint_angles_pool, cache)

    Omega = [q.copy() for q in joint_angles_pool]
    Omega_idx = np.arange(len(Omega))
    gamma_m = random.sample(Omega, m)
    gamma_idx = poses_to_indices(gamma_m, key2idx)

    O_best     = compute_O1_batch(all_J, gamma_idx[None, :], m)[0]
    gamma_best_idx = gamma_idx.copy()
    history       = [O_best]
    history_curr  = [O_best]
    k, no_improve = k_init, 0

    for it in range(max_iter):
        print(it)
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

    gamma_best = [Omega[i] for i in gamma_best_idx]
    return gamma_best, O_best, history, history_curr, cache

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
# Analisi di identificabilita' (SVD)
# =============================================================================
def analyze_identifiability(J_scaled, col_norms, relative_threshold=1e-12):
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


def plot_identifiability(magnitudes, variances, selected_indices=None):
    if selected_indices is not None:
        labels = [param_labels[i] for i in selected_indices]
    else:
        labels = param_labels[compliance_start:compliance_start + len(magnitudes)]

    indices = np.arange(len(magnitudes))

    plt.figure(figsize=(16, 6))

    plt.subplot(1, 2, 1)
    plt.bar(indices, magnitudes, color='steelblue')
    plt.xticks(indices, labels, rotation=45, ha="right")
    plt.title("Magnitude of Elastic Parameters")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.bar(indices, variances, color='darkorange')
    plt.xticks(indices, labels, rotation=45, ha="right")
    plt.title("Variance of Elastic Parameters")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# =============================================================================
# Caricamento pose dal CSV + FK elastica
# =============================================================================
poses = []
joint_angles_list = []

print("Generating poses (elastic FK)...\n")

csv_filename = "input_selection_300.csv"
df = pd.read_csv(csv_filename, index_col="id")
print(f"Loaded {len(df)} poses from '{csv_filename}'")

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

assert all(col in df.columns for col in required_cols), (
    f"Errore! Colonne del CSV non corrispondenti.\n"
    f"Attese dal config: {required_cols}\n"
    f"Presenti nel CSV:   {list(df.columns)}"
)

raw_data = df[required_cols].to_numpy()
is_rotational = np.array([j_type == "R" for j_type in config.joint_type])
conversion_factors = np.where(is_rotational, np.pi / 180.0, 1.0)
joint_angles_array = raw_data * conversion_factors

print(f"Shape finale della matrice dei giunti: {joint_angles_array.shape}")

poses = []
for q in joint_angles_array:
    T, _ = fkine_custom_params(q, nominal_params)
    poses.append(T[:3, 3])
poses = np.vstack(poses)

print(f"Generated {len(poses)} valid poses.")


# =============================================================================
# Jacobiano di identificazione (SOLO elasticita')
# =============================================================================
import matplotlib.pyplot as plt

# =============================================================================
# 1. SETUP INIZIALE E COSTRUZIONE JACOBIANO COMPLIANCE
# =============================================================================
N_poses = len(joint_angles_array)

J_total_array = np.empty((TASK_DIM * N_poses, n_params_compliance), dtype=np.float32)

for i, q in enumerate(joint_angles_array):
    J_q = numeric_jacobian_compliance(q, nominal_params, compliance_cols_all, config)
    J_total_array[TASK_DIM*i : TASK_DIM*(i+1), :] = J_q

J_identification_tmp = J_total_array
J_identification_raw = J_identification_tmp

current_row = 0

for k in range(len(joint_angles_list)):
    # 1. Dividiamo SOLO la posizione dell'End Effector (le prime 3 righe di questo passo) per il reach
    J_identification_tmp[current_row : current_row + 3, :] /= 5.9
    
    # Avanziamo oltre il blocco EE (se TASK_DIM=6, le tre righe di rotazione rimangono intatte)
    current_row += TASK_DIM

# Preconditioning per colonna
col_norms = np.linalg.norm(J_identification_raw, axis=0)
col_norms[col_norms == 0] = 1.0
H = np.diag(1.0 / col_norms)
J_identification = J_identification_tmp @ H

magnitudes, variances, rank, S, cond_num = analyze_identifiability(J_identification, col_norms)

print("\n================ IDENTIFICATION JACOBIAN (ELASTICITA') ================")
print(f"Condition number: {cond_num:.2e}")
print(f"Effective rank  : {rank}")

plot_identifiability(magnitudes, variances)

# =============================================================================
# 2. SOGLIE E SELEZIONE AUTOMATICA/MANUALE INIZIALE
# =============================================================================
print("\n---------------- THRESHOLD SELECTION ----------------")
input_mag = input("Inserisci la soglia per MAGNITUDE [Default: 1]: ").strip()
threshold_mag = float(input_mag) if input_mag else 1.0

input_var = input("Inserisci la soglia per VARIANCE  [Default: 10]: ").strip()
threshold_var = float(input_var) if input_var else 10.0

print(f"\nApplicando le soglie: Magnitude < {threshold_mag} & Variance < {threshold_var}")

selected_mask  = (magnitudes > threshold_mag) & (variances < threshold_var)
selected_local = np.where(selected_mask)[0]                 # indice locale (0..4n-1) nel blocco elasticita'
selected_indices = compliance_start + selected_local        # indice globale nel vettore nominal_params

print(f"Parametri selezionati: {len(selected_indices)} su {len(magnitudes)}")

# Manual parameter inclusion (Multiple)
print("\n---------------- MANUAL PARAMETERS INCLUSION ----------------")
print("Inserisci gli indici LOCALI (0-based, stesso ordine del grafico:")
print("c_EA1, c_GJ1, c_EItrans1_1, c_EItrans2_1, c_EA2, ...) da includere forzatamente.")
print("Puoi inserire numeri singoli o separati da virgola (es: 2, 5, 9).")
input_indices = input("Indici locali [Premi INVIO per nessuna aggiunta]: ").strip()

indices_to_add_local = []
if input_indices:
    for item in input_indices.split(","):
        item = item.strip()
        if item:
            try:
                indices_to_add_local.append(int(item))
            except ValueError:
                print(f"'{item}' non e' un numero valido e verra' ignorato.")

indices_to_add_local = list(set(indices_to_add_local))

nuovi_aggiunti = []
for idx_local in indices_to_add_local:
    if not (0 <= idx_local < n_params_compliance):
        print(f"Indice locale {idx_local} fuori range [0, {n_params_compliance}); ignorato.")
        continue
    idx_global = compliance_start + idx_local
    if idx_global not in selected_indices:
        selected_indices = np.append(selected_indices, idx_global)
        nuovi_aggiunti.append(idx_local)

if nuovi_aggiunti:
    selected_indices = np.sort(selected_indices)
    print(f"Indici locali aggiunti manualmente: {nuovi_aggiunti}")
else:
    print("Nessun nuovo indice aggiunto (tutti quelli inseriti erano gia' presenti, non validi o fuori range).")

selected_labels = [param_labels[i] for i in selected_indices]

print(f"Indici globali selezionati finali: {selected_indices.tolist()}")
print("Selected labels                     :", selected_labels)

# =============================================================================
# 3. ANALISI CORRELAZIONE INIZIALE GLOBALE
# =============================================================================
U, S, Vh = np.linalg.svd(J_identification, full_matrices=False)
V = Vh.T
corr_matrix_svd = np.corrcoef(J_identification, rowvar=False)

corr_labels = param_labels[compliance_start:compliance_start + n_params_compliance]

plt.figure(figsize=(10, 8))
plt.imshow(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Correlation coefficient")
plt.xticks(np.arange(len(corr_labels)), corr_labels, rotation=90)
plt.yticks(np.arange(len(corr_labels)), corr_labels)
plt.title("Elastic Parameter Correlation Matrix from SVD")
plt.tight_layout()
plt.show()

print("\n================ STRONGLY CORRELATED PARAMETERS (|corr| > 0.9) ================")
strong_corr = np.where(np.abs(corr_matrix_svd) > 0.9)
for i, j in zip(*strong_corr):
    if i < j:
        print(f"{corr_labels[i]} <-> {corr_labels[j]} : corr = {corr_matrix_svd[i,j]:.2f}")

# =============================================================================
# 4. CICLO INTERATTIVO DI RAFFINAMENTO E RIDUZIONE (Resta)
# =============================================================================
Resta = True
while Resta:
    # Definizione corretta della sottomatrice ridotta basata sugli indici globali attuali
    selected_local_final = selected_indices - compliance_start
    J_reduced = J_identification[:, selected_local_final]
    selected_labels = [param_labels[i] for i in selected_indices]
    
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

    # --- Calcolo del sistema ridotto (Tabella Varianze e Alert) ---
    col_norms_reduced = col_norms[selected_local_final]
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
                try:
                    idx_g = int(item)
                    indices_to_remove.append(idx_g)
                except ValueError:
                    print(f"⚠️ '{item}' non riconosciuto.")

    # Rimozione definitiva
    if indices_to_remove:
        rimossi_effettivi = [idx for idx in indices_to_remove if idx in selected_indices]
        selected_indices = np.array([idx for idx in selected_indices if idx not in rimossi_effettivi])
        selected_indices = np.sort(selected_indices)
        if rimossi_effettivi:
            print(f"❌ Rimossi dal sistema: {[param_labels[i] for i in rimossi_effettivi]} (Indici globali: {rimossi_effettivi})")
        else:
            print("ℹ️ Nessun indice valido tra quelli specificati apparteneva alla lista corrente.")
    else:
        print("ℹ️ Nessuna rimozione ulteriore effettuata.")

    # =============================================================================
    # ANALISI FINALE POST-PULIZIA NEL CICLO
    # =============================================================================
    selected_local_final = selected_indices - compliance_start
    J_reduced = J_identification[:, selected_local_final]
    col_norms_reduced = col_norms[selected_local_final]
    magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(J_reduced, col_norms_reduced)

    selected_labels = [param_labels[i] for i in selected_indices]

    print("\n===== VALUTAZIONE FINALE DEL SISTEMA DEPURATO =====")
    print(f"Matrice Finale Shape : {J_reduced.shape}")
    print(f"Numero di Condizionamento Finale: {cond_r:.2e}")
    print(f"Rango Finale         : {rank_r}")
    print("Indici finali selezionati:", selected_indices)
    print("Parametri finali selezionati:", selected_labels)

    try:
        plot_identifiability(magn_r, var_r, selected_indices=selected_indices)
    except TypeError:
        plot_identifiability(magn_r, var_r, title_suffix="(Reduced)")

    input_resta = input("Vuoi continuare a eliminare parametri? scrivi si o no: ").strip().lower()

    if input_resta == "si":
        Resta = True
    elif input_resta == "no":
        Resta = False



# =============================================================================
# Visualization - all poses
# =============================================================================
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(poses[:, 0], poses[:, 1], poses[:, 2], c='b', s=20)
ax.set_title(f"{len(poses)} TCP Poses")
ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
plt.show()

# =============================================================================
# Observability optimization
# =============================================================================
gamma_best, O_best, history, history_curr, cache = optimize_observability(
    joint_angles_array, nominal_params, m, selected_indices, config
)

print("\nOptimized subset of poses selected.")
print(f"Best observability index O1: {O_best:.6f}")

# =============================================================================
# logdet(J'J) del set finale
# =============================================================================
all_J_final, key2idx_final = build_indexed_cache(joint_angles_array, cache)
gamma_best_idx_final = poses_to_indices(gamma_best, key2idx_final)

J_final_for_logdet = all_J_final[gamma_best_idx_final].reshape(-1, all_J_final.shape[-1])
JTJ_final = J_final_for_logdet.T @ J_final_for_logdet
sign_logdet, logdet_JTJ_final = np.linalg.slogdet(JTJ_final)
logdet_JTJ_final = float(logdet_JTJ_final) if sign_logdet > 0 else float('-inf')

print(f"logdet(J'J) del set finale : {logdet_JTJ_final:.4f}")


# =============================================================================
# Save optimized joint angles with dynamic type check
# =============================================================================
opt_joint_angles_raw = np.stack(gamma_best)
num_joints = opt_joint_angles_raw.shape[1]

opt_joint_angles_final = opt_joint_angles_raw.copy()

for i in range(num_joints):
    if config.joint_type[i] == "R":
        opt_joint_angles_final[:, i] = np.degrees(opt_joint_angles_raw[:, i])
    else:
        pass

opt_joints_df = pd.DataFrame(
    opt_joint_angles_final,
    columns=[f"q{i+1}" for i in range(num_joints)]
)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
opt_joints_filename = f"optimized_joint_angles_{timestamp}.csv"
opt_joints_df.to_csv(opt_joints_filename, index=False)

print(f"File salvato: {opt_joints_filename}")

# =============================================================================
# Plot O1 evolution
# =============================================================================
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

# =============================================================================
# Visualization - optimized subset (FK elastica)
# =============================================================================
optimized_positions = np.array([
    fkine_custom_params(q, nominal_params)[0][:3, 3]
    for q in gamma_best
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

# =============================================================================
# Save O1 history
# =============================================================================
history_df = pd.DataFrame({"Best_O1": history_best, "Current_O1": history_curr})
history_df["logdet_JTJ_final"] = logdet_JTJ_final
history_filename = f"observability_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
history_df.to_csv(history_filename, index=True)
print(f"Saved observability evolution to '{history_filename}'")

# =============================================================================
# Plot optimized joint angles
# =============================================================================
joint_labels = [rf'$\theta_{i+1}$' for i in range(n)]
gamma_array  = np.array(gamma_best)

fig, axes = plt.subplots(n, 1, figsize=(10, 2*n), sharex=True)
for i in range(n):
    is_rot = (config.joint_type[i] == "R")
    data_to_plot = np.degrees(gamma_array[:, i]) if is_rot else gamma_array[:, i]
    axes[i].scatter(range(len(gamma_array)), data_to_plot, marker='x')
    unit = "[deg]" if is_rot else "[m]"
    axes[i].set_ylabel(f"{joint_labels[i]} {unit}")
axes[-1].set_xlabel("Optimized pose index")
plt.tight_layout()
plt.show()

# =============================================================================
# Final Analysis of Optimized Subset
# =============================================================================
J_final_opt = np.vstack([
    numeric_jacobian_compliance(q, nominal_params, selected_indices, config)
    for q in gamma_best
])

_, S_final, _ = np.linalg.svd(J_final_opt, full_matrices=False)
cond_final = S_final[0] / S_final[-1] if S_final[-1] > 1e-12 else np.inf

print("\n================ FINAL OPTIMIZATION RESULTS ================")
print(f"Number of optimized poses : {len(gamma_best)}")
print(f"Final Condition Number    : {cond_final:.4e}")
print(f"Final Observability (O1)  : {O_best:.6f}")
print(f"Final logdet(J'J)         : {logdet_JTJ_final:.4f}")
print("============================================================\n")