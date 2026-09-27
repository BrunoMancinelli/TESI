"""
simulate_elastic_poses.py
==========================
Pipeline di generazione pose sintetiche TCP + letture accelerometriche
a META' link, basata su:
  - parametri DH "reali" (nominali + tolleranze di fabbricazione)
  - flessibilita' di giunto (matrici di rigidezza 6x6 da FEM, K_joints)
  - flessibilita' di link (matrice di rigidezza matriciale 6x6, K_link)
"""

import os
import numpy as np
import pandas as pd
from robot_config_1 import planar_hyrman1
from scipy.spatial.transform import Rotation as R_tool

config = planar_hyrman1
N = config.n_joints

# =============================================================================
# 1. DATI FISICI DEL ROBOT
# =============================================================================
ROBOT_MASSES = {
    "link1": 100.0,
    "link2": 100.0,
    "link3": 100.0,
    "link4": 100.0,
    "link5": 100.0,
    "link6": 100.0,
    "link7": 100.0,
    "link8": 100.0,
    "link9": 100.0,
    "link10": 100.0,
    "link11": 100.0,
    "link12": 100.0,
}
ROBOT_MASSES1 = {
    "link1": 1265.0*0.1,
    "link2": 194.0,
    "link3": 194.0,
    "link4": 194.0,
    "link5": 187.0,
    "link6": 155.0,
    "link7": 96.0,
    "link8": 97.0,
    "link9": 101.0,
    "link10": 100.0,
    "link11": 47.0,
    "link12": 21.0,
}
#MASSES = [100.0] * N
MASSES = list(ROBOT_MASSES1.values())

G_WORLD = np.array([0.0, 0.0, -9.81])   

L_BEAM_REAL = [
    0.480, 0.750, 0.750, 0.750, 0.650, 0.293,
    0.327, 0.753, 0.0, 0.2797+0.05, 0.29, 0.173,
]
L_BEAM_REAL = config.L_BEAM_REAL

'''R_COM_LOCAL = [
    np.array([0.0,    -0.04,    0]),
    np.array([-0.56,   0.0,   0.0  ]),
    np.array([-0.56,  0.0,    0.0  ]),
    np.array([-0.56,  0.0,    0.0  ]),
    np.array([-0.47,  0.0,    0.0  ]),
    np.array([0., 0.0,    0.211  ]),
    np.array([0.0,   0,    -0.1 ]),
    np.array([0.0,   0,  0.288  ]),
    np.array([0.0,   0.0,    -0.5067]),
    np.array([0.0,   -0.106,   0]),
    np.array([0.0,   0,  0.270  ]),
    np.array([0.0,   0.0,   -0.05]),
]'''
#distanza rispetto a rif piu vicino
R_COM_LOCAL = [
        np.array([0.0,    -0.04,    0.0]),      # 0.04
        np.array([-0.190,   0.0,     0.0]),      # 0.56
        np.array([-0.190,   0.0,     0.0]),      # 0.56
        np.array([-0.190,   0.0,     0.0]),      # 0.56
        np.array([-0.180,   0.0,     0.0]),      # 0.47
        np.array([0.0,     0.0,     -0.082]),    # 0.211
        np.array([0.0,     0.01,    0]),    # 0.317
        np.array([0.0,     0.0,     -0.465]),    # 0.288
        np.array([0.0,     0.0,    0]),    # 0,0,-0.106
        np.array([0.0,    0.106,   0.0]),      # 0.194
        np.array([0.0,     0.0,     -0.02]),    # 0.27
        np.array([0.0,     0.0,    -0.05]),    # 0.168
    ]
#distanza com da base link, da usare per ratio
R_COM_LOCAL_LINK = [
        np.array([0.0,    0.04,    0.0]),      # 0.04
        np.array([0.56,   0.0,     0.0]),      # 0.56
        np.array([0.56,   0.0,     0.0]),      # 0.56
        np.array([0.56,   0.0,     0.0]),      # 0.56
        np.array([0.47,   0.0,     0.0]),      # 0.47
        np.array([0.0,     0.0,     0.211]),    # 0.211
        np.array([0.0,     0.317,    0]),    # 0.317
        np.array([0.0,     0.0,     0.288]),    # 0.288
        np.array([0.0,     0.0,    0]),    #0,0, 0.576
        np.array([0.0,    0.194,   0.0]),      # 0.194
        np.array([0.0,     0.0,     0.270]),    # 0.27
        np.array([0.0,     0.0,    0.168]),    # 0.168
    ]
R_COM_LOCAL = config.R_COM_LOCAL
R_COM_LOCAL_LINK = config.R_COM_LOCAL_LINK
E_BEAM = [
    np.array([ 0.0, 1,  0]),
    np.array([1,   0.0, 0.0]),
    np.array([1,   0.0, 0.0]),
    np.array([1,   0.0, 0.0]),
    np.array([1,   0.0, 0.0]),
    np.array([ 0.,  0.0, 1]),
    np.array([ 0.0, -1,   0]),
    np.array([ 0.0, 0,   1]),
    np.array([ 0.0, 0.0, 1]),
    np.array([ 0.0, -1,  0]),
    np.array([ 0.0, 0,   1]),
    np.array([ 0.0, 0.0, 1]),
]

E_BEAM1 = [
    np.array([ 0.0, -1,  0]),
    np.array([-1,   0.0, 0.0]),
    np.array([-1,   0.0, 0.0]),
    np.array([-1,   0.0, 0.0]),
    np.array([-1,   0.0, 0.0]),
    np.array([ 0.,  0.0, 1]),
    np.array([ 0.0, 1,   0]),
    np.array([ 0.0, 0,   1]),
    np.array([ 0.0, 0.0, -1]),
    np.array([ 0.0, -1,  0]),
    np.array([ 0.0, 0,   1]),
    np.array([ 0.0, 0.0, -1]),
]
E_BEAM = config.link_beam_axis_real
E_BEAAM1 = config.link_beam_axis_split
# Rigidezze Elastiche dei Link per ciascun link i (vettori di lunghezza N)
# Impostate a valori di default (da calibrare/assegnare)

EA_LIST = [1e10] * 6 + [0] * (N - 6)
#EA_LIST[9] = 1e8;

EA_LIST[0] = 1e10;
EA_LIST[8] = 0;
GJ_LIST       =  [1e17] * 6 + [1e17] * (N - 6)
GJ_LIST[0] = 1e17;
GJ_LIST[8] = 0;
#GJ_LIST[9] = 1e8;

EITRANS1_LIST =  [1e17] * 6 + [1e17] * (N - 6)
#EITRANS1_LIST[9] = 1e8;

EITRANS1_LIST[11] = 1e7;
EITRANS1_LIST[8] = 0;
EITRANS2_LIST =  [1e17] * 3 + [0] *( 3) + [1e17] * (N - 6)

EITRANS2_LIST[11] = 1e7;
EITRANS2_LIST[8] = 0;
#EITRANS2_LIST[9] = 1e8;

'''
EA_LIST = np.array([
    2.8828413284e+09, 2.7027027027e+09, 2.7027027027e+09, 2.7027027027e+09,
    1.8479847726e+09, 6.7001675042e+09, 3.6463081130e+09, 4.0202621211e+09,
    0.0,             2.1425663660e+09, 2.1269807508e+09, 1.3119227540e+09
])

GJ_LIST = np.array([
    3.8599606284e+07, 3.3806626099e+07, 3.3806626099e+07, 3.3806626099e+07,
    3.0199619485e+07, 1.1922077303e+08, 5.2968907251e+07, 7.0921985816e+07,
    0.0,             1.5511571632e+07, 7.9264426126e+06, 4.3929010719e+06
])

EITRANS1_LIST = np.array([
    4.6509464676e+07, 4.3603383623e+07, 4.3603383623e+07, 4.3603383623e+07,
    5.5438518683e+07, 1.5695630337e+08, 6.9735006974e+07, 9.3370681606e+07,
    0.0,             2.0421499755e+07, 1.0435472257e+07, 5.7833555029e+06
])

EITRANS2_LIST = np.array([
    5.5352596037e+07, 4.5607954027e+07, 4.5607954027e+07, 4.5607954027e+07,
    2.4640252316e+07, 1.5695630337e+08, 6.9735006974e+07, 9.3370681606e+07,
    0.0,             2.0421499755e+07, 1.0435472257e+07, 5.7833555029e+06
])
'''
def convert_K_to_SI(K_mm):
    """N/mm, N, N*mm/rad (FEM) -> N/m, N, N*m/rad (SI)."""
    K_si = K_mm.copy()
    K_si[0:3, 0:3] *= 1e3
    K_si[0:3, 3:6] *= 1.0
    K_si[3:6, 0:3] *= 1.0
    K_si[3:6, 3:6] *= 1e-3
    return K_si

K_GIUNTO_2 = convert_K_to_SI(np.array([
    [ 2616583,      -206,      2822,     -10852,   28733129,    -26432    ],
    [    -206,    498876,      -1.7,   -5128500,        432, -1445463368  ],
    [    2822,      -1.7,    269380,      58994,  155251219,      11023  ],
    [  -10852, -5128500,     58994, 48561788283,    1073416,  1511067229 ],
    [28733129,      432, 155251219,    1073416, 209711897174,    9370347 ],
    [  -26432,-1445463368,  11023, 1511067229,    9370347, 87735550333   ]
], dtype=float))

K_joints = [None] + [None for _ in range(N - 1)]
ACCEL_LINK_INDICES = [1, 2, 3, 4,]

# Coppie (link_sorgente -> link_a_valle) che condividono UN'UNICA riga DH.
# Caso concreto: Link6 ha a=d=0 (rotazione pura, frame5==frame6), ma fisicamente esiste
# un tratto reale di 293mm attribuito a link6; l'intero offset di 620mm che li separa e'
# accorpato nella riga DH di Link7 (d=620mm). Poiche' L_BEAM_REAL[5]+L_BEAM_REAL[6] == 0.620m
# (293+327mm), i due tratti sono la suddivisione fisica reale dello stesso segmento rigido.
# Lo split e' valido perche' rotazione e traslazione lungo LO STESSO asse commutano:
#   Rz(theta) @ Transz(d1+d2)  ==  Transz(d1) @ Rz(theta) @ Transz(d2)
# quindi si puo' spostare il primo tratto (d1) PRIMA della rotazione del giunto a valle
# senza alterare la cinematica rigida, inserendo la deflessione elastica nel punto fisico
# corretto invece che tutta accorpata a fine riga.
LINK_SPLIT_MAP = {5: 6, 7: 8, 9: 8, 10: 11}
#LINK_SPLIT_MAP = {}
def _pure_translation(vec):
    T = np.eye(4)
    T[:3, 3] = vec
    return T

# =============================================================================
# 2. TOLLERANZE E RUMORE
# =============================================================================
sigma_a       = 0.00
sigma_d       = 0.00
sigma_alpha   = np.deg2rad(0.0)
sigma_theta   = np.deg2rad(0.0)

sigma_pos_yz  = 0.000
sigma_pos_x   = 0.000
sigma_ang_deg = 0.0
sigma_accel   = 0.00

# =============================================================================
# 3. FUNZIONI GEOMETRICHE ED ELASTICHE
# =============================================================================
def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,        sa,       ca,      d],
        [0,         0,        0,      1]
    ])

def _skew_sym_rotation(omega):
    wx, wy, wz = omega
    return np.array([
        [1.0,  -wz,   wy],
        [wz,   1.0,  -wx],
        [-wy,   wx,  1.0]
    ])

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

def transform_from_delta_theta(delta, theta):
    T = np.eye(4)
    T[:3, 3] = delta
    
    # Rodrigues esatta con segno congruente al riferimento locale
    angle = np.linalg.norm(theta)
    if angle > 1e-12:
        T[:3, :3] = R_tool.from_rotvec(theta).as_matrix()
    else:
        T[:3, :3] = np.eye(3)
    return T

def matrix_to_euler(R):
    p = np.arctan2(-R[2, 0], np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    if np.abs(np.cos(p)) > 1e-6:
        w = np.arctan2(R[2, 1], R[2, 2])
        r = np.arctan2(R[1, 0], R[0, 0])
    else:
        w = np.arctan2(-R[1, 2], R[1, 1])
        r = 0.0
    return w, p, r

def add_measurement_noise(T, rng, sigma_pos_yz=0.0, sigma_pos_x=0.0, sigma_ang_deg=0.0):
    Tn = T.copy()
    noise_p = np.array([rng.normal(0, sigma_pos_x), *rng.normal(0, sigma_pos_yz, 2)])
    Tn[:3, 3] += noise_p

    sigma_ang = np.deg2rad(sigma_ang_deg)
    noise_w = rng.normal(0, sigma_ang, 3)
    angle = np.linalg.norm(noise_w)
    if angle > 1e-12:
        axis = noise_w / angle
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        R_noise = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        Tn[:3, :3] = Tn[:3, :3] @ R_noise
    return Tn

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

# =============================================================================
# 4. PREPROCESSING E CINEMATICA RIGIDA
# =============================================================================
def apply_joint_preprocessing(q_raw):
    q_eff = q_raw.copy()
    c = config.coupling
    if c.get("enabled", False) and c["type"] == "q2_plus_q1":
        q_eff[c["target"]] += q_eff[c["source"]]
    q_eff = np.array([-q_eff[i] if config.invert_joints[i] else q_eff[i]
                       for i in range(N)])
    return q_eff

def build_local_transforms(q_eff, params):
    a_p, alpha_p, d_p, th_p = (params[0:N], params[N:2 * N],
                                params[2 * N:3 * N], params[3 * N:4 * N])
    T_local, L_beams, dh_used, T_actual = [], [], [], []
    T_current = config.T_base.copy()
    for i in range(N):
        if config.joint_type[i] == "P":
            d_tot = d_p[i] + q_eff[i]
            theta_tot = th_p[i]
            #L_beam = max(0.0, abs(q_eff[i])) if config.link_guided_length[i] > 0 else abs(d_tot)
            L_beam = L_BEAM_REAL[i]
        else:
            d_tot = d_p[i]
            theta_tot = q_eff[i] + th_p[i]
            L_beam = L_BEAM_REAL[i]

        T_local.append(dh_transform(a_p[i], alpha_p[i], d_tot, theta_tot))
        L_beams.append(L_beam)
        dh_used.append((a_p[i], alpha_p[i], d_tot, theta_tot))
        T_current = T_current @ T_local[i]
        T_actual.append(T_current)

    return T_local, L_beams, dh_used,T_actual

USE_PAYLOAD = True
M_PAYLOAD = 72
R_COM_PAYLOAD_TOOL = np.array([0.0, 0.0, 0.0])
T_TOOL_FOR_PAYLOAD = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0.],
            [0, 0, 1, 0.],
            [0, 0, 0, 1]
    ])
def backward_static_forces(T_local, q, T_actual_override=None, T_local_override=None):
    n = config.n_joints

    # --- Costruzione della lista dei frame assoluti (0..n), analoga a
    # compute_rigid_frames() nella versione screw. T_local[j] è la
    # trasformata relativa j -> j+1 (già calcolata a monte, in
    # fkine_custom_params/forward_elastic_chain, con q e i parametri DH
    # correnti).
    T_actual_rigid = [config.T_base.copy()]
    T_cum = config.T_base.copy()
    for j in range(n):
        T_cum = T_cum @ T_local[j]
        T_actual_rigid.append(T_cum.copy())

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
    else:
        f_payload, n_payload = np.zeros(3), np.zeros(3)

    f_next, n_next = np.zeros(3), np.zeros(3)  # non usati per i = n-1, vedi sotto

    forces_at_links = {}

    for i in reversed(range(n)):
        R_iw = T_actual[i + 1][:3, :3]
        g_local = R_iw.T @ G_WORLD

        if i < n - 1:
            R_next = T_used[i + 1][:3, :3]
            f_tip = R_next @ f_next
            n_tip_rotated = R_next @ n_next
            if T_local_override is None:
                r_local = L_BEAM_REAL[i + 1] * E_BEAM[i + 1]
                r_transport_world = R_next @ r_local
            else:
                r_transport_world = T_used[i+1][:3, 3]

            n_tip = n_tip_rotated + np.cross(r_transport_world, f_tip)

        elif i == n - 1 and USE_PAYLOAD:
            # ultimo link: il payload e' gia' espresso nel frame n (la
            # flangia), che coincide con R_iw usato sopra per questo i,
            # quindi va applicato direttamente come tip-wrench, senza
            # ulteriore rotazione tramite T_used[i+1] (non esiste un
            # link n+1).
            f_tip = f_payload
            n_tip = n_payload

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
def backward_static_forces1(T_local, q_eff):
    f_next, n_next = np.zeros(3), np.zeros(3)
    forces = {}
    for i in reversed(range(N)):
        T_iw = config.T_base.copy()
        for j in range(i+1):
            T_iw = T_iw @ T_local[j]
        R_iw = T_iw[:3, :3]
        g_local = R_iw.T @ G_WORLD

        if i < N - 1:
            # 1. Rotazione della forza e del momento dal frame i+1 al frame i
            R_next = T_local[i+1][:3, :3]
            f_tip = R_next @ f_next
            n_tip_rotated = R_next @ n_next

            # 2. Braccio di trasporto reale nel riferimento del link
            r_local = L_BEAM_REAL[i+1] * E_BEAM[i+1]
           # print(f"L_beam_real {L_BEAM_REAL[i+1]}")
            
            r_transport_world = R_next @ r_local

            # 3. Momento di punta corretto con il teorema di trasporto
            n_tip = n_tip_rotated + np.cross(r_transport_world, f_tip)
        else:
            f_tip = np.zeros(3)
            n_tip = np.zeros(3)

        m_i = MASSES[i]
        r_com = R_COM_LOCAL[i]
        
        L_real = L_BEAM_REAL[i]
        e_beam = E_BEAM[i]

        f_base = f_tip + m_i * g_local
        
        # Momento alla base del link (n_tip include già il trasporto geometrico)
        n_base = n_tip + np.cross(r_com, m_i * g_local)

        forces[i] = {
            "f_tip": f_tip, "n_tip": n_tip,
            "f_grav": m_i * g_local, "r_com": r_com,
            "n_base": n_base, "f_base": f_base
        }
        f_next, n_next = f_base, n_base
    return forces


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

MAX_ITER_ELASTIC = 6
TOL_ELASTIC_POS = 1e-6
TOL_ELASTIC_RAD = 1e-6  
DEBUG_ELASTIC_LOOP = False  # metti True per stampare errore ad ogni iterazione elastica
DEBUG_LINK_DEFLECTION = False # metti True per stampare forze/K/deflessione per ogni link (solo it=0) 
# =============================================================================
# 5. RICOSTRUZIONE CATENA ELASTICA MATRICIALE
# =============================================================================
def forward_elastic_chain(T_local, T_actual,L_beams, dh_used, forces, 
                          Ea_list, Gj_list, EItrans1_list, EItrans2_list, q_eff,max_iter = MAX_ITER_ELASTIC, tol_pos = TOL_ELASTIC_POS,tol_rad = TOL_ELASTIC_RAD,
                          accel_link_indices=()):
    
    mid_frames = {}

    prev_tip_pos = None
    prev_tip_R = None
    T_actual_override = None
    T_actual_current = None
    T_local_current = None
    converged = False
    error_pos = None
    error_or = None
    for it in range(max(1,MAX_ITER_ELASTIC)):
        joint_frames = {}
        T_actual_new = [config.T_base.copy()]        
        T_local_new = []
        T_flex = config.T_base.copy()
        forces, T_local, T_actual = backward_static_forces(T_local,q_eff,T_actual_override=T_actual_current, T_local_override=T_local_current)        
        for i in range(N):
            T_r = T_local[i]
            R_r = T_r[:3, :3]
            a_i, alpha_i, d_tot, theta_tot = dh_used[i]

            # Se questo link e' il "target" di uno split (es. i=6, link7), il suo T_r nominale
            # contiene ANCHE il tratto fisicamente appartenente al link sorgente (i=5, link6).
            # Sottraiamo quel tratto dal parametro dominante prima di ricostruire T_r, cosi'
            # il resto della traslazione viene applicato qui SOLO per la parte reale di questo link.
            split_sources = [src for src, tgt in LINK_SPLIT_MAP.items() if tgt == i]
            if split_sources:
                # Somma di TUTTE le sorgenti che scaricano il loro tratto reale su questa riga DH
                # (es. link9: sia link8 (753mm, prima) sia link10 (279.7mm, dopo) sono accorpati
                # nella riga DH9). Essendo traslazioni pure lungo lo stesso asse, sono commutative
                # e si possono sottrarre insieme, indipendentemente dall'ordine fisico prima/dopo.
                L_prev = sum(L_BEAM_REAL[src] for src in split_sources)
                if abs(d_tot) > abs(a_i):
                    d_tot = d_tot - np.sign(d_tot) * L_prev
                else:
                    a_i = a_i - np.sign(a_i) * L_prev
                T_r = dh_transform(a_i, alpha_i, d_tot, theta_tot)
                R_r = T_r[:3, :3]

            e_beam = E_BEAM[i]
            beam_idx = int(np.argmax(np.abs(e_beam)))  # asse dominante per MODULO, non per valore con segno

            L_beam = L_BEAM_REAL[i]
            axis_names = ['1', '2', '3']
            sign_str = '-' if e_beam[beam_idx] < 0 else ''
            beam_axis_str = f"{sign_str}{axis_names[beam_idx]}"

            # 2. Deformazione Giunto i (Matrice FEM)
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

            # 3. Deformazione Link i tramite Matrice K e Riduzione Gravità
            if L_beam > 1e-6:
                K_link = build_K_tip_direct(
                    EA=Ea_list[i], 
                    GJ=Gj_list[i], 
                    EI_trans1=EItrans1_list[i], 
                    EI_trans2=EItrans2_list[i], 
                    L=L_beam, 
                    beam_axis=beam_axis_str
                )
                Diag = np.block([[T_actual[i][:3,:3], np.zeros((3,3))],
                    [np.zeros((3,3)),T_actual[i][:3,:3]]])
                #K_link_temp = Diag.T @ K_link @ Diag 
                try:
                    C_link = np.linalg.inv(K_link)
                except (np.linalg.LinAlgError, TypeError):
                    C_link = np.linalg.pinv(K_link) if K_link is not None else np.zeros((6, 6))

                f_tip_loc  = forces[i]["f_tip"]
                n_tip_loc  = forces[i]["n_tip"]
                f_grav_loc = forces[i]["f_grav"]
                r_com_loc  = forces[i]["r_com"]

                
                a_com      = float(np.dot(R_COM_LOCAL_LINK[i], e_beam))
                ratio      = np.clip(np.abs(a_com) / L_beam, 0.0, 1.0)
                x          = ratio * L_beam

                f_grav_axial = np.dot(f_grav_loc, e_beam) * e_beam
                f_grav_trans = f_grav_loc - f_grav_axial

                    # Contributo assiale: resta disaccoppiato, nessuna correzione serve
                f_tot_tip = f_tip_loc + f_grav_axial * ratio
                n_tot_tip = n_tip_loc.copy()*0
                f_tot_tip = 0*f_tip_loc 

                    # Contributo flessionale: forza + momento equivalenti calcolati
                    # insieme, risolvendo il sistema accoppiato 2x2 con la K reale
                    # del link, cosi' la correzione riproduce ESATTAMENTE sia lo
                    # spostamento che la rotazione del carico reale a distanza x
                    # dalla radice (invece di solo lo spostamento come prima).
                
                EI_map = {'EItrans1': EITRANS1_LIST[i], 'EItrans2': EITRANS2_LIST[i]}
                
                for (t_idx, r_idx, ei_name) in _bending_pairs(beam_axis_str):
                    F = f_grav_trans[t_idx]
                    
                    EI = EI_map[ei_name]
                    if abs(F) < 1e-12 or EI <= 0:
                        continue
                    #print("okkk")
                    K_sub = K_link[np.ix_([t_idx, r_idx], [t_idx, r_idx])]
                    off_diag_sign = np.sign(K_sub[0, 1])             
                    #print(f"F{f_grav_trans[t_idx]}")
                    #print(f"EI{EI}")
                    #print(f"ratio{np.clip(np.abs(a_com) / L_beam, 0.0, 1.0)}")
                    w_target     = F * x**2 * (3 * L_beam - x) / (6 * EI)
                    theta_target = -off_diag_sign * F * x**2 / (2 * EI)
                    #print(f"w_target{w_target}")
                    #print(f"theta_target{theta_target}")
                    F_eq, M_eq = K_sub @ np.array([w_target, theta_target])
                    #print(f"K_sub{K_sub}")
                    #print(f"f_eq{F_eq}")
                    #print(f"M_eq{M_eq}")
                    f_tot_tip[t_idx] += F_eq
                    n_tot_tip[r_idx-3] += M_eq
                    f_tot_tip_temp = f_tip_loc + f_grav_axial * ratio
                    #print(f"f_tot_tip{f_tot_tip}")
                    #print(f"f_top_tip_prima{f_tot_tip_temp[t_idx]}")
                    #print(f"n_top_tip{n_tot_tip[r_idx-3]}")
                    #print(f"n_top_tip_prima{n_tip_loc.copy()[r_idx-3]}")
                
                #f_tot_tip = f_tip_loc.copy() 
                #n_tot_tip = n_tip_loc.copy()
                W_tip = np.concatenate([f_tot_tip, n_tot_tip])
                disp_full = C_link @ W_tip    
                '''
                a_com      = float(np.dot(R_COM_LOCAL_LINK[i], e_beam))
            
                ratio      = np.clip(np.abs(a_com) / L_beam, 0.0, 1.0)
                    
                scale_flex = (ratio**2) * (1.5 - 0.5 * ratio)
                scale_lin  = ratio
                scale_rot  = ratio**2   

                f_grav_axial = np.dot(f_grav_loc, e_beam) * e_beam
                f_grav_trans = f_grav_loc - f_grav_axial
                # print(f"f_axial {f_grav_axial}")
                    #print(f"f_trans {f_grav_trans}")
                f_tot_tip = f_tip_loc + (f_grav_trans * scale_flex) + (f_grav_axial * scale_lin)
                n_tot_tip = n_tip_loc + (np.cross(r_com_loc, f_grav_loc) * scale_rot)
                tau_tip = np.cross(r_com_loc, f_grav_loc)
                # print(np.linalg.norm(np.cross(n_tip_loc, tau_tip)))
             
                W_tip = np.concatenate([f_tot_tip, n_tot_tip])

                disp_full = C_link @ W_tip    '''                  
                if i == 200:  # link7, l'unico con rigidezza
                    print(f"\n--- DEBUG link2 (i={i}) ---")
                    print(f"K_link =\n{K_link}")
                    print(f"W_tip (F,M) = {W_tip}")
                    print(f"disp_full (v,theta) = {disp_full}")
                    # formula chiusa mensola incastrata a monte, asse dominante = y (beam_axis='2')
                    F_y = W_tip[2]   # componente trasversale dominante (verifica quale indice è z locale)
                    M_x = W_tip[3]
                    L = L_beam
                    EI = EItrans1_list[i]  # o quello giusto per il piano coinvolto
                    v_atteso = F_y*L**3/(3*EI) + M_x*L**2/(2*EI)
                    th_atteso = F_y*L**2/(2*EI) + M_x*L/EI
                    print(f"atteso (mensola incastro a monte): v={v_atteso:.3e}  theta={th_atteso:.3e}")            
                T_el_link_full = transform_from_delta_theta(disp_full[0:3], disp_full[3:6])
            else:
                disp_full = np.zeros(6)
                T_el_link_full = np.eye(4)

            # 4. Terna a Metà Link (Accelerometro)

            if i in accel_link_indices:
                # Usiamo la deformazione elastica completa del link (senza tagliare a metà)
                delta_full = disp_full[0:3]
                theta_full = disp_full[3:6]
                T_el_link_full_pos = transform_from_delta_theta(delta_full, theta_full)

                # Posizioniamo il frame esattamente alla fine del tratto flesso reale
                if i in LINK_SPLIT_MAP:
                
                    axis_local = e_beam / np.linalg.norm(e_beam)
                    T_split = _pure_translation(axis_local * L_beam)
                    mid_frames[i] = T_flex @ T_el_joint @ T_r @ T_split @ T_el_link_full_pos
                else:

                    mid_frames[i] = T_flex @ T_el_joint @ T_r @ T_el_link_full_pos

            # 5. Composizione della catena: ogni contributo (giunto elastico, rigido, link elastico)
            # viene applicato SUBITO, nel punto in cui avviene fisicamente. Differire T_el_link_full
            # a un'iterazione successiva è scorretto perche' la composizione di trasformate omogenee
            # non e' commutativa: un T_r successivo (che puo' contenere una rotazione anche quando la
            # posizione resta invariata, es. giunto rotoidale a offset nullo) altererebbe il significato
            # fisico della deformazione differita.
            if L_beam > 1e-6:
                if i in LINK_SPLIT_MAP:
                    # Link "sorgente" di uno split: tra T_r (rotazione pura, a=d=0) e la deflessione
                    # elastica va inserito il tratto rigido virtuale reale (L_beam lungo e_beam),
                    # che il DH non modella qui perche' accorpato nella riga del link a valle.
                    axis_local = e_beam / np.linalg.norm(e_beam)
                    axis_local = E_BEAM1[i]/ np.linalg.norm(E_BEAM1[i])
                    T_split = _pure_translation(axis_local * L_beam)
                    T_flex = T_flex @ T_el_joint @ T_r @ T_split @ T_el_link_full
                    T_local_new.append(T_el_joint @ T_r @ T_split @ T_el_link_full)
                else:
                    T_flex = T_flex @ T_el_joint @ T_r @ T_el_link_full
                    T_local_new.append(T_el_joint @ T_r @ T_el_link_full)
            else:
                if i ==1:

                    print(f"T_R {T_r}")
                T_flex = T_flex @ T_el_joint @ T_r
                T_local_new.append(T_el_joint @ T_r)

            T_actual_new.append(T_flex.copy())    

            joint_frames[i] = T_flex.copy()

        tip_pos = T_flex[:3,3]
        tip_R = T_flex[:3,:3]
        if prev_tip_pos is not None:
            error_pos = np.linalg.norm(tip_pos-prev_tip_pos)
            error_or = np.linalg.norm(rotation_matrix_to_rotvec(tip_R @ prev_tip_R.T))
            if DEBUG_ELASTIC_LOOP:
                print(f"    [elastic it={it}] err_pos={error_pos:.6e}  err_or={error_or:.6e}")
            if error_pos < tol_pos and error_or <tol_rad:
                converged = True
                break
        prev_tip_pos = tip_pos.copy()
        prev_tip_R = tip_R
        T_actual_current =  T_actual_new
        T_local_current = T_local_new
            
    if converged == False:
        print(f"non ho raggiunto convergenza, errore: {error_pos}, {error_or}")
    return T_flex, mid_frames, joint_frames

def simulate_pose(q_raw, real_params, accel_link_indices=()):
    q_eff = apply_joint_preprocessing(q_raw)
    T_local, L_beams, dh_used,T_actual = build_local_transforms(q_eff, real_params)
    forces = backward_static_forces(T_local, q_eff)
    T_tcp, mid_frames, joint_frames = forward_elastic_chain(
        T_local, T_actual,L_beams, dh_used, forces, 
        EA_LIST, GJ_LIST, EITRANS1_LIST, EITRANS2_LIST, 
        q_eff, accel_link_indices)
    return T_tcp, mid_frames, joint_frames

# =============================================================================
# 6. RUNNER PIPELINE & DEBUG
# =============================================================================
def run_debug_single_pose(q_test, real_params):
    print(f"\n--- DEBUG SINGOLA POSA: {q_test} ---")
    q_eff = apply_joint_preprocessing(q_test)
    T_local,T_actual, L_beams, dh_used = build_local_transforms(q_eff, real_params)
    T_tcp_flex, _mid_frames, joint_frames = simulate_pose(q_test, real_params, ACCEL_LINK_INDICES)

    print("\n[CONFRONTO POSIZIONI CARTESIANE GLOBALI (Frame Mondo)]")
    print(f"{'link':<10} | {'Pos. Rigida (X, Y, Z) [m]':<30} | {'Pos. Flessa (X, Y, Z) [m]':<30}")
    print("-" * 78)

    T_curr_rigid = config.T_base.copy()
   
    print(f"{'link0 (Base)':<10} | "
          f"({T_curr_rigid[0,3]:+8.4f}, {T_curr_rigid[1,3]:+8.4f}, {T_curr_rigid[2,3]:+8.4f}) | "
          f"({T_curr_rigid[0,3]:+8.4f}, {T_curr_rigid[1,3]:+8.4f}, {T_curr_rigid[2,3]:+8.4f})"
        )
    
    

    for i in range(N):
        T_curr_rigid = T_curr_rigid @ T_local[i]
        T_curr_flex = joint_frames[i]
        nome = f"link{i+1}" if i < N - 1 else "TCP"
        w, p, r = matrix_to_euler(T_curr_rigid[:3, :3])
        if i< N-1:
            print(f"{nome:<10} | "
                f"({T_curr_rigid[0,3]:+8.8f}, {T_curr_rigid[1,3]:+8.8f}, {T_curr_rigid[2,3]:+8.8f}) | "
                f"({T_curr_flex[0,3]:+10.8f}, {T_curr_flex[1,3]:+10.8f}, {T_curr_flex[2,3]:+10.8f})"
                )
        else :
            
            R_tool = np.array([
                        [1, 0, 0],
                        [0, 0, -1],
                        [0, 1, 0]
                    ])
            T_tool = np.array([
                        [1, 0, 0, 0],
                        [0, 0, -1, 0.323],
                        [0, 1, 0, 0.247],
                        [0,0,0,1]
                    ])
            w, p, r = matrix_to_euler(T_curr_rigid[:3, :3])
            print(f"{nome:<10} | "
                f"({T_curr_rigid[0,3]:+8.8f}, {T_curr_rigid[1,3]:+8.8f}, {T_curr_rigid[2,3]:+8.8f}) | "
                f"({T_curr_flex[0,3]:+10.8f}, {T_curr_flex[1,3]:+10.10f}, {T_curr_flex[2,3]:+10.8f})"
                f"({w:+8.4f}, {p:+8.4f}, {r:+8.4f})")            
            #T_curr_rigid = T_curr_rigid @ T_tool
            T_curr_rigid = T_curr_rigid 
            #T_curr_flex = T_curr_flex @ T_tool
            T_curr_flex = T_curr_flex
            w, p, r = matrix_to_euler(T_curr_rigid[:3, :3])
            print(f"{nome:<10} | "
                f"({T_curr_rigid[0,3]:+8.8f}, {T_curr_rigid[1,3]:+8.8f}, {T_curr_rigid[2,3]:+8.8f}) | "
                f"({T_curr_flex[0,3]:+10.8f}, {T_curr_flex[1,3]:+10.8f}, {T_curr_flex[2,3]:+10.8f})"
                f"({np.rad2deg(w):+8.4f}, {np.rad2deg(p):+8.4f}, {np.rad2deg(r):+8.4f})")


    print("-" * 78)

def run_pipeline(joints_csv_path, output_poses_csv_path, tracker_rng, real_params, dataset_label):
    print(f"\n--- Processing: {joints_csv_path} ---")
    if not os.path.exists(joints_csv_path):
        raise FileNotFoundError(f"File non trovato: {joints_csv_path}")

    df_joints = pd.read_csv(joints_csv_path)
    if "id" in df_joints.columns:
        df_joints = df_joints.set_index("id")
    elif "ID" in df_joints.columns:
        df_joints = df_joints.set_index("ID")

    required_cols = [f"q{i + 1}_m" if config.joint_type[i] == "P" else f"q{i + 1}_deg"
                      for i in range(N)]
    assert all(col in df_joints.columns for col in required_cols), "Mappatura colonne fallita!"

    raw = df_joints[required_cols].to_numpy()
    is_rot = np.array([t == "R" for t in config.joint_type])
    conv = np.where(is_rot, np.pi / 180.0, 1.0)
    joint_array = raw * conv

    pose_rows, accel_rows = [], []
    for i, q in enumerate(joint_array):
        T_tcp, mid_frames, _joint_frames = simulate_pose(q, real_params, ACCEL_LINK_INDICES)

        T_meas = add_measurement_noise(T_tcp, tracker_rng,
                                        sigma_pos_yz=sigma_pos_yz,
                                        sigma_pos_x=sigma_pos_x,
                                        sigma_ang_deg=sigma_ang_deg)
        x, y, z = T_meas[:3, 3]
        w, p, r = matrix_to_euler(T_meas[:3, :3])
        pose_rows.append([x, y, z, np.rad2deg(w), np.rad2deg(p), np.rad2deg(r)])

        for lidx, T_mid in mid_frames.items():
            g_meas = T_mid[:3, :3].T @ G_WORLD
            g_meas = g_meas + tracker_rng.normal(0, sigma_accel, 3)
            accel_rows.append({"pose_idx": i, "link_idx": lidx,
                                "ax": g_meas[0], "ay": g_meas[1], "az": g_meas[2],
                                "dataset": dataset_label})          # <-- NUOVO

    cols = ["Translation X (m)", "Translation Y (m)", "Translation Z (m)", "W_deg", "P_deg", "R_deg"]
    df_out = pd.DataFrame(pose_rows, columns=cols)
    df_out.to_csv(output_poses_csv_path, sep=';', index=False)
    print(f"Pose salvate in '{output_poses_csv_path}' ({len(df_out)} righe)")
    return pd.DataFrame(accel_rows)

if __name__ == "__main__":
    rng_robot = np.random.default_rng()
    a_n, alpha_n, d_n, theta_offset_n = (config.a.copy(), config.alpha.copy(),
                                          config.d.copy(), config.theta_offset.copy())
    nominal_params = np.concatenate([a_n, alpha_n, d_n, theta_offset_n])
    mask = np.zeros(N)
    mask[5:] = 1.0

    real_params = nominal_params.copy()
    real_params[0:N]         += rng_robot.normal(0, sigma_a,     N) * mask
    real_params[N:2*N]       += rng_robot.normal(0, sigma_alpha, N) * mask
    real_params[2*N:3*N]     += rng_robot.normal(0, sigma_d,     N) * mask
    real_params[3*N:4*N]     += rng_robot.normal(0, sigma_theta, N) * mask

    rng_tracker = np.random.default_rng(seed=123)

    if os.path.exists("joints_300_290.csv"):
        df_accel_id = run_pipeline("joints_300_290.csv",
                                   "tcp_poses_identification.csv",
                                   rng_tracker, real_params, dataset_label="id")

        val_path = "validazione.csv"
        df_accel_val = pd.DataFrame()
        if os.path.exists(val_path):
            df_accel_val = run_pipeline(
                val_path, "synthetic_tcp_poses_validation.csv", rng_tracker, real_params,
                dataset_label="val"
            )
            # NIENTE offset di pose_idx: ogni blocco resta indicizzato localmente
            # (0..N_blocco-1). La colonna "dataset" distingue i due gruppi.
        else:
            print(f"\nFile di validazione '{val_path}' non trovato: salto questo step.")

        df_accel_total = pd.concat([df_accel_id, df_accel_val], ignore_index=True)
        df_accel_total.to_csv("accelerometer_data.csv", index=False)
        print(f"Letture accelerometriche salvate in 'accelerometer_data.csv' "
            f"({len(df_accel_total)} righe)")

        print("\n================ PARAMETRI DH REALI MODIFICATI ================")
        a_real, alpha_real = real_params[0:N], real_params[N:2 * N]
        d_real, th_real = real_params[2 * N:3 * N], real_params[3 * N:4 * N]
        df_params = pd.DataFrame({
            "Joint": [f"J{i + 1}" for i in range(N)],
            "Type": config.joint_type,
            "a (m)": a_real,
            "alpha (deg)": np.rad2deg(alpha_real),
            "d (m)": d_real,
            "theta_offset (deg)": np.rad2deg(th_real)
        })
        print(df_params.to_string(index=False))
        print("===============================================================\n")



    #q_zero = np.array([-0.268, 0.461196826980107, -0.213352847052401, -0.987166948520279, -0.022779122852203, 0.119787174191454, -1.023164292557889, -0.240970225099469, 0.1544985730655467, 0.913067881851896, 0.798814947099978, -0.483045602382698])
    q_zero = np.array([-0.270,40.80888789449254,-22.3894505993083,-24.896821581356445,5.548181445821571,-30.151033392847964,-110.117853421698,-66.12456399651084,0.1559567749500274,19.7914412994268,77.2428142293493,97.98937722947964
])
    q_zero = np.deg2rad(q_zero)   
    q_zero[0] = -0.270
    q_zero[8] = 0.1559567749500274
    #q_zero = np.array([-0.268,0.04023158,-0.14942811,-0.06140068,0.77332572,-0.47521825,-1.28131951,-0.51743427,0.2218,-0.71943170,0.44463135,-0.72397828])
    print("aa")

    q_zero = np.array([-0.2, np.pi*0., 0., 0., 0.0, 0, 0., 0., 0, 0., 0., 0.])

    run_debug_single_pose(q_zero, real_params)