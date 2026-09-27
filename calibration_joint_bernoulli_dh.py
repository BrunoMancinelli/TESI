# =============================================================================
# Import libraries
# =============================================================================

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
from scipy.optimize import least_squares
from dataclasses import dataclass, field
from typing import List
import time
# =============================================================================
# Vector figure export (SVG/PDF instead of PNG, per thesis formatting rules)
# =============================================================================
FIGDIR = "hyrman_migliore"
os.makedirs(FIGDIR, exist_ok=True)

def save_fig(name, fmt="pdf"):
    """Save the current matplotlib figure as vector graphics (pdf/svg/eps)."""
    path = os.path.join(FIGDIR, f"{name}.{fmt}")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved vector figure: {path}")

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

# Peso relativo (solo per stampa diagnostica) dato al blocco accelerometri
# rispetto al blocco EE. NON e' quello che pesa davvero i residui in LM
# (quello e' weight_acc_sq, definito piu' sotto vicino a W_diag) — se
# vuoi che questo numero abbia un significato, allinealo a weight_acc_sq.
LAMBDA_ACCEL = 1.0

BLOCK = 8  # 4 dh + 4 compliance per giunto

# Floor minimo per le compliance dirette (c_EA, c_GJ, c_EItrans1, c_EItrans2):
# una cedevolezza negativa non ha senso fisico, quindi ogni update LM viene
# clippato qui, esattamente come COMPLIANCE_MIN nella versione screw.
COMPLIANCE_MIN = 1e-12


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
EQUAL_LINKS = []
MASTER = config.MASTER
MASTER = {}

_AXIS_NAMES = ['1', '2', '3']

def convert_K_to_SI(K_mm):
    """N/mm, N, N*mm/rad (FEM) -> N/m, N, N*m/rad (SI). Identica a simulated_poses_flex.py."""
    K_si = K_mm.copy()
    K_si[0:3, 0:3] *= 1e3    # N/mm -> N/m
    K_si[0:3, 3:6] *= 1.0    # N/rad invariato
    K_si[3:6, 0:3] *= 1.0    # N invariato
    K_si[3:6, 3:6] *= 1e-3   # N*mm/rad -> N*m/rad
    return K_si



# K_joints e C_joints sono ora in SI (N/m, N*m/rad e l'inverso).
K_joints = [None] + [None for _ in range(N - 1)]

C_joints = []
for K in K_joints:
    if K is not None:
        try:
            C_joints.append(np.linalg.inv(K))
        except np.linalg.LinAlgError:
            C_joints.append(np.linalg.pinv(K))
    else:
        C_joints.append(None)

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


def _perp(v, axis):
    """Componente di v perpendicolare ad axis (normalizzato)."""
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
    T[:3, :3] = Rot.from_rotvec(theta).as_matrix()  # mappa esponenziale esatta (era: I + [theta]x, valida solo per angoli piccoli)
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
# =============================================================================
# Forward kinematics with custom parameter vector
# =============================================================================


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
    
def _pure_translation(vec):
    T = np.eye(4)
    T[:3, 3] = vec
    return T

MAX_ITER_ELASTIC = 6
TOL_ELASTIC_POS = 1e-6
TOL_ELASTIC_RAD = 1e-6
DEBUG_ELASTIC_LOOP = False  # metti True per stampare errore ad ogni iterazione elastica
DEBUG_LINK_DEFLECTION = False # metti True per stampare forze/K/deflessione per ogni link (solo it=0)

def forward_elastic_chain(T_local, T_actual,L_beams, dh_used,
                         q_eff,stiff_c,max_iter = MAX_ITER_ELASTIC, tol_pos = TOL_ELASTIC_POS,tol_rad = TOL_ELASTIC_RAD
                          ):
    
    mid_frames = {}
    joint_frames = None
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
        forces, T_local, T_actual = compute_internal_forces(T_local,q_eff,T_actual_override=T_actual_current, T_local_override=T_local_current)
        T_flex = config.T_base.copy()
        T_actual_new = [config.T_base.copy()]        
        T_local_new = []
        for i in range(N):
            T_r = T_local[i]
            R_r = T_r[:3, :3]
            a_i, alpha_i, d_tot, theta_tot = dh_used[i]
            '''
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
            '''
           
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
                c_EA, c_GJ, c_EItrans1, c_EItrans2 = stiff_c[i]
                EA       = 1.0 / max(c_EA,       1e-12)
                GJ       = 1.0 / max(c_GJ,       1e-12)
                EItrans1 = 1.0 / max(c_EItrans1, 1e-12)
                EItrans2 = 1.0 / max(c_EItrans2, 1e-12)
                Diag = np.block([[T_actual[i][:3,:3], np.zeros((3,3))],
                    [np.zeros((3,3)),T_actual[i][:3,:3]]])
                K_link = build_K_tip_direct(EA, GJ, EItrans1, EItrans2, L_beam, beam_axis_str)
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
                n_tot_tip = n_tip_loc.copy()

                # Contributo flessionale: forza + momento equivalenti calcolati
                # insieme, risolvendo il sistema accoppiato 2x2 con la K reale
                # del link, cosi' la correzione riproduce ESATTAMENTE sia lo
                # spostamento che la rotazione del carico reale a distanza x
                # dalla radice (invece di solo lo spostamento come prima).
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
                    n_tot_tip[r_idx-3] += M_eq
                
                #f_tot_tip = f_tip_loc.copy() 
                #n_tot_tip = n_tip_loc.copy()                
                W_tip = np.concatenate([f_tot_tip, n_tot_tip])
                disp_full = C_link @ W_tip       
                T_el_link_full = transform_from_delta_theta(disp_full[0:3], disp_full[3:6])

                if DEBUG_LINK_DEFLECTION and it == 0:
                    print(f"    [link {i}] L_beam={L_beam:.4f}  axis={beam_axis_str}")
                    print(f"      EA={EA:.4e} GJ={GJ:.4e} EItrans1={EItrans1:.4e} EItrans2={EItrans2:.4e}")
                    print(f"      W_tip(f,n)={W_tip}")
                    print(f"      disp_full(delta,theta)={disp_full}")
                    print(f"      |delta|={np.linalg.norm(disp_full[:3]):.4e} m  |theta|={np.linalg.norm(disp_full[3:]):.4e} rad")
            else:
                disp_full = np.zeros(6)
                T_el_link_full = np.eye(4)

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
                    axis_local = E_BEAM1[i] / np.linalg.norm(E_BEAM1[i])
                    T_split = _pure_translation(axis_local * L_beam)
                    T_flex = T_flex @ T_el_joint @ T_r @ T_split @ T_el_link_full
                    T_local_new.append(T_el_joint @ T_r @ T_split @ T_el_link_full)
                else:
                    T_flex = T_flex @ T_el_joint @ T_r @ T_el_link_full
                    T_local_new.append( T_el_joint @ T_r @ T_el_link_full)
            else:
                T_flex = T_flex @ T_el_joint @ T_r
                T_local_new.append(T_el_joint @ T_r)  

            T_actual_new.append(T_flex.copy())
            
            if i == N - 1:
                        T_flex = T_flex @ T_TOOL_FOR_PAYLOAD

            joint_frames[i] = T_flex.copy()

        tip_pos = T_flex[:3,3]
        tip_R = T_flex[:3,:3]
        if prev_tip_pos is not None:
            error_pos = np.linalg.norm(tip_pos-prev_tip_pos)
            #error_or = np.linalg.norm(orientation_error(prev_tip_R,tip_R))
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
            
    if converged == False :
        print(f"non ho raggiunto convergenza, errore: {error_pos}, {error_or}")

    return T_flex, joint_frames
# =============================================================================



# =============================================================================
# Preprocessing del giunto (accoppiamento q2_plus_q1 + inversione segno),
# identico concettualmente ad apply_joint_preprocessing() della versione
# screw. Va richiamato SEMPRE prima di costruire T_local, altrimenti si
# rischia di preprocessare q in un punto sì e in un altro no (bias
# sistematico difficile da individuare).
# =============================================================================
def apply_joint_preprocessing(q_raw):
    q_eff = np.asarray(q_raw, dtype=float).copy()
    c = config.coupling
    if c.get("enabled", False) and c["type"] == "q2_plus_q1":
        q_eff[c["target"]] += q_eff[c["source"]]
    q_eff = np.array([-q_eff[i] if config.invert_joints[i] else q_eff[i]
                       for i in range(len(q_eff))])
    return q_eff


# =============================================================================
# Costruzione di T_local (trasformate DH relative i -> i+1, GIA' comprensive
# del contributo del giunto q) e dh_used (a_i, alpha_i, d_tot, theta_tot per
# giunto — serve a forward_elastic_chain per la correzione split).
# Equivalente DH di compute_zero_pos/compute_rigid_frames della versione
# screw: qui il giunto entra DENTRO il parametro DH (theta per R, d per P),
# non come esponenziale di un twist.
# =============================================================================
def compute_rigid_frames_dh(q_raw, a, alpha, d, theta):
    n = config.n_joints
    q_eff = apply_joint_preprocessing(q_raw)

    T_local = []
    dh_used = []
    for i in range(n):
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


# =============================================================================
# fkine_custom_params — equivalente DH di fkine_gpoe_bernoulli() (versione
# screw). E' l'anello di congiunzione fra il vettore piatto di parametri
# che LM ottimizza e il solutore elastico forward_elastic_chain. Ritorna
# (T, joint_frames), stessa forma di ritorno di forward_elastic_chain, ed è
# la funzione che va usata ovunque (residuo, Jacobiano, compute_errors,
# debug) per garantire coerenza fra tutti i punti che valutano la FK.
# =============================================================================
def fkine_custom_params(q_raw, params):
    a, alpha, d, theta, stiff_c = split_params(params)

    T_local, dh_used, q_eff = compute_rigid_frames_dh(q_raw, a, alpha, d, theta)

    # Placeholder: il secondo argomento di forward_elastic_chain viene
    # comunque sovrascritto alla prima iterazione del suo loop interno
    # (T_actual = compute_internal_forces(...)[2]), quindi qui basta una
    # lista della forma giusta, non serve calcolarla con cura.
    T_actual_placeholder = [config.T_base.copy()] * (config.n_joints + 1)

    T, joint_frames = forward_elastic_chain(
        T_local, T_actual_placeholder, L_BEAM_REAL, dh_used, q_eff, stiff_c)

    return T, joint_frames


def compute_internal_forces(T_local, q, T_actual_override=None, T_local_override = None):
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

        f_next, n_next = f_payload, n_payload
    else:
        f_next, n_next = np.zeros(3), np.zeros(3)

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
                r_transport_world = T_used[i+1][:3,3]

            n_tip = n_tip_rotated + np.cross(r_transport_world, f_tip)
        elif i == n - 1 and USE_PAYLOAD:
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
# =============================================================================
# Accelerometer residual
# =============================================================================
G_NORM = np.linalg.norm(G_WORLD)

def accel_residual(joint_frames, link_idx, a_meas):
  # costante, es. 9.81
    T_mid = joint_frames[link_idx]
    R_mid = T_mid[:3, :3]
    g_pred = R_mid.T @ G_WORLD          # niente normalizzazione per-vettore
    return (a_meas - g_pred) / G_NORM   # scaling fisso, non "self-referenziale"

# =============================================================================
# NEW — Numeric Jacobian of the accelerometer residual
# Coerente con accel_residual: r = (a_meas - g_pred) / G_NORM, NIENTE
# normalizzazione per-vettore. Qui calcoliamo dg_pred/dparam (derivata del
# MODELLO predetto, non del residuo): stessa convenzione di
# _numeric_jacobian, dove pos_deriv = d(predetto)/d(param). Con residuo =
# misurato - predetto, il Gauss-Newton standard usa proprio
# J = d(predetto)/d(param), quindi il segno qui e' corretto cosi' com'e'.
# =============================================================================
def _numeric_jacobian_accel(q, params, link_idx, selected_cols,
                                 nominal_params_rigid):
    """
    Jacobiano numerico dell'accelerometro sul link 'link_idx',
    con la stessa filosofia di numeric_jacobian_full:
    - una perturbazione -> una sola fkine
    - gestione cilindrici accoppiata (EItrans1 + EItrans2)
    - usa _step_for_param per il delta
    - niente normalizzazioni
    """

    params = np.asarray(params, dtype=float)
    n = config.n_joints

    # -------------------------------
    # 1. Stato nominale
    # -------------------------------
    _, joint_frames0 = fkine_custom_params(q, params)
    g_nom = joint_frames0[link_idx][:3, :3].T @ G_WORLD

    J_acc = np.zeros((3, len(selected_cols)))

    # -------------------------------
    # 2. Dove iniziano le stiffness
    # -------------------------------
    start = len(nominal_params_rigid)

    # -------------------------------
    # 3. Loop sulle colonne
    # -------------------------------
    for j, col in enumerate(selected_cols):

        params_p = params.copy()

        # Step numerico basato sul tipo di parametro
        delta_use = _step_for_param(col, params[col], n)

        # Perturbazione standard
        params_p[col] += delta_use

        # -------------------------------
        # Gestione cilindrici: EItrans1 + EItrans2 insieme
        # -------------------------------
        if col >= start:
            k_local = col - start
            link = k_local // 4
            k = k_local % 4

            if link in CYLINDRICAL_LINKS and k in (2, 3):
                idx1 = start + 4*link + 2
                idx2 = start + 4*link + 3
                params_p[idx1] += delta_use
                params_p[idx2] += delta_use

        # -------------------------------
        # 4. fkine perturbata
        # -------------------------------
        _, joint_frames_p = fkine_custom_params(q, params_p)
        g_p = joint_frames_p[link_idx][:3, :3].T @ G_WORLD

        # -------------------------------
        # 5. Colonna Jacobiano
        # -------------------------------
        J_acc[:, j] = (g_p - g_nom) / delta_use / G_NORM

    return J_acc

# =============================================================================
# Rotation matrix -> rotation vector
# =============================================================================

def orientation_error(R_e, R_d):
    """e_O = 1/2 * (n_e x n_d + s_e x s_d + a_e x a_d)"""
    n_e, s_e, a_e = R_e[:, 0], R_e[:, 1], R_e[:, 2]
    n_d, s_d, a_d = R_d[:, 0], R_d[:, 1], R_d[:, 2]
    return 0.5 * (np.cross(n_e, n_d) + np.cross(s_e, s_d) + np.cross(a_e, a_d))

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
# Split flat parameter vector -> (a, alpha, d, theta, stiff_c)
# Layout: 4n geometrici DH + 4n compliance dirette (4 per link: c_EA,
# c_GJ, c_EItrans1, c_EItrans2) = 8n totali, coerente con BLOCK=8.
# =============================================================================
def split_params(b):
    n = config.n_joints
    a      = b[0:n]
    alpha  = b[n:2*n]
    d      = b[2*n:3*n]
    theta  = b[3*n:4*n]
    stiff_c = np.asarray(b[4*n:8*n]).reshape(n, 4)
    return a, alpha, d, theta, stiff_c

# =============================================================================
# Identifiability analysis (SVD)

# =============================================================================

def analyze_identifiability(J_scaled, col_norms, J_raw,
                             relative_threshold=1e-12,
                             mm_ref=1e-3, tol=1e-12):
    """
    Esegue la SVD sullo Jacobiano SCALATO per la stabilità numerica e il
    calcolo del rango, riporta 'magnitudes' nello spazio reale, e al posto
    della varianza grezza riporta direttamente la SENSITIVITY di Schröer
    (1993), come descritta in Hollerbach & Wampler (1996), eq. (29)-(40).

    La sensitivity è la deviazione standard reale del parametro (quella
    che prima chiamavamo 'variances'), resa CONFRONTABILE tra parametri di
    scala fisica molto diversa (es. metri per a/d vs 1/(N·m) per una
    cedevolezza), dividendola per un fattore di scala SPECIFICO per
    ciascun parametro — non una costante globale uguale per tutti.

    NOTA sul dubbio "variances_scaled/col_norm vs variances_scaled*col_norm":
    la 'variances' calcolata qui sotto (passo 3) è GIA' la quantità "non
    scalata" richiesta dal paper come numeratore dell'eq. 40. Prova rapida:
    colonna Jacobiana grezza c=[2,0,0] (norma 2). Scalando: J_scaled=[1,0,0]
    -> variances_scaled=1. Il valore VERO (da cov(phi_reale) =
    pinv(J_rawᵀ J_raw) = pinv(4) = 0.25 -> std=0.5) coincide con
    variances_scaled/col_norm = 1/2 = 0.5, NON con variances_scaled*col_norm
    = 1*2 = 2. Quindi la divisione è quella corretta.

    Parametri
    ---------
    J_scaled : np.ndarray
        Jacobiano scalato per colonne (per stabilità numerica della SVD).
    col_norms : np.ndarray
        Norme di colonna usate per costruire lo scaling H di J_scaled
        (stesso ordine/subset di colonne di J_scaled).
    J_raw : np.ndarray
        Jacobiano NON scalato (né per colonne né per righe/reach), con le
        STESSE colonne (stesso ordine/subset) di J_scaled, e tutte le
        righe impilate per posa (TASK_DIM righe EE + eventuali righe
        accelerometro), esattamente come prodotto da build_full_jacobian.
        Serve a calcolare il fattore di scala sigma_phi_bar (eq. 29/39)
        sulle sole righe di posizione EE, in unità fisiche reali.
    relative_threshold : float
        Soglia relativa (su S[0]) per il calcolo del rango effettivo.
    mm_ref : float
        Spostamento di riferimento in metri per la sensitivity (default 1 mm).
    tol : float
        Soglia sotto cui una norma di colonna/parametro è considerata nulla.

    Ritorna
    -------
    magnitudes : np.ndarray
        Sensibilità reale di ciascun parametro (impatto sul task reale).
    sensitivity : np.ndarray
        Sensitivity di Schröer per ciascun parametro — SOSTITUISCE la
        varianza grezza: più alta = parametro peggio identificabile,
        candidato alla rimozione (soglia euristica del paper: condition
        number complessivo < 100).
    r : int
        Rango effettivo.
    S : np.ndarray
        Valori singolari (dello Jacobiano scalato).
    cond : float
        Numero di condizionamento.
    """
    # 1. SVD sullo Jacobiano scalato (corretto per condizionamento numerico)
    U, S, Vh = np.linalg.svd(J_scaled, full_matrices=False)
    V = Vh.T

    threshold = relative_threshold * S[0]
    r = np.sum(S > threshold)
    cond = S[0] / S[-1] if S[-1] > 1e-12 else np.inf

    # 2. Calcolo Magnitudo (Identificabilità dei parametri reali)
    # Nello spazio scalato: np.linalg.norm(S.reshape(1,-1) * V, axis=1)
    # Per portarlo nello spazio reale, moltiplichiamo per la norma di colonna
    magnitudes_scaled = np.linalg.norm(S.reshape(1, -1) * V, axis=1)
    magnitudes = magnitudes_scaled * col_norms  # Relativo all'impatto sul task reale

    # 3. Calcolo Varianza reale (passaggio intermedio: NON viene restituita
    #    da sola, serve solo come numeratore della sensitivity al passo 4)
    variances_scaled = np.linalg.norm(V / (S.reshape(1, -1) + 1e-12), axis=1)
    variances = variances_scaled / (col_norms + 1e-12)  # Incertezza fisica reale

    # 4. Sensitivity di Schröer (eq. 29, 39, 40): per ciascun parametro j,
    #    sigma_phi_bar_j = media, su tutte le pose in cui e' osservabile,
    #    dello spostamento del parametro necessario a produrre 'mm_ref' di
    #    moto EE (usando le sole 3 righe di posizione, NON scalate, per
    #    ciascuna posa di J_raw).
    n_params = J_raw.shape[1]
    sigma_phi_bar = np.zeros(n_params)
    counts = np.zeros(n_params)

    current_row = 0
    for k in range(len(joint_angles_list)):
        # Le prime 3 righe del blocco EE sono sempre la posizione,
        # sia per TASK_DIM=3 che per TASK_DIM=6
        pos_block = J_raw[current_row: current_row + 3, :]

        col_norm_pose = np.linalg.norm(pos_block, axis=0)
        valid = col_norm_pose > tol

        sigma_phi_bar[valid] += mm_ref / col_norm_pose[valid]
        counts[valid] += 1

        current_row += TASK_DIM
        if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
            for link_idx in ACCEL_LINK_INDICES:
                if link_idx in accel_data[k]:
                    current_row += 3

    # Media solo sulle pose in cui il parametro e' osservabile. Se un
    # parametro non e' MAI osservabile (colonna posizione sempre nulla),
    # sigma_phi_bar resta 0 -> lo forziamo a 'tol' cosi' la sensitivity
    # esplode a un valore enorme, segnalando correttamente il problema
    # invece di dare un'incertezza artificiosamente bassa.
    observed = counts > 0
    sigma_phi_bar[observed] /= counts[observed]
    sigma_phi_bar[~observed] = tol

    sensitivity = variances / sigma_phi_bar

    return magnitudes, sensitivity, r, S, cond


# =============================================================================
# Correlazione "vera" dei parametri stimati (da matrice di covarianza)
# =============================================================================
def compute_estimation_correlation(J, reg=1e-11):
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
#  Unified Jacobian interface (EE only) — dispatches on JACOBIAN_MODE
# =============================================================================

def compute_jacobian(q, params, selected_cols, nominal_params_rigid,reach=reach):
    if JACOBIAN_MODE == "symbolic":
        return _symbolic_jacobian(q, params, selected_cols, reach)
    else:
       
        return _numeric_jacobian(q, params, selected_cols, reach,nominal_params_rigid)


def _step_for_param(col, value, n,
                     eps_length=1e-6,     # passo relativo per a, d [m]
                     floor_length=1e-9,   # passo minimo assoluto [m]
                     eps_angle=1e-6,      # passo relativo per alpha, theta [rad]
                     floor_angle=1e-9,    # passo minimo assoluto [rad]
                     eps_compliance=1e-11, # passo relativo per cedevolezza (piu' grande: valori piccoli)
                     floor_compliance=1e-12,
                    ):
    """
    Determina il passo di perturbazione in base al TIPO di parametro,
    identificato dall'indice di colonna:
      [0, n)        -> a       (lunghezza)
      [n, 2n)       -> alpha   (angolo)
      [2n, 3n)      -> d       (lunghezza)
      [3n, 4n)      -> theta   (angolo)
      [4n, ...)     -> cedevolezze / altri parametri fisici (es. c_i)
    """
    if 0 <= col < n or 2*n <= col < 3*n:
        # lunghezza: a oppure d
        return max(abs(value) * eps_length, floor_length)
    elif n <= col < 2*n or 3*n <= col < 4*n:
        # angolo: alpha oppure theta
        return max(abs(value) * eps_angle, floor_angle)
    else:
        # cedevolezza (o qualsiasi parametro oltre i 4n classici DH)
        return max(abs(value) * eps_compliance, floor_compliance)


def _numeric_jacobian(q, params, selected_cols, reach,nominal_params_rigid,
                       eps_length=1e-6, floor_length=1e-9,
                       eps_angle=1e-6, floor_angle=1e-9,
                       eps_compliance=1e-11, floor_compliance=1e-12):

    params = np.asarray(params, dtype=float)
    n      = config.n_joints

    # fkine nominale
    T0, _ = fkine_custom_params(q, params)
    R0 = T0[:3, :3]
    p0 = T0[:3, 3]

    J_red = np.zeros((TASK_DIM, len(selected_cols)))

    # dove iniziano le stiffness
    start = len(nominal_params_rigid)

    for j, col in enumerate(selected_cols):

        params_p = params.copy()

        # passo numerico coerente con il tipo di parametro
        delta_use = _step_for_param(
            col, params_p[col], n,
            eps_length=eps_length, floor_length=floor_length,
            eps_angle=eps_angle, floor_angle=floor_angle,
            eps_compliance=eps_compliance, floor_compliance=floor_compliance
        )

        # perturbazione standard
        params_p[col] += delta_use

        # -----------------------------------------
        # Gestione cilindrici: EItrans1 + EItrans2 insieme
        # -----------------------------------------
        if col >= start:
            k_local = col - start
            link = k_local // 4
            k = k_local % 4
            if link in CYLINDRICAL_LINKS and k in (2, 3):
                idx1 = start + 4*link + 2
                idx2 = start + 4*link + 3
                params_p[idx1] += delta_use
                params_p[idx2] += delta_use
            if link in EQUAL_LINKS:
                if link in MASTER:
                    params_p[start + 4*link + k] += delta_use
                    for val in MASTER[link]:
                        params_p[start + 4*val + k] += delta_use

            
        # fkine perturbata
        Tp, _ = fkine_custom_params(q, params_p)

        # derivata posizione
        pos_deriv = (Tp[:3, 3] - p0) / delta_use

        if TASK_DIM == 3:
            J_red[:, j] = pos_deriv
        else:
            R_err     = Tp[:3, :3] @ R0.T
            rot_diff  = rotation_matrix_to_rotvec(R_err)
            rot_deriv = rot_diff / delta_use

            J_red[:3, j] = pos_deriv
            J_red[3:, j] = rot_deriv

    return J_red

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

def build_full_residual(q_list, measured_poses, accel_data, params):
    residuals = []
    for k, (q, T_meas) in enumerate(zip(q_list, measured_poses)):
        T_pred, joint_frames = fkine_custom_params(q, params)

        # Residuo EE puro
        residuals.append(pose_residual(T_pred, T_meas))

        # Residuo accelerometro puro
        if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
            for link_idx in ACCEL_LINK_INDICES:
                if link_idx in accel_data[k]:
                    r_acc = accel_residual(joint_frames, link_idx, accel_data[k][link_idx])
                    residuals.append(r_acc)
    return np.hstack(residuals)


# =============================================================================
# NEW — Build full stacked Jacobian (EE + accelerometers)
# =============================================================================

def build_full_jacobian(q_list, params, accel_data, nominal_params_rigid, selected_indices):
    """
    Build the stacked Jacobian matching build_full_residual row-for-row.
    """
    J_blocks = []

    n_poses = len(q_list)
    t_start = time.perf_counter()   
    for k, q in enumerate(q_list):
        # EE Jacobian (unchanged)
        J_ee = compute_jacobian(q, params, selected_indices,nominal_params_rigid)
        J_blocks.append(J_ee)

        # Accelerometer Jacobians
        if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
            for link_idx in ACCEL_LINK_INDICES:
                if link_idx in accel_data[k]:
                    J_acc = _numeric_jacobian_accel(
                        q, params, link_idx,
                        selected_indices,nominal_params_rigid
                    )
                    J_blocks.append(J_acc)

                # --- DEBUG: avanzamento ogni 10 pose ---
        if (k + 1) % 10 == 0 or (k + 1) == n_poses:
            elapsed = time.perf_counter() - t_start
            avg = elapsed / (k + 1)
            eta = avg * (n_poses - (k + 1))
            #print(f"[Jacobian] posa {k+1}/{n_poses}  "
            #      f"trascorsi={elapsed:.2f}s  media/posa={avg*1000:.1f}ms  "
            #      f"ETA={eta:.1f}s") 

    return np.vstack(J_blocks)


# =============================================================================
# Plot identifiability
# =============================================================================

def plot_identifiability(magnitudes, variances, title_suffix=""):
    n = config.n_joints
    n_params = len(magnitudes)
    indices = np.arange(n_params)
    
    # Nuovi label allineati al modello di compliance diretta a 4 componenti.
    # ATTENZIONE: coerenti con split_params (b[4n:8n].reshape(n,4)) -> il
    # blocco compliance e' INTERLEAVED per giunto, non raggruppato per tipo.
    param_labels_full = (
        [f"a{i+1}"     for i in range(n)] +
        [f"alpha{i+1}" for i in range(n)] +
        [f"d{i+1}"     for i in range(n)] +
        [f"theta{i+1}" for i in range(n)] +
        [lbl for i in range(n) for lbl in
         (f"c_EA{i+1}", f"c_GJ{i+1}", f"c_EItrans1_{i+1}", f"c_EItrans2_{i+1}")]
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
    plt.title(f"Sensitivity of Parameters {title_suffix}"); plt.grid(True)
    plt.tight_layout()
    slug = title_suffix.strip().lower().replace(" ", "_") or "default"
    save_fig(f"identifiability_params_{slug}")
    plt.show()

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


file_path = "joints_300_290.csv"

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

pose_file = "pose_identificazione_300_ee.csv"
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
# NEW — Load accelerometer data
# =============================================================================
# Expected CSV format:
#   pose_idx, link_idx, ax, ay, az
# One row per (pose, link) pair. Units: m/s²  (raw sensor output, quasi-static).
# -----------------------------------------------------------------------------

accel_data = None   # will remain None if USE_ACCELEROMETERS is False

if USE_ACCELEROMETERS:
    accel_file = "accelerometer_data.csv"
    if not os.path.exists(accel_file):
        print(f"⚠️  Accelerometer file '{accel_file}' not found — "
              f"running WITHOUT accelerometer data.")
        USE_ACCELEROMETERS = False
    else:
        df_acc = pd.read_csv(accel_file)
        # Expected columns: pose_idx, link_idx, ax, ay, az
        required_cols = {"pose_idx", "link_idx", "ax", "ay", "az"}
        if not required_cols.issubset(df_acc.columns):
            raise ValueError(
                f"accelerometer_data.csv must have columns: {required_cols}\n"
                f"Found: {set(df_acc.columns)}"
            )

        n_poses   = len(joint_angles_list)
        accel_data = [{} for _ in range(n_poses)]

        for _, row in df_acc.iterrows():
            pidx = int(row["pose_idx"])
            lidx = int(row["link_idx"])
            if pidx < n_poses:
                accel_data[pidx][lidx] = np.array(
                    [row["ax"], row["ay"], row["az"]], dtype=float
                )

        total_readings = sum(len(d) for d in accel_data)
        print(f"✅ Loaded {total_readings} accelerometer readings from '{accel_file}'")
        print(f"   Links instrumented: {ACCEL_LINK_INDICES} | λ_accel = {LAMBDA_ACCEL}")

# =============================================================================
# Identification TOTAL Jacobian + identifiability analysis
# =============================================================================

print(f"\n[INFO] TASK_DIM          = {TASK_DIM}")
print(f"[INFO] JACOBIAN_MODE     = {JACOBIAN_MODE}")
print(f"[INFO] USE_ACCELEROMETERS= {USE_ACCELEROMETERS}")

# Parametri geometrici nominali (4 * n)
nominal_params_rigid = np.concatenate([a_n, alpha_n, d_n, theta_offset])

c_links_nominal = np.column_stack([
    EA_LIST,
    GJ_LIST,
    EITRANS1_LIST,
    EITRANS2_LIST
]).ravel()


# Il nuovo vettore globale di parametri da calibrare (8n = 4n geometrici + 4n compliance)
nominal_params = np.concatenate([nominal_params_rigid, c_links_nominal])
all_cols = np.arange(len(nominal_params))

param_labels = []
n = config.n_joints
param_labels.extend(f"a{i+1}" for i in range(n))
param_labels.extend(f"alpha{i+1}" for i in range(n))
param_labels.extend(f"d{i+1}" for i in range(n))
param_labels.extend(f"theta{i+1}" for i in range(n))
for i in range(n):
    param_labels.append(f"c_EA{i+1}")
    param_labels.append(f"c_GJ{i+1}")
    param_labels.append(f"c_EItrans1{i+1}")
    param_labels.append(f"c_EItrans2{i+1}")                                                            

def apply_params_update(base_params, sel_idx, delta,nominal_params_rigid, compliance_floor=COMPLIANCE_MIN):

    cand = base_params.copy()
    cand[sel_idx] = cand[sel_idx] + delta

    start = len(nominal_params_rigid)
    sel_idx_arr = np.asarray(sel_idx)
    compliance_cols = sel_idx_arr[sel_idx_arr>=start]
    if len(compliance_cols) > 0:
        cand[compliance_cols] = np.maximum(cand[compliance_cols],compliance_floor)  
    for links in CYLINDRICAL_LINKS:
        E1IDX = start+4*links+2
        E2IDX = start+4*links+3
        if (E1IDX in compliance_cols) or (E2IDX in compliance_cols):
            cand[E2IDX] = cand[E1IDX] 
    return cand

'''
# Generiamo il Jacobiano COMPLETO (EE + Accel) usando tutti i parametri disponibili
# 1. Generi il Jacobiano temporaneo (senza toccare le funzioni interne)
J_identification_tmp = build_full_jacobian(
    joint_angles_list, nominal_params, accel_data,nominal_params_rigid, selected_indices=all_cols
)

J_identification_raw = J_identification_tmp.copy()
'''

start = len(nominal_params_rigid)
end   = len(nominal_params)
stiffness_base_indices = np.arange(start, end, dtype=int)
equal_links_indices = set()
cylindrical_eitrans2_indices = {start + 4*i + 3 for i in CYLINDRICAL_LINKS}
for i in EQUAL_LINKS:
    if i in MASTER:
        for val in MASTER[i]:
            equal_links_indices.update(
                start + 4 * val + j for j in range(4)
            )

stiffness_base_indices = np.array(
    [idx for idx in stiffness_base_indices if idx not in cylindrical_eitrans2_indices and idx not in equal_links_indices],
    dtype=int
)

# Jacobiano SOLO compliance, niente colonne geometriche
J_identification_tmp = build_full_jacobian(
    joint_angles_list, nominal_params, accel_data, nominal_params_rigid,
    selected_indices=stiffness_base_indices
)
J_identification_raw = J_identification_tmp.copy()



# 2. --- POST-PROCESSING: Scaling delle Righe di Posizione ---
current_row = 0

for k in range(len(joint_angles_list)):
    # 1. Dividiamo SOLO la posizione dell'End Effector (le prime 3 righe di questo passo) per il reach
    J_identification_tmp[current_row : current_row + 3, :] /= reach
    
    # Avanziamo oltre il blocco EE (se TASK_DIM=6, le tre righe di rotazione rimangono intatte)
    current_row += TASK_DIM
    
    # 2. Avanziamo oltre i blocchi degli accelerometri (ogni accelerometro occupa esattamente 3 righe)
    if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
        for link_idx in ACCEL_LINK_INDICES:
            if link_idx in accel_data[k]:
                J_identification_tmp[current_row : current_row + 3, :] /= 2.0
                # Non tocchiamo queste righe perché 'g' è normalizzato, 
                # incrementiamo solo il puntatore delle righe
                current_row += 3


if USE_ACCELEROMETERS == True:
    # 3. --- POST-PROCESSING: Scaling delle Colonne ---
    # Ora che le righe sono bilanciate e adimensionali, facciamo lo scaling finale delle colonne
    col_norms = np.linalg.norm(J_identification_raw, axis=0)
    col_norms[col_norms == 0] = 1.0

    near_zero_cols = np.where(col_norms < 1e-3 * np.max(col_norms))[0]
    if len(near_zero_cols) > 0:
        print(f"⚠️ {len(near_zero_cols)} colonne quasi-nulle prima dello scaling — "
            f"rank/cond_num potrebbero essere sovrastimati per questi indici")

    H = np.diag(1.0 / col_norms)
else:
    
    slices = []
    current_row=0
    for i in range(len(joint_angles_list)):
        slices.append((current_row,current_row+3))
        current_row=current_row+TASK_DIM
    n_cols = J_identification_raw.shape[1]
    max_norm = np.zeros(n_cols)

    for (ri,rj) in slices:
        for j in range(n_cols):
            norm_temp = np.linalg.norm(J_identification_raw[ri:rj,j])
            max_norm[j] = np.maximum(max_norm[j],norm_temp)    

    max_norm[max_norm<1e-12] =  1e-12 
    col_norms = max_norm/1e-3
    col_norms[col_norms < 1.0] = 1.0
    H = np.diag(1.0/col_norms)
    
    '''
    col_norms = np.linalg.norm(J_identification_raw, axis=0)
    col_norms[col_norms == 0] = 1.0

    near_zero_cols = np.where(col_norms < 1e-3 * np.max(col_norms))[0]
    if len(near_zero_cols) > 0:
        print(f"⚠️ {len(near_zero_cols)} colonne quasi-nulle prima dello scaling — "
            f"rank/cond_num potrebbero essere sovrastimati per questi indici")
    
    H = np.diag(1.0 / col_norms)
    '''
J_identification = J_identification_tmp @ H

magnitudes, variances, rank, S, cond_num = analyze_identifiability(
    J_identification, col_norms, J_identification_raw
)
'''
print("\n================ SCHRÖER SENSITIVITY (eq. 40) ================")
for lbl, sv in zip(param_labels, variances):
    print(f"  {lbl:<14}: sensitivity = {sv:.3e}")


# =============================================================================
# 1. MASCHERAMENTO A MONTE: Isolamento dei soli blocchi di stiffness
# =============================================================================
start = len(nominal_params_rigid)
end   = len(nominal_params)

# Tutti i parametri di stiffness
stiffness_base_indices = np.arange(start, end, dtype=int)

# EItrans2 = terzo parametro di stiffness per ogni giunto (offset +3)
cylindrical_eitrans2_indices = {
    start + 4*i + 3 for i in CYLINDRICAL_LINKS
}

# Rimuovi EItrans2 dei link cilindrici
stiffness_base_indices = np.array(
    [idx for idx in stiffness_base_indices if idx not in cylindrical_eitrans2_indices],
    dtype=int
)

# Estraiamo il giacobiano e le norme solo per la stiffness
J_stiffness_only = J_identification[:, stiffness_base_indices]
col_norms_stiff = col_norms[stiffness_base_indices]
J_stiffness_only_raw = J_identification_raw[:, stiffness_base_indices]
magn_s, var_s, rank_s, S_s, cond_s = analyze_identifiability(
    J_stiffness_only, col_norms_stiff, J_stiffness_only_raw
)
'''
# =============================================================================
# 1. Isolamento dei soli blocchi di stiffness (gia' fatto a monte, non ripetere)
# =============================================================================
# stiffness_base_indices e' gia' definito sopra (righe 1357-1365) — NON ridefinirlo qui.

# J_identification e' GIA' solo-stiffness: nessun re-slicing necessario
J_stiffness_only = J_identification
col_norms_stiff = col_norms
J_stiffness_only_raw = J_identification_raw

magn_s, var_s, rank_s, S_s, cond_s = analyze_identifiability(
    J_stiffness_only, col_norms_stiff, J_stiffness_only_raw
)

print("\n================ IDENTIFICATION JACOBIAN (EE + ACCEL) ================")
print(f"Condition number: {cond_num:.2e}")
print(f"Effective rank  : {rank}")



# Mostriamo prima il grafico così l'utente può valutare visivamente le soglie
plot_identifiability(magnitudes, variances)




corr_matrix_svd = np.corrcoef(J_stiffness_only, rowvar=False)

plt.figure(figsize=(10, 8))

# 1) al posto di plt.imshow(...):
plt.pcolormesh(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1, edgecolors='face')
plt.gca().invert_yaxis()          # 2) nuova riga: la riga 0 resta in alto

# 3) colorbar: salvala in una variabile e togli la rasterizzazione
cb = plt.colorbar(label="Correlation coefficient")
cb.solids.set_rasterized(False)

# 4) etichette: +0.5 perché con pcolormesh le celle partono da 0
plt.xticks(np.arange(len(stiffness_base_indices)) + 0.5, stiffness_base_indices, rotation=90)
plt.yticks(np.arange(len(stiffness_base_indices)) + 0.5, stiffness_base_indices)

plt.title("Parameter Correlation Matrix (Stiffness SVD)")
plt.tight_layout()
save_fig("correlation_matrix_stiffness_svd_1")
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


# Mappa: indice GLOBALE (0..8n-1) -> posizione LOCALE dentro J_identification (0..len(stiffness_base_indices)-1)
global_to_local = -np.ones(len(nominal_params), dtype=int)
global_to_local[stiffness_base_indices] = np.arange(len(stiffness_base_indices))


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
selected_mask    = (magn_s > threshold_mag) & (var_s < threshold_var)
selected_indices = stiffness_base_indices[selected_mask]

print(f"➔ Parametri di stiffness selezionati da soglia: {len(selected_indices)} su {len(stiffness_base_indices)}")

# ============================================================
# INCLUSIONE MANUALE MULTIPLA PARAMETRI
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
# PRIMO CALCOLO DEL SISTEMA RIDOTTO (Per vedere le varianze alte)
# =============================================================================

#J_reduced = J_identification[:, selected_indices]
J_reduced = J_identification[:, global_to_local[selected_indices]]

corr_matrix_svd = np.corrcoef(J_reduced, rowvar=False)

plt.figure(figsize=(10, 8))

# 1) al posto di plt.imshow(...):
plt.pcolormesh(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1, edgecolors='face')
plt.gca().invert_yaxis()          # 2) nuova riga: la riga 0 resta in alto

# 3) colorbar: salvala in una variabile e togli la rasterizzazione
cb = plt.colorbar(label="Correlation coefficient")
cb.solids.set_rasterized(False)

# 4) etichette: +0.5 perché con pcolormesh le celle partono da 0
plt.xticks(np.arange(len(selected_labels)) + 0.5, selected_labels, rotation=90)
plt.yticks(np.arange(len(selected_labels)) + 0.5, selected_labels)

plt.title("Parameter Correlation Matrix (Stiffness SVD)")
plt.tight_layout()
save_fig("correlation_matrix_stiffness_svd_2")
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

# 1) al posto di plt.imshow(...):
plt.pcolormesh(Corr_est, cmap='coolwarm', vmin=-1, vmax=1, edgecolors='face')
plt.gca().invert_yaxis()          # 2) nuova riga: la riga 0 resta in alto

# 3) colorbar: salvala in una variabile e togli la rasterizzazione
cb = plt.colorbar(label="Correlation coefficient")
cb.solids.set_rasterized(False)

# 4) etichette: +0.5 perché con pcolormesh le celle partono da 0
plt.xticks(np.arange(len(selected_labels)) + 0.5, selected_labels, rotation=90)
plt.yticks(np.arange(len(selected_labels)) + 0.5, selected_labels)

plt.title("True Estimation Correlation Matrix (pinv(J^T J))")
plt.tight_layout()
save_fig("correlation_matrix_estimation_pinv_1")
plt.show()

# =============================================================================
# 5. PRIMO CALCOLO DEL SISTEMA RIDOTTO (Tabella Varianze e Alert)
# =============================================================================
#col_norms_reduced = col_norms[selected_indices]
#J_reduced_raw = J_identification_raw[:, selected_indices]
col_norms_reduced = col_norms[global_to_local[selected_indices]]
J_reduced_raw = J_identification_raw[:, global_to_local[selected_indices]]
magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(
    J_reduced, col_norms_reduced, J_reduced_raw
)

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
    plot_identifiability(magn_r, var_r, selected_indices=selected_indices)
except TypeError:
    plot_identifiability(magn_r, var_r, title_suffix="(Stiffness Reduced)")
    
Resta = True
while Resta:

    corr_matrix_svd = np.corrcoef(J_reduced, rowvar=False)

    plt.figure(figsize=(10, 8))

    # 1) al posto di plt.imshow(...):
    plt.pcolormesh(corr_matrix_svd, cmap='coolwarm', vmin=-1, vmax=1, edgecolors='face')
    plt.gca().invert_yaxis()          # 2) nuova riga: la riga 0 resta in alto

    # 3) colorbar: salvala in una variabile e togli la rasterizzazione
    cb = plt.colorbar(label="Correlation coefficient")
    cb.solids.set_rasterized(False)

    # 4) etichette: +0.5 perché con pcolormesh le celle partono da 0
    plt.xticks(np.arange(len(selected_labels)) + 0.5, selected_labels, rotation=90)
    plt.yticks(np.arange(len(selected_labels)) + 0.5, selected_labels)

    plt.title("Parameter Correlation Matrix (Stiffness SVD)")
    plt.tight_layout()
    save_fig("correlation_matrix_stiffness_svd_reduced")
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

    # 1) al posto di plt.imshow(...):
    plt.pcolormesh(Corr_est, cmap='coolwarm', vmin=-1, vmax=1, edgecolors='face')
    plt.gca().invert_yaxis()          # 2) nuova riga: la riga 0 resta in alto

    # 3) colorbar: salvala in una variabile e togli la rasterizzazione
    cb = plt.colorbar(label="Correlation coefficient")
    cb.solids.set_rasterized(False)

    # 4) etichette: +0.5 perché con pcolormesh le celle partono da 0
    plt.xticks(np.arange(len(selected_labels)) + 0.5, selected_labels, rotation=90)
    plt.yticks(np.arange(len(selected_labels)) + 0.5, selected_labels)
    plt.title("True Estimation Correlation Matrix (pinv(J^T J))")
    plt.tight_layout()
    save_fig("correlation_matrix_estimation_pinv_reduced")
    plt.show()

    # =============================================================================
    # 5. PRIMO CALCOLO DEL SISTEMA RIDOTTO (Tabella Varianze e Alert)
    # =============================================================================
    #col_norms_reduced = col_norms[selected_indices]
    #J_reduced_raw = J_identification_raw[:, selected_indices]
    col_norms_reduced = col_norms[global_to_local[selected_indices]]
    J_reduced_raw = J_identification_raw[:, global_to_local[selected_indices]]

    magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(
        J_reduced, col_norms_reduced, J_reduced_raw
    )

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

    #J_reduced = J_identification[:, selected_indices]
    #col_norms_reduced = col_norms[selected_indices]
    #J_reduced_raw = J_identification_raw[:, selected_indices]

    J_reduced = J_identification[:, global_to_local[selected_indices]]
    col_norms_reduced = col_norms[global_to_local[selected_indices]]
    J_reduced_raw = J_identification_raw[:, global_to_local[selected_indices]]

    magn_r, var_r, rank_r, S_r, cond_r = analyze_identifiability(
        J_reduced, col_norms_reduced, J_reduced_raw
    )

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
        plot_identifiability(magn_r, var_r, selected_indices=selected_indices)
    except TypeError:
        plot_identifiability(magn_r, var_r, title_suffix="(Reduced)")

    input_resta = input("Vuoi continuare a eliminare parametri? scrivi si o no: ").strip().lower()

    if input_resta == "si":
        Resta = True
    elif input_resta == "no":
        Resta = False
    
# ============================================================
# DEBUG: verifica FK nominale vs pose misurate
# ============================================================
print("\n[DEBUG] Checking nominal FK vs first 3 measured poses...")
for k in range(min(3, len(joint_angles_list))):
    q    = joint_angles_list[k]
    T_pred, _ = fkine_custom_params(q, nominal_params)
    T_meas = measured_poses[k]
    pos_err = np.linalg.norm(T_pred[:3,3] - T_meas[:3,3]) * 1000
    R_err   = rotation_matrix_to_rotvec(T_pred[:3,:3].T @ T_meas[:3,:3])
    rot_err = np.rad2deg(np.linalg.norm(R_err))
    print(f"  Pose {k}: pred={np.round(T_pred[:3,3]*1000,1)} mm | "
          f"meas={np.round(T_meas[:3,3]*1000,1)} mm | "
          f"pos_err={pos_err:.1f} mm | rot_err={rot_err:.2f}°")
    print(f"          pred_R=\n{np.round(T_pred[:3,:3],3)}")
    print(f"          meas_R=\n{np.round(T_meas[:3,:3],3)}")

T_rigid, _  = fkine_custom_params(joint_angles_list[0],
               np.concatenate([nominal_params_rigid, np.zeros(4*config.n_joints)]))
T_flex, _   = fkine_custom_params(joint_angles_list[0], nominal_params)
print("[DEBUG] rigid vs flex diff:", np.max(np.abs(T_rigid - T_flex)))
# Deve essere ~0 (< 1e-10)

n = config.n_joints

# =============================================================================
# Levenberg–Marquardt calibration  (EE + accelerometers)
# =============================================================================

max_iter        = 70
tolerance       = 1e-8

new_params     = nominal_params.copy()
reduced_params = new_params[selected_indices].copy()

# ---- Costruzione della diagonale di W (Task Scaling secondo il paper) ----
# IDENTICA a prima: pesi diversi per blocco EE-posizione / EE-rotazione / accelerometri.
w_diagonal = []
n_poses = len(joint_angles_list)

n_ee_rows = TASK_DIM
n_acc_rows_per_pose = 3 * len(ACCEL_LINK_INDICES)  # tipico, salvo pose con meno link strumentati

weight_pos_sq = (1.0 / reach)**2
weight_rot_sq = 1.0
weight_acc_sq = 0.2 / n_acc_rows_per_pose * n_ee_rows   # riscalato per bilanciare i blocchi

for k in range(n_poses):
    w_diagonal.extend([weight_pos_sq] * 3)  # XYZ posizione
    if TASK_DIM == 6:
        w_diagonal.extend([weight_rot_sq] * 3)  # Angoli di rotazione
    if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
        for link_idx in ACCEL_LINK_INDICES:
            if link_idx in accel_data[k]:
                w_diagonal.extend([weight_acc_sq] * 3)  # Accelerometro XYZ

W_diag = np.array(w_diagonal)
sqrtW  = np.sqrt(W_diag)

# scipy.optimize.least_squares minimizza 0.5*||f(x)||^2 senza un argomento
# "pesi" nativo: il modo standard per ottenere lo stesso funzionale pesato
# sum(W_diag * error^2) e' pre-moltiplicare residuo E Jacobiano per sqrt(W_diag)
# (task scaling "alla radice", equivalente a quello usato nel loop LM manuale).

start_compliance = len(nominal_params_rigid)
is_compliance_sel = selected_indices >= start_compliance


def params_from_x(x):
    """Ricostruisce il vettore parametri completo (8n) dal sotto-vettore
    ottimizzato x, imponendo lo stesso vincolo EItrans2 = EItrans1 sui link
    cilindrici che prima veniva applicato dentro apply_params_update. Il
    floor sulle compliance (>= COMPLIANCE_MIN) e' invece delegato ai bounds
    di least_squares, quindi qui non serve piu' il clip manuale."""
    full = nominal_params.copy()
    full[selected_indices] = x
    for links in CYLINDRICAL_LINKS:
        e1_idx = start_compliance + 4 * links + 2
        e2_idx = start_compliance + 4 * links + 3
        full[e2_idx] = full[e1_idx]
    for links in EQUAL_LINKS:
        if links in MASTER:
            for val in MASTER[links]:
                for i in range(4):
                    full[start_compliance + 4 * val + i] = full[start_compliance + 4 * links + i]

    return full


def residual_fun(x):
    p = params_from_x(x)
    error = build_full_residual(joint_angles_list, measured_poses, accel_data, p)
    return sqrtW * error


def jac_fun(x):
    p = params_from_x(x)
    J = build_full_jacobian(joint_angles_list, p, accel_data, nominal_params_rigid, selected_indices)
    return -sqrtW[:, None] * J


def compute_col_norms(x):
    """Stessa definizione di column scaling usata nel loop LM manuale, con
    gli STESSI due rami a seconda di USE_ACCELEROMETERS (il ramo a slice di
    3 righe presuppone che ogni posa occupi esattamente TASK_DIM righe, il
    che vale SOLO quando non ci sono blocchi accelerometro intercalati)."""
    p = params_from_x(x)
    J = build_full_jacobian(joint_angles_list, p, accel_data, nominal_params_rigid, selected_indices)

    if USE_ACCELEROMETERS:
        col_norms_now = np.linalg.norm(J, axis=0)
        col_norms_now[col_norms_now == 0] = 1.0
        return col_norms_now

    # Nessun accelerometro: ogni posa occupa esattamente TASK_DIM righe,
    # quindi lo slice del blocco posizione (le prime 3) e' allineato.
    slices, current_row = [], 0
    for i in range(n_poses):
        slices.append((current_row, current_row + 3))
        current_row += TASK_DIM

    n_sel = J.shape[1]
    max_norm = np.zeros(n_sel)
    for (ri, rj) in slices:
        for j in range(n_sel):
            max_norm[j] = np.maximum(max_norm[j], np.linalg.norm(J[ri:rj, j]))

    max_norm[max_norm < 1e-12] = 1e-12
    col_norms_now = max_norm / 1e-3
    col_norms_now[col_norms_now < 1.0] = 1.0
    return col_norms_now


col_norms = compute_col_norms(reduced_params)
# x_scale in least_squares e' definito da xs = x / x_scale (variabile
# riscalata) -> Jacobiano scalato colonna j = J[:,j] * x_scale[j].
# Nel loop manuale si usava J_scaled = J @ H con H = diag(1/col_norms),
# cioe' la stessa identica trasformazione: x_scale = 1 / col_norms.
x_scale = 1.0 / col_norms

# Bounds: -inf/+inf sui parametri geometrici (a, alpha, d, theta), floor
# fisico COMPLIANCE_MIN sulle colonne di compliance selezionate (sostituisce
# il clip che prima faceva apply_params_update ad ogni iterazione).
lower = np.full(len(selected_indices), -np.inf)
upper = np.full(len(selected_indices),  np.inf)
lower[is_compliance_sel] = COMPLIANCE_MIN

print("\n================ STARTING CALIBRATION (scipy.optimize.least_squares) ================")
print(f"Optimizing {len(selected_indices)} parameters | "
      f"TASK_DIM={TASK_DIM} | JACOBIAN={JACOBIAN_MODE} | "
      f"ACCELEROMETERS={'ON' if USE_ACCELEROMETERS else 'OFF'}")

result = least_squares(
    residual_fun,
    reduced_params,
    jac=jac_fun,
    x_scale=x_scale,          # column scaling
    method='lm',              # 'lm' non supporta bounds
    ftol=tolerance,
    xtol=tolerance,
    gtol=tolerance,
    max_nfev=max_iter,
    verbose=2,
)

reduced_params = result.x.copy()
new_params = params_from_x(reduced_params)
a_upd, alpha_upd, d_upd, theta_upd, c_links_update = split_params(new_params)

print("\n================ CALIBRATION COMPLETED ================")
print(f"Status: {result.status} ({result.message})")
print(f"Valutazioni funzione: {result.nfev} | Valutazioni Jacobiano: {result.njev}")
print(f"Costo finale 0.5*||f||^2: {result.cost:.6e}")

# ACCELEROMETER CALIBRATION
final_error = build_full_residual(joint_angles_list, measured_poses, accel_data, new_params)

# stessa logica di indicizzazione usata per w_diagonal
idx = 0
ee_rows, acc_rows = [], []
for k in range(n_poses):
    ee_rows.extend(range(idx, idx + TASK_DIM))
    idx += TASK_DIM
    if USE_ACCELEROMETERS and accel_data is not None and k < len(accel_data):
        for link_idx in ACCEL_LINK_INDICES:
            if link_idx in accel_data[k]:
                acc_rows.extend(range(idx, idx + 3))
                idx += 3

ee_rows  = np.array(ee_rows, dtype=int)
acc_rows = np.array(acc_rows, dtype=int)

chi2_ee  = np.sum(W_diag[ee_rows]  * final_error[ee_rows]**2)
chi2_acc = np.sum(W_diag[acc_rows] * final_error[acc_rows]**2)

nu_ee  = len(ee_rows) - len(selected_indices)   # approssimazione: n_righe - parametri, trascurabile se hai molte pose
nu_acc = len(acc_rows) - len(selected_indices)

chi2_red_ee  = chi2_ee  / nu_ee
chi2_red_acc = chi2_acc / nu_acc

print(f"χ² ridotto EE:  {chi2_red_ee:.4f}")
print(f"χ² ridotto ACC: {chi2_red_acc:.4f}")

weight_acc_sq_new = weight_acc_sq * (chi2_red_ee / chi2_red_acc)
print(f"Nuovo peso accelerometro: {weight_acc_sq_new}")

# =============================================================================
# Helper: compute errors for a set of poses
# =============================================================================

def compute_errors(q_list, pose_list, params):
    errors_pos, errors_rot = [], []
    for q, T_meas in zip(q_list, pose_list):
        T_pred, _ = fkine_custom_params(q, params)
        errors_pos.append(T_pred[:3, 3] - T_meas[:3, 3])
        #errors_rot.append(orientation_error(T_pred[:3, :3], T_meas[:3, :3]))
        errors_rot.append(rotation_matrix_to_rotvec(T_meas[:3,:3] @ T_pred[:3,:3].T))
    return np.stack(errors_pos), np.stack(errors_rot)

# =============================================================================
# Identification error metrics
# =============================================================================

errors_pos_ident,      errors_rot_ident      = compute_errors(joint_angles_list, measured_poses, new_params)
errors_pos_ident_init, errors_rot_ident_init = compute_errors(joint_angles_list, measured_poses, nominal_params)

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

print("\n================ IDENTIFICATION RESULTS =================")
print(f"Position RMSE  (updated): {rmse_pos_ident:.3f} mm | STD: {std_pos_ident:.3f} mm")
print(f"Position RMSE  (init)   : {rmse_pos_ident_init:.3f} mm | STD: {std_pos_ident_init:.3f} mm")
if TASK_DIM == 6:
    print(f"Orient. RMSE (updated): {rmse_rot_ident:.4f} rad ({np.rad2deg(rmse_rot_ident):.2f}°) | STD: {std_rot_ident:.4f} rad ({np.rad2deg(std_rot_ident):.2f}°)")
    print(f"Orient. RMSE (init)   : {rmse_rot_ident_init:.4f} rad ({np.rad2deg(rmse_rot_ident_init):.2f}°) | STD: {std_rot_ident_init:.4f} rad ({np.rad2deg(std_rot_ident_init):.2f}°)")

pos_err_ident_mm       = np.linalg.norm(errors_pos_ident,      axis=1) * 1000
pos_err_ident_mm_init  = np.linalg.norm(errors_pos_ident_init, axis=1) * 1000
rot_err_ident_deg      = np.rad2deg(np.linalg.norm(errors_rot_ident,      axis=1))
rot_err_ident_deg_init = np.rad2deg(np.linalg.norm(errors_rot_ident_init, axis=1))



improvement_rmse     = (rmse_pos_ident_init - rmse_pos_ident) / rmse_pos_ident_init * 100
improvement_rmse_rot = (rmse_rot_ident_init - rmse_rot_ident) / rmse_rot_ident_init * 100 \
                       if TASK_DIM == 6 else float('nan')

for i in range(n_poses):   # non range(len(n_poses))
    if errors_pos_ident[i][0] * 1000 > 10:
        print(f" Pose {i} has a large x error {errors_pos_ident[i][0] * 1000:.1f} mm")
        print(f"⚠️  Pose #{i} has a large position error: {np.linalg.norm(errors_pos_ident[i])*1000:.1f} mm")
    if errors_pos_ident[i][2] * 1000 > 13:
        print(f" Pose {i} has a large z error {errors_pos_ident[i][2] * 1000:.1f} mm")
        print(f"⚠️  Pose #{i} has a large position error: {np.linalg.norm(errors_pos_ident[i])*1000:.1f} mm")



print("\n================ EXTRA IDENTIFICATION METRICS =================")
print(f"Max pos error (updated): {np.max(pos_err_ident_mm):.3f} mm")
print(f"Max pos error (init)   : {np.max(pos_err_ident_mm_init):.3f} mm")
print(f"P85/P90/P95 pos        : {np.percentile(pos_err_ident_mm,85):.3f} / "
      f"{np.percentile(pos_err_ident_mm,90):.3f} / "
      f"{np.percentile(pos_err_ident_mm,95):.3f} mm")
print(f"RMSE improvement (pos) : {improvement_rmse:.1f}%")

if TASK_DIM == 6:
    rmse_rot_deg      = np.rad2deg(rmse_rot_ident)
    rmse_rot_deg_init = np.rad2deg(rmse_rot_ident_init)
    improvement_rot_val = (rmse_rot_deg_init - rmse_rot_deg) / rmse_rot_deg_init * 100
    print(f"\n================ EXTRA ORIENTATION METRICS =================")
    print(f"Max orient error (updated): {np.max(rot_err_ident_deg):.3f}°")
    print(f"Max orient error (init)   : {np.max(rot_err_ident_deg_init):.3f}°")
    print(f"P85/P90/P95 orient        : {np.percentile(rot_err_ident_deg,85):.3f} / "
          f"{np.percentile(rot_err_ident_deg,90):.3f} / "
          f"{np.percentile(rot_err_ident_deg,95):.3f}°")
    print(f"RMSE improvement (rot)    : {improvement_rot_val:.1f}%")

# --- Identification plots ---
plt.figure(figsize=(10,4))
plt.hist(pos_err_ident_mm, bins=20, alpha=0.8, edgecolor='black')
plt.xlabel("Position error [mm]"); plt.ylabel("Frequency")
plt.title("Position Error Distribution (Identification, Updated Model)")
plt.grid(alpha=0.5); plt.tight_layout(); 
save_fig("position_error_hist_identification")
plt.show()

if TASK_DIM == 6:
    plt.figure(figsize=(10,4))
    plt.hist(rot_err_ident_deg, bins=20, alpha=0.8, edgecolor='black')
    plt.xlabel("Orientation error [deg]"); plt.ylabel("Frequency")
    plt.title("Orientation Error Distribution (Identification, Updated Model)")
    plt.grid(alpha=0.5); plt.tight_layout(); 
    save_fig("orientation_error_hist_identification")
    plt.show()

plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.boxplot([pos_err_ident_mm_init, pos_err_ident_mm], tick_labels=["Init","Updated"])
plt.ylabel("Position error [mm]"); plt.title("Position Error Comparison (Identification)")
if TASK_DIM == 6:
    plt.subplot(1,2,2)
    plt.boxplot([rot_err_ident_deg_init, rot_err_ident_deg], tick_labels=["Init","Updated"])
    plt.ylabel("Orientation error [deg]"); plt.title("Orientation Error Comparison (Identification)")
plt.tight_layout();     
save_fig("error_comparison_boxplot_identification")
plt.show()

fig = plt.figure(figsize=(7,6))
ax  = fig.add_subplot(111, projection='3d')
ax.scatter(errors_pos_ident[:,0]*1000, errors_pos_ident[:,1]*1000,
           errors_pos_ident[:,2]*1000, s=18)
ax.set_xlabel("Ex [mm]"); ax.set_ylabel("Ey [mm]"); ax.set_zlabel("Ez [mm]")
ax.set_title("3D Position Error (Identification, Updated)")
plt.tight_layout();
save_fig("position_error_3d_identification")
plt.show()

ex_id = errors_pos_ident[:,0]*1000
ey_id = errors_pos_ident[:,1]*1000
ez_id = errors_pos_ident[:,2]*1000
ec_id = np.linalg.norm(errors_pos_ident, axis=1)*1000

plt.figure(figsize=(12,5))
plt.plot(ex_id,'r-o',label='X'); plt.plot(ey_id,'y-o',label='Y')
plt.plot(ez_id,'b-o',label='Z'); plt.plot(ec_id,'k-s',label='Cartesian')
plt.xlabel("Pose index"); plt.ylabel("Position error [mm]")
plt.title("Position Errors for Identification Poses"); plt.grid(True,alpha=0.4); plt.legend()
plt.tight_layout();
save_fig("position_errors_per_pose_identification")
plt.show()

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
plt.tight_layout();     
save_fig("xyz_error_hist_identification")
plt.show()
print("Mean errors [mm] (identification):",
      [round(mean_x,4), round(mean_y,4), round(mean_z,4)])
print("Std deviation [mm] (identification):",
      [round(std_x,4), round(std_y,4), round(std_z,4)])

# =============================================================================
# Load validation data
# =============================================================================

q_val_file    = "joint_configs_validazione_300_290.csv"
pose_val_file = "poses_validazione_100_ee.csv"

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

errors_pos,      errors_rot      = compute_errors(q_val_list, measured_val_poses, new_params)
errors_pos_init, errors_rot_init = compute_errors(q_val_list, measured_val_poses, nominal_params)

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
    print(f"Orient. RMSE (updated): {rmse_rot_mean:.4f} rad ({np.rad2deg(rmse_rot_mean):.2f}°) | STD: {std_rot_mean:.4f} rad ({np.rad2deg(std_rot_mean):.2f}°)")
    print(f"Orient. RMSE (init)   : {rmse_rot_mean_init:.4f} rad ({np.rad2deg(rmse_rot_mean_init):.2f}°) | STD: {std_rot_mean_init:.4f} rad ({np.rad2deg(std_rot_mean_init):.2f}°)")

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
plt.title("Position Error Distribution (Updated Model)")
plt.grid(alpha=0.5); plt.tight_layout(); 
save_fig("position_error_hist_validation")
plt.show()

if TASK_DIM == 6:
    plt.figure(figsize=(10,4))
    plt.hist(rot_err_deg, bins=20, alpha=0.8, edgecolor='black')
    plt.xlabel("Orientation error [deg]"); plt.ylabel("Frequency")
    plt.title("Orientation Error Distribution (Updated Model)")
    plt.grid(alpha=0.5); plt.tight_layout(); 
    save_fig("orientation_error_hist_validation")
    plt.show()

plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.boxplot([pos_err_mm_init, pos_err_mm], tick_labels=["Init","Updated"])
plt.ylabel("Position error [mm]"); plt.title("Position Error Comparison")
if TASK_DIM == 6:
    plt.subplot(1,2,2)
    plt.boxplot([rot_err_deg_init, rot_err_deg], tick_labels=["Init","Updated"])
    plt.ylabel("Orientation error [deg]"); plt.title("Orientation Error Comparison")
plt.tight_layout();     
save_fig("error_comparison_boxplot_validation")
plt.show()

fig = plt.figure(figsize=(7,6))
ax  = fig.add_subplot(111, projection='3d')
ax.scatter(errors_pos[:,0]*1000, errors_pos[:,1]*1000, errors_pos[:,2]*1000, s=18)
ax.set_xlabel("Ex [mm]"); ax.set_ylabel("Ey [mm]"); ax.set_zlabel("Ez [mm]")
ax.set_title("3D Position Error (Validation, Updated)")
plt.tight_layout();
save_fig("position_error_3d_validation")
plt.show()

ex = errors_pos[:,0]*1000; ey = errors_pos[:,1]*1000
ez = errors_pos[:,2]*1000; ec = np.linalg.norm(errors_pos, axis=1)*1000
plt.figure(figsize=(12,5))
plt.plot(ex,'r-o',label='X'); plt.plot(ey,'y-o',label='Y')
plt.plot(ez,'b-o',label='Z'); plt.plot(ec,'k-s',label='Cartesian')
plt.xlabel("Pose index"); plt.ylabel("Position error [mm]")
plt.title("Position Errors for Validation Poses"); plt.grid(True,alpha=0.4); plt.legend()
plt.tight_layout(); 
save_fig("position_errors_per_pose_validation")
plt.show()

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
plt.tight_layout(); 
save_fig("xyz_error_hist_validation")
plt.show()
print("Mean errors [mm] (validation):",
      [round(mean_x_v,4), round(mean_y_v,4), round(mean_z_v,4)])
print("Std deviation [mm] (validation):",
      [round(std_x_v,4), round(std_y_v,4), round(std_z_v,4)])

# =============================================================================
# Save updated parameters
# =============================================================================
param_names  = ['a', 'alpha', 'd', 'theta', 'c_links']
param_values = [a_upd, alpha_upd, d_upd, theta_upd, c_links_update]

print("\n================ UPDATED PARAMETERS =================")
for name, vals in zip(param_names, param_values):
    print(f"  {name}_upd: {np.round(vals, 13)}")