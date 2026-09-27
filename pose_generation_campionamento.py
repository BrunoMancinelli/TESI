# conda activate hyrman_env
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import random
import time
import pickle
from spatialmath import SE3
from robot_config_1 import planar_hyrman
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
import matlab
import matlab.engine
import sys
import robot_config_1
from robot_config_1 import RobotConfig  
# ====================================================
# Robot config
# ====================================================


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


# ====================================================
# Seed
# ====================================================
seed = int(time.time() * 1000) % 2**32
np.random.seed(seed)
random.seed(seed)

# ====================================================
# 0. Caricamento Convex Hull dal file di Workspace
# ====================================================
print("--- 0. Caricamento Convex Hull dal file di Workspace ---")
try:
    with open("robot_workspace.pkl", "rb") as f:
        ws_data = pickle.load(f)
    hull_global      = ws_data["hull_object"]
    assi_attivi      = ws_data["assi_attivi_indici"]   # es. [1, 2] per YZ, [0, 1, 2] per XYZ
    dim_effettiva    = ws_data["dimensione_effettiva"]
    # Valori fissi per gli assi non attivi (opzionale nel pkl, default 0.0)
    assi_fissi_valori = ws_data.get(
        "assi_fissi_valori",
        {i: 0.0 for i in range(3) if i not in assi_attivi}
    )
    print(f"Hull caricato correttamente. Dimensione Workspace: {dim_effettiva}D "
          f"(Assi indici: {assi_attivi})\n")
except Exception as e:
    print(f"⚠️  Impossibile caricare 'robot_workspace.pkl'. Fallback a spazio aperto. Errore: {e}")
    hull_global       = None
    assi_attivi       = [0, 1, 2]
    dim_effettiva     = 3
    assi_fissi_valori = {}

# ====================================================
# Utility: coupling
# ====================================================
def apply_coupling(q, config):
    q_out = q.copy()
    c = config.coupling
    if not c.get("enabled", False):
        return q_out
    if c["type"] == "q2_plus_q1":
        q_out[c["target"]] += q_out[c["source"]]
    return q_out

# ====================================================
# DH / MDH dispatch
# ====================================================
def dh_transform_dispatch(a, alpha, d, theta, mdh=True):
    mdh = config.convention
    if mdh:
        return mdh_transform(a, alpha, d, theta)
    else:
        return dh_transform(a, alpha, d, theta)

def mdh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    T = np.zeros((4, 4))
    T[0, 0], T[0, 1], T[0, 3] = ct, -st, a
    T[1, 0], T[1, 1], T[1, 2], T[1, 3] = st*ca, ct*ca, -sa, -d*sa
    T[2, 0], T[2, 1], T[2, 2], T[2, 3] = st*sa, ct*sa,  ca,  d*ca
    T[3, 3] = 1.0
    return T

def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [ 0,     sa,     ca,    d],
        [ 0,      0,      0,    1]
    ])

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
            d_i   = config.d[i]
        else:  # P
            theta = config.theta_offset[i]
            d_i   = config.d[i] + qi
        A = dh_transform_dispatch(config.a[i], config.alpha[i], d_i, theta)
        T = T @ A
    return T

# ====================================================
# Convex Hull check (generalizzato 2D / 3D)
# ====================================================
def tcp_in_convex_hull(q, config, verbose=False):
    if hull_global is None:
        return True
    pos_completa = forward_kinematics(q, config)[:3, 3]
    pos_ridotta  = pos_completa[assi_attivi]
    A = hull_global.equations[:, :-1]
    b = hull_global.equations[:, -1]
    inside = np.all(A @ pos_ridotta + b <= 1e-6)
    if not inside and verbose:
        print(f"❌ Fuori dal Convex Hull! Pos: {np.round(pos_completa, 3)}")
    return inside

# ====================================================
# Orientation check
# ====================================================
def tcp_orientation_valid(q, config, laser_position, angle_threshold_deg):
    T       = forward_kinematics(q, config)
    tcp_pos = T[:3, 3]
    tcp_z   = T[:3, 1]   # asse X (o Z) del TCP secondo la tua convenzione
    to_laser = laser_position - tcp_pos
    norm = np.linalg.norm(to_laser)
    if norm < 1e-6:
        return False
    to_laser /= norm
    angle = np.arccos(np.clip(np.dot(tcp_z, to_laser), -1.0, 1.0))
    return angle <= np.deg2rad(angle_threshold_deg)

# ====================================================
# q3 limits dipendenti da q2
# ====================================================
def q3_limits_from_q2(q2, config):
    c = config.joint_constraints.get("q3_from_q2", None)
    if c is None or not c.get("enabled", False):
        return config.joint_limits[2]
    table  = c["table"]
    q2_vals = np.array([row[0] for row in table])
    q3_mins = np.array([row[1] for row in table])
    q3_maxs = np.array([row[2] for row in table])
    return np.interp(q2, q2_vals, q3_mins), np.interp(q2, q2_vals, q3_maxs)

def sample_random_q(config):
    q    = np.zeros(config.n_joints)
    q[0] = np.random.uniform(*config.joint_limits[0])
    q[1] = np.random.uniform(*config.joint_limits[1])
    q3_min, q3_max = q3_limits_from_q2(q[1], config)
    q3_min = max(q3_min, config.joint_limits[2][0])
    q3_max = min(q3_max, config.joint_limits[2][1])
    if q3_min >= q3_max:
        return None
    q[2] = np.random.uniform(q3_min, q3_max)
    for i in range(3, config.n_joints):
        q[i] = np.random.uniform(*config.joint_limits[i])
    return q

# ====================================================
# Configurazione Generazione
# ====================================================
desired_poses      = 265
poses              = []
joint_angles_list  = []

laser_position      = np.array([8.0, 0.0, 0.0])
angle_threshold_deg = 40.0
DIST_THRESHOLD      = 0.30
MAX_CANDIDATES      = 5000
attempts            = 0

# ====================================================
# 1. Avvio MATLAB Engine
# ====================================================
print("--- 1. Avvio MATLAB Engine ---")
try:
    eng = matlab.engine.start_matlab()
    print("MATLAB avviato correttamente.\n")
except Exception as e:
    print(f"Errore nell'avvio di MATLAB: {e}")

# ====================================================
# 2. GENERAZIONE GRIGLIA DI TARGET ADATTIVA (2D / 3D)
#    I bounds vengono estratti direttamente dai vertici
#    del Convex Hull, NON da config.workspace_limits.
#    Funziona per qualsiasi sottoinsieme di assi attivi.
# ====================================================
print("🚀 Generazione dei target della griglia...")

n_div        = 10   # Risoluzione della griglia per asse
grid_targets = []

if hull_global is not None:
    # -- Bounds dai vertici dell'hull (spazio ridotto) -----------------------
    hull_points = hull_global.points          # (N_vertici, dim_effettiva)
    mins = hull_points.min(axis=0)            # (dim_effettiva,)
    maxs = hull_points.max(axis=0)            # (dim_effettiva,)

    # -- Griglia nello spazio ridotto ----------------------------------------
    axes_ranges  = [np.linspace(mins[k], maxs[k], n_div) for k in range(dim_effettiva)]
    mesh         = np.meshgrid(*axes_ranges, indexing='ij')
    grid_reduced = np.stack([m.ravel() for m in mesh], axis=1)  # (N_tot, dim_effettiva)

    # -- Filtro hull in forma matriciale (veloce) -----------------------------
    A_eq = hull_global.equations[:, :-1]   # (n_facets, dim_effettiva)
    b_eq = hull_global.equations[:, -1]    # (n_facets,)
    inside_mask = np.all(grid_reduced @ A_eq.T + b_eq[np.newaxis, :] <= 1e-6, axis=1)
    grid_reduced_inside = grid_reduced[inside_mask]

    # -- Ricostruzione coordinate 3D complete ---------------------------------
    for pt_rid in grid_reduced_inside:
        pt_3d = np.zeros(3)
        # Assi fissi (non attivi) al loro valore di default
        for ax_idx, val in assi_fissi_valori.items():
            pt_3d[ax_idx] = val
        # Assi attivi dalla griglia
        for k, ax_idx in enumerate(assi_attivi):
            pt_3d[ax_idx] = pt_rid[k]
        grid_targets.append(pt_3d)

else:
    # Fallback: nessun hull → usa i limiti da config
    limits  = config.workspace_limits
    x_space = np.linspace(limits["x"][0], limits["x"][1], n_div) if 0 in assi_attivi else [0.0]
    y_space = np.linspace(limits["y"][0], limits["y"][1], n_div) if 1 in assi_attivi else [0.0]
    z_space = np.linspace(limits["z"][0], limits["z"][1], n_div) if 2 in assi_attivi else [0.0]
    print("sssssssssssssssssss")
    if len(poses) == 1:
        print(limits["x"])
        print(limits["y"])
        print(limits["z"])
    for x in x_space:
        for y in y_space:
            for z in z_space:
                grid_targets.append(np.array([x, y, z]))

random.shuffle(grid_targets)
print(f"Griglia creata: {len(grid_targets)} target validi all'interno dell'Hull.")

# ====================================================
# 3. Loop principale di campionamento
# ====================================================
target_idx = 0
print(f" i giunti sono: {config.n_joints}")
while len(poses) < desired_poses:
    attempts += 1

    if target_idx >= len(grid_targets):
        random.shuffle(grid_targets)
        target_idx = 0

    target_corrente = grid_targets[target_idx]
    target_idx += 1

    best_q    = None
    best_dist = np.inf

    for _ in range(MAX_CANDIDATES):
        q_candidate = sample_random_q(config)
        if q_candidate is None:
            continue

        pos_attuale = forward_kinematics(q_candidate, config)[:3, 3]

        # Distanza calcolata solo sulle coordinate attive
        dist_effettiva_calc = np.linalg.norm(
            pos_attuale[assi_attivi] - target_corrente[assi_attivi]
        )

        if dist_effettiva_calc < DIST_THRESHOLD:
            # Controllo collisioni MATLAB
            if tcp_in_convex_hull(q_candidate, config, verbose=False):
                #print("hull")
                if tcp_orientation_valid(q_candidate, config, laser_position, angle_threshold_deg):
                    #print("or")
                    # Controllo collisioni MATLAB
                    is_collision = eng.check_robot_collision(q_candidate)
                    #print("vai")
                    if not is_collision:
                        best_q    = q_candidate.copy()
                        best_dist = dist_effettiva_calc
                        joint_angles_list.append(best_q)
                        poses.append(pos_attuale)
                        print(f"✅ Pose {len(poses)} trovata! "
                              f"Target: {np.round(target_corrente[assi_attivi], 2)} "
                              f"Dist: {best_dist*100:.1f}cm")
                        break

print(f"\n🎯 Completato: {len(poses)} pose in {attempts} tentativi")

# ====================================================
# 4. Salvataggio Dati (Giunti e TCP)
# ====================================================
joint_angles_np     = np.stack(joint_angles_list)
joint_values_to_save = joint_angles_np.copy()

for i in range(config.n_joints):
    if config.joint_type[i] == "R":
        joint_values_to_save[:, i] = np.degrees(joint_values_to_save[:, i])

df_joints = pd.DataFrame(
    joint_values_to_save,
    columns=[f"q{i+1}_{'deg' if config.joint_type[i]=='R' else 'm'}"
             for i in range(config.n_joints)]
)
df_joints.insert(0, "id", range(1, len(df_joints) + 1))
df_joints.to_csv(
    f"200_joints_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    index=False
)

# ====================================================
# 5. Plot TCP Adattivo (3D + Proiezione 2D intelligente)
# ====================================================
pose_positions = np.stack(poses)
fig = plt.figure(figsize=(15, 7))

# -- Subplot 3D (sempre globale) ---------------------------------------------
ax3d = fig.add_subplot(121, projection='3d')
ax3d.scatter(pose_positions[:, 0], pose_positions[:, 1], pose_positions[:, 2],
             color='blue', s=30, alpha=0.6, label='TCP Poses')
ax3d.scatter(laser_position[0], laser_position[1], laser_position[2],
             color='red', s=100, marker='*', label='Laser')
ax3d.set_xlabel('X [m]')
ax3d.set_ylabel('Y [m]')
ax3d.set_zlabel('Z [m]')
ax3d.set_title('Distribuzione TCP 3D')
ax3d.legend()
'''
# -- Subplot 2D adattivo -----------------------------------------------------
ax2d = fig.add_subplot(122)

AXIS_LABELS = {0: 'X [m]', 1: 'Y [m]', 2: 'Z [m]'}

if dim_effettiva == 2:
    idx_oriz, idx_vert = assi_attivi[0], assi_attivi[1]
    lbl_oriz = AXIS_LABELS[idx_oriz]
    lbl_vert = AXIS_LABELS[idx_vert]

    ax2d.scatter(pose_positions[:, idx_oriz], pose_positions[:, idx_vert],
                 color='blue', s=30, alpha=0.6, label='TCP Poses', zorder=3)
    ax2d.scatter(laser_position[idx_oriz], laser_position[idx_vert],
                 color='red', s=100, marker='*', label='Laser', zorder=4)

    if hull_global is not None:
        from scipy.spatial import convex_hull_plot_2d
        legend_labels = ax2d.get_legend_handles_labels()[1]
        for simplex in hull_global.simplices:
            ax2d.plot(
                hull_global.points[simplex, 0],
                hull_global.points[simplex, 1],
                'r-', lw=2,
                label='Convex Hull' if 'Convex Hull' not in legend_labels else ""
            )

    ax2d.set_title(
        f"Proiezione Piano {lbl_oriz[0]}{lbl_vert[0]} con Convex Hull"
    )

else:
    # Robot 3D → proiezione XY dall'alto come default
    idx_oriz, idx_vert = 0, 1
    lbl_oriz, lbl_vert = AXIS_LABELS[0], AXIS_LABELS[1]
    ax2d.scatter(pose_positions[:, 0], pose_positions[:, 1],
                 color='blue', s=30, alpha=0.6, label='TCP Poses')
    ax2d.scatter(laser_position[0], laser_position[1],
                 color='red', s=100, marker='*', label='Laser')
    ax2d.set_title("Proiezione Piano XY (Vista dall'alto)")

ax2d.set_xlabel(lbl_oriz)
ax2d.set_ylabel(lbl_vert)
ax2d.grid(True, linestyle='--', alpha=0.5)
ax2d.legend()
ax2d.axis('equal')

plt.tight_layout()
plt.show()

'''
# ====================================================
# Plot joint angles (scatter plots) with uniform dense grid
# ====================================================
fig, axes = plt.subplots(config.n_joints, 1, figsize=(12, 20), sharex=True)
joint_labels = []
for i in range(config.n_joints):
    joint_labels.append(f'$\\theta_{i+1}$')

for i in range(config.n_joints):
    if config.joint_type[i] == "R":
        values = np.degrees([q[i] for q in joint_angles_list])
    else:
        values = [q[i] for q in joint_angles_list]    
    axes[i].scatter(
        range(len(joint_angles_list)),
            values,
            marker='x', color='blue'
        
    )

    axes[i].set_ylabel(joint_labels[i])

    # Griglia unica, fitta e tecnica
    axes[i].grid(True, linestyle='--', linewidth=0.5, alpha=0.8)

axes[-1].set_xlabel("Pose index")
plt.tight_layout(pad=1.0)
plt.tight_layout()
plt.show()
