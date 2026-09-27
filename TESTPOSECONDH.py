"""
fk_plot_joint_configs.py

Estratto minimale da calibration_joint_bernoulli_dh.py: legge un file CSV
di configurazioni di giunto (stessa convenzione di lettura usata li' -
colonne sequenziali, una per giunto, nell'ordine del config; gradi per i
giunti rotoidali, metri per i prismatici), calcola la CINEMATICA DIRETTA
RIGIDA (DH nominali dal config, NESSUNA deflessione elastica) per ogni
configurazione, e plotta il manipolatore in 3D (catena di frame di giunto
collegati da segmenti).

Nota importante: qui si usa la FK rigida nominale, non il modello elastico
completo del file originale (forward_elastic_chain + compliance Bernoulli).
Questo script serve per una verifica visiva rapida delle configurazioni
(es. controllare che le pose lette dal CSV abbiano senso geometricamente),
non per la calibrazione vera e propria.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registra il proiettore 3d)
from scipy.spatial.transform import Rotation as Rot

from robot_config_1 import planar_hyrman1 as config


# =============================================================================
# Cinematica diretta rigida (DH) - identica a calibration_joint_bernoulli_dh.py
# =============================================================================

def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,        sa,      ca,      d],
        [0,         0,       0,      1],
    ])


def apply_joint_preprocessing(q_raw):
    """Accoppiamento q2_plus_q1 + inversione di segno, identico all'originale.
    Va sempre applicato prima di costruire i T_local, per coerenza con
    calibration_joint_bernoulli_dh.py."""
    q_eff = np.asarray(q_raw, dtype=float).copy()
    c = config.coupling
    if c.get("enabled", False) and c["type"] == "q2_plus_q1":
        q_eff[c["target"]] += q_eff[c["source"]]
    q_eff = np.array([-q_eff[i] if config.invert_joints[i] else q_eff[i]
                       for i in range(len(q_eff))])
    return q_eff


def compute_rigid_frames_dh(q_raw, a, alpha, d, theta):
    """T_local[i] = trasformata relativa i -> i+1 (DH standard, con la
    variabile di giunto gia' inserita in theta se rotoidale, in d se
    prismatico)."""
    n = config.n_joints
    q_eff = apply_joint_preprocessing(q_raw)

    T_local = []
    for i in range(n):
        if config.joint_type[i] == "R":
            theta_tot = theta[i] + q_eff[i]
            d_tot = d[i]
        else:  # "P"
            theta_tot = theta[i]
            d_tot = d[i] + q_eff[i]
        T_local.append(dh_transform(a[i], alpha[i], d_tot, theta_tot))
    return T_local


def fkine_rigid(q_raw, include_tool=False):
    """Cinematica diretta rigida completa. Ritorna la lista dei frame
    assoluti 4x4 [T_0, T_1, ..., T_n]: T_0 = T_base, T_n = frame flangia
    (nessuna deflessione elastica applicata).

    Se include_tool=True (default) aggiunge in coda un frame ulteriore,
    ottenuto applicando T_TOOL_FOR_PAYLOAD all'ultimo frame di giunto: e'
    il punto fisico dell'utensile esterno montato sulla flangia, quello
    che il tracker misura davvero. Tutte le funzioni EE (print_ee_poses,
    plot_ee_only, confronto con le pose misurate) usano T_actual[-1],
    quindi con include_tool=True lavorano automaticamente sulla punta
    dell'utensile e non sulla flangia nuda."""
    T_local = compute_rigid_frames_dh(q_raw, config.a, config.alpha,
                                       config.d, config.theta_offset)
    T_actual = [config.T_base.copy()]
    T_cum = config.T_base.copy()
    for T_i in T_local:
        T_cum = T_cum @ T_i
        T_actual.append(T_cum.copy())
    if include_tool:
        T_actual.append(T_actual[-1] @ config.T_TOOL_FOR_PAYLOAD)
    return T_actual


# =============================================================================
# Lettura del file di configurazioni di giunto
# =============================================================================

def load_joint_configs(csv_path):
    """Stessa convenzione di calibration_joint_bernoulli_dh.py: colonne
    sequenziali (una per giunto, nell'ordine del config), gradi per i
    giunti rotoidali, metri per i prismatici. Colonne 'id'/'ID'/'Unnamed: 0'
    vengono scartate se presenti."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File non trovato: {csv_path}")

    df = pd.read_csv(csv_path)
    for col in ["id", "ID", "Unnamed: 0"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    if len(df.columns) != config.n_joints:
        raise ValueError(
            f"Il CSV ha {len(df.columns)} colonne ma il robot ne richiede "
            f"esattamente {config.n_joints}. Colonne trovate: {list(df.columns)}"
        )

    raw = df.to_numpy(dtype=float)
    is_rotational = np.array([jt == "R" for jt in config.joint_type])
    conversion = np.where(is_rotational, np.pi / 180.0, 1.0)
    return raw * conversion  # (n_pose, n_joints), radianti per i rotoidali, metri per i prismatici


# =============================================================================
# Lettura delle pose misurate (es. laser tracker) — solo posizione
# =============================================================================

def load_measured_positions(csv_path):
    """Legge un file di pose misurate, separatore ';', con colonne
    'Translation X (m)', 'Translation Y (m)', 'Translation Z (m)' (piu'
    eventuali colonne di orientazione, che qui vengono ignorate come
    richiesto). Ritorna un array (n_pose, 3) in metri."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File non trovato: {csv_path}")
    df = pd.read_csv(csv_path, sep=";",
                      usecols=["Translation X (m)", "Translation Y (m)", "Translation Z (m)"])
    return df.to_numpy(dtype=float)


# =============================================================================
# Confronto EE nominale (FK + tool) vs EE misurato
# =============================================================================

def compare_nominal_vs_measured(joint_configs, measured_positions, print_table=True):
    """Confronta la posizione dell'end-effector (flangia + tool) calcolata
    dalla FK rigida nominale con quella misurata, riga per riga (la
    corrispondenza e' per indice: riga k di joint_configs <-> riga k di
    measured_positions). Ritorna (nominal, measured, diff), tutti (n,3) in
    metri; diff = nominale - misurato."""
    n = len(joint_configs)
    if len(measured_positions) != n:
        raise ValueError(
            f"Numero di configurazioni di giunto ({n}) diverso dal numero "
            f"di pose misurate ({len(measured_positions)}): controlla che "
            f"le righe dei due file si corrispondano una a una."
        )

    nominal = np.array([fkine_rigid(q)[-1][:3, 3] for q in joint_configs])
    diff = nominal - measured_positions

    if print_table:
        norms_mm = np.linalg.norm(diff, axis=1) * 1000.0
        print(f"{'pose':>5}  {'dX (mm)':>10}  {'dY (mm)':>10}  {'dZ (mm)':>10}  {'|d| (mm)':>10}")
        for k in range(n):
            dx, dy, dz = diff[k] * 1000.0
            print(f"{k:5d}  {dx:10.3f}  {dy:10.3f}  {dz:10.3f}  {norms_mm[k]:10.3f}")
        print(f"\nErrore medio: {norms_mm.mean():.3f} mm   "
              f"max: {norms_mm.max():.3f} mm   "
              f"RMS: {np.sqrt((norms_mm**2).mean()):.3f} mm")

    return nominal, measured_positions, diff


def plot_nominal_vs_measured(nominal, measured, ax=None, show=True, save_path=None):
    """Plotta in 3D i punti EE nominali (FK) e misurati (tracker), con un
    segmento grigio che collega ogni coppia corrispondente per visualizzare
    subito dove l'errore e' maggiore."""
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")

    ax.scatter(nominal[:, 0], nominal[:, 1], nominal[:, 2],
               c="tab:blue", s=30, label="nominale (FK)")
    ax.scatter(measured[:, 0], measured[:, 1], measured[:, 2],
               c="tab:orange", s=30, label="misurato (tracker)")
    for p_nom, p_meas in zip(nominal, measured):
        ax.plot([p_nom[0], p_meas[0]], [p_nom[1], p_meas[1]], [p_nom[2], p_meas[2]],
                color="gray", linewidth=0.8, alpha=0.6)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Confronto EE: nominale (FK) vs misurato (tracker)")
    ax.legend()

    all_points = np.vstack([nominal, measured])
    max_range = max((all_points.max(axis=0) - all_points.min(axis=0)).max() / 2.0, 1e-3)
    mid = all_points.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Salvato: {save_path}")
    if show:
        plt.show()
    return ax


def plot_error_histogram(diff, bins=30, ax=None, show=True, save_path=None):
    """Istogramma errore-frequenza: distribuzione della norma dell'errore
    posizionale (nominale vs misurato), in millimetri. diff e' l'array
    (n_pose, 3) restituito da compare_nominal_vs_measured (nominale -
    misurato)."""
    norms_mm = np.linalg.norm(diff, axis=1) * 1000.0

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(norms_mm, bins=bins, color="tab:blue", edgecolor="black", alpha=0.8)
    ax.axvline(norms_mm.mean(), color="tab:red", linestyle="--",
               label=f"media = {norms_mm.mean():.3f} mm")
    ax.axvline(np.median(norms_mm), color="tab:green", linestyle="--",
               label=f"mediana = {np.median(norms_mm):.3f} mm")

    ax.set_xlabel("errore posizionale |d| (mm)")
    ax.set_ylabel("frequenza (numero di pose)")
    ax.set_title("Distribuzione dell'errore: nominale (FK) vs misurato (tracker)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Salvato: {save_path}")
    if show:
        plt.show()
    return ax


def load_measured_orientations(csv_path):
    """Legge dallo stesso file delle pose misurate SOLO l'orientazione
    (colonne 'W_deg', 'P_deg', 'R_deg'), separatamente dalla posizione.
    Convenzione identica a calibration_joint_bernoulli_dh.py: W->roll,
    P->pitch, R->yaw (nomi del tracker, non lo standard roll/pitch/yaw
    "RPY" nell'ordine in cui compaiono nel file). Ritorna un array
    (n_pose, 3, 3) di matrici di rotazione."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File non trovato: {csv_path}")
    df = pd.read_csv(csv_path, sep=";", usecols=["W_deg", "P_deg", "R_deg"])
    wpr_rad = np.radians(df.to_numpy(dtype=float))
    return np.array([euler_to_matrix(w, p, r) for w, p, r in wpr_rad])


def euler_to_matrix(roll, pitch, yaw):
    """Identica a calibration_joint_bernoulli_dh.py."""
    cr, sr = np.cos(roll),  np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw),   np.sin(yaw)
    return np.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [-sp,    cp*sr,             cp*cr            ],
    ])


# =============================================================================
# Confronto orientazione nominale (FK + tool) vs orientazione misurata
# =============================================================================

def compare_orientation_nominal_vs_measured(joint_configs, measured_rotations, print_table=True):
    """Confronta l'orientazione dell'end-effector (flangia + tool) della
    FK rigida nominale con quella misurata, riga per riga (stessa
    corrispondenza per indice usata per la posizione). L'errore per posa e'
    l'angolo (in gradi) della rotazione relativa R_nom @ R_meas.T — una
    singola cifra sintetica, indipendente dalla scelta di parametrizzazione
    (Eulero, assi, ecc.). Ritorna (nominal_R, measured_R, angle_err_deg)."""
    n = len(joint_configs)
    if len(measured_rotations) != n:
        raise ValueError(
            f"Numero di configurazioni di giunto ({n}) diverso dal numero "
            f"di orientazioni misurate ({len(measured_rotations)}): controlla "
            f"che le righe dei due file si corrispondano una a una."
        )

    nominal_R = np.array([fkine_rigid(q)[-1][:3, :3] for q in joint_configs])
    angle_err_deg = np.array([
        Rot.from_matrix(nominal_R[k] @ measured_rotations[k].T).magnitude()
        for k in range(n)
    ]) * 180.0 / np.pi

    if print_table:
        print(f"{'pose':>5}  {'errore angolare (deg)':>22}")
        for k in range(n):
            print(f"{k:5d}  {angle_err_deg[k]:22.4f}")
        print(f"\nErrore medio: {angle_err_deg.mean():.4f} deg   "
              f"max: {angle_err_deg.max():.4f} deg   "
              f"RMS: {np.sqrt((angle_err_deg**2).mean()):.4f} deg")

    return nominal_R, measured_rotations, angle_err_deg


def plot_orientation_error_histogram(angle_err_deg, bins=30, ax=None, show=True, save_path=None):
    """Istogramma errore-frequenza per l'orientazione (errore angolare in
    gradi), analogo a plot_error_histogram ma per l'orientazione."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(angle_err_deg, bins=bins, color="tab:purple", edgecolor="black", alpha=0.8)
    ax.axvline(angle_err_deg.mean(), color="tab:red", linestyle="--",
               label=f"media = {angle_err_deg.mean():.4f} deg")
    ax.axvline(np.median(angle_err_deg), color="tab:green", linestyle="--",
               label=f"mediana = {np.median(angle_err_deg):.4f} deg")

    ax.set_xlabel("errore angolare (deg)")
    ax.set_ylabel("frequenza (numero di pose)")
    ax.set_title("Distribuzione dell'errore di orientazione: nominale (FK) vs misurato (tracker)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Salvato: {save_path}")
    if show:
        plt.show()
    return ax


# =============================================================================
# Stampa a video della sola posa dell'end-effector
# =============================================================================

def print_ee_poses(joint_configs, with_orientation=False):
    """Stampa a video solo la posizione (e opzionalmente l'orientazione RPY
    in gradi) dell'end-effector per ogni configurazione, senza calcolare o
    stampare i frame intermedi della catena."""
    for k, q in enumerate(joint_configs):
        T_ee = fkine_rigid(q)[-1]  # ultimo frame = end-effector
        x, y, z = T_ee[:3, 3]
        if with_orientation:
            roll, pitch, yaw = np.degrees(
                Rot.from_matrix(T_ee[:3, :3]).as_euler("xyz")
            )
            print(f"pose {k:3d}: EE = ({x:8.4f}, {y:8.4f}, {z:8.4f}) m   "
                  f"RPY = ({roll:7.2f}, {pitch:7.2f}, {yaw:7.2f}) deg")
        else:
            print(f"pose {k:3d}: EE = ({x:8.4f}, {y:8.4f}, {z:8.4f}) m")


# =============================================================================
# Plot 3D — solo end-effector
# =============================================================================

def plot_ee_only(joint_configs, ax=None, show=True, save_path=None):
    """Plotta in 3D solo la posizione dell'end-effector per ogni
    configurazione (nessun link/frame intermedio)."""
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")

    ee_points = np.array([fkine_rigid(q)[-1][:3, 3] for q in joint_configs])

    ax.scatter(ee_points[:, 0], ee_points[:, 1], ee_points[:, 2],
               c=np.arange(len(ee_points)), cmap="viridis", s=40)

    for k, p in enumerate(ee_points):
        ax.text(*p, str(k), fontsize=7)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Posizione end-effector — configurazioni di giunto")

    # Aspect ratio 1:1:1
    max_range = (ee_points.max(axis=0) - ee_points.min(axis=0)).max() / 2.0
    mid = ee_points.mean(axis=0)
    max_range = max(max_range, 1e-3)  # evita range nullo se c'e' una sola posa
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Salvato: {save_path}")
    if show:
        plt.show()
    return ax


# =============================================================================
# Plot 3D — catena completa
# =============================================================================

def plot_configs(joint_configs, ax=None, show=True, save_path=None):
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")

    all_points = []
    show_legend = len(joint_configs) <= 15
    for k, q in enumerate(joint_configs):
        T_actual = fkine_rigid(q)
        pts = np.array([T[:3, 3] for T in T_actual])
        all_points.append(pts)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                marker="o", markersize=4, linewidth=1.5,
                label=f"pose {k}" if show_legend else None)
        ax.scatter(*pts[-1], color="red", s=30)  # evidenzia l'end-effector

    all_points = np.vstack(all_points)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Cinematica diretta rigida — configurazioni di giunto")

    # Aspect ratio 1:1:1 (matplotlib 3D non lo garantisce di default)
    max_range = (all_points.max(axis=0) - all_points.min(axis=0)).max() / 2.0
    mid = all_points.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    if show_legend:
        ax.legend(fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Salvato: {save_path}")
    if show:
        plt.show()
    return ax


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    CSV_PATH = "joint_configs_validazione_300_290.csv"  # <-- adatta al percorso del tuo file

    # file delle pose misurate (tracker); metti None per saltare il confronto
    MEASURED_CSV_PATH = "poses_validazione_100_ee.csv"  # <-- adatta al percorso del tuo file

    joint_configs = load_joint_configs(CSV_PATH)
    print(f"✅ Caricate {len(joint_configs)} configurazioni da '{CSV_PATH}'")

    if MEASURED_CSV_PATH is not None:
        measured = load_measured_positions(MEASURED_CSV_PATH)
        print(f"✅ Caricate {len(measured)} pose misurate da '{MEASURED_CSV_PATH}'")

        nominal, measured, diff = compare_nominal_vs_measured(joint_configs, measured)
        plot_nominal_vs_measured(nominal, measured)
        plot_error_histogram(diff)

        measured_R = load_measured_orientations(MEASURED_CSV_PATH)
        print(f"✅ Caricate {len(measured_R)} orientazioni misurate da '{MEASURED_CSV_PATH}'")
        _, _, angle_err_deg = compare_orientation_nominal_vs_measured(joint_configs, measured_R)
        plot_orientation_error_histogram(angle_err_deg)
    else:
        plot_ee_only(joint_configs)

    # print_ee_poses(joint_configs, with_orientation=False)  # de-commenta se preferisci solo il print
    # plot_configs(joint_configs)  # de-commenta per il plot dell'intera catena