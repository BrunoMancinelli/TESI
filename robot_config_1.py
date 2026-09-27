# robot_config.py
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np
from spatialmath import SE3


@dataclass
class RobotConfig:
    """
    Contains all kinematic parameters and robot-specific flags.

    Virtual joints
    --------------
    use_virtual_joints   : bool
        If True, 2 extra angular parameters (δθ, δα) per link are appended
        to the flat parameter vector, bringing the total from 4n to 6n.
        Each virtual joint is a pure-rotation DH frame inserted at the
        geometric mid-point of the corresponding link, i.e. exactly where
        an accelerometer (used as inclinometer) is physically mounted.

    virtual_joint_links  : List[int]  (0-based)
        Which links carry a virtual joint / accelerometer.
        Typically all links: [0, 1, 2, ..., n-1].
        Links NOT in this list get an identity frame (no extra parameters).
    """
    alpha:          np.ndarray
    a:              np.ndarray
    d:              np.ndarray
    theta_offset:   np.ndarray
    
    invert_joints:  List[bool]
    joint_limits:   List[Tuple[float, float]]
    convention:     bool          # True = MDH,  False = classic DH
    n_joints:       int = int
    joint_type:     List[str] = field(default_factory=list)   # "R" | "P"
    coupling:       dict = field(default_factory=dict)
    joint_constraints: dict = field(default_factory=dict)
    # Sostituisci il primo "=" con ":"
    ACCEL_LINK_INDICES: np.ndarray = field(default_factory=lambda : np.array([]))
    R_COM_LOCAL: List[np.ndarray]= field(default_factory=list)
    R_COM_LOCAL_LINK: List[np.ndarray]= field(default_factory=list)
    L_BEAM_REAL:    np.ndarray = field(default_factory=lambda : np.array([]))
    EA_LIST: np.ndarray = field(default_factory=lambda : np.array([]))
    EITRANS1_LIST: np.ndarray = field(default_factory=lambda : np.array([]))
    EITRANS2_LIST: np.ndarray = field(default_factory=lambda : np.array([]))
    GJ_LIST: np.ndarray = field(default_factory=lambda : np.array([]))
    CYLINDRICAL_LINKS : np.ndarray = field(default_factory=lambda : np.array([])) 
    EQUAL_LINKS : np.ndarray = field(default_factory=lambda : np.array([])) 
    link_beam_axis: List[str] = field(default_factory=list)
    link_beam_axis_real: List[str] = field(default_factory = list)
    link_beam_axis_split: List[str] = field(default_factory = list)
    link_guided_length: List[float] = field(default_factory=list)  # [m] 0.0=libero, >0=guidato
    link_masses: dict = field(default_factory=dict)
    # Base transform (4×4)
    T_base: np.ndarray = field(default_factory=lambda: np.eye(4))
    T_TOOL_FOR_PAYLOAD: np.ndarray = field(default_factory=lambda: np.eye(4))
    # Workspace limits
    workspace_limits: dict = field(default_factory=dict)

    # Parallel-link compensation (optional)
    parallel_link:  bool = False
    coupled_master: int  = None
    coupled_slave:  int  = None

    # ------------------------------------------------------------------ #
    #  Virtual-joint settings  (NEW)                                       #
    # ------------------------------------------------------------------ #
    use_virtual_joints:  bool       = False
    virtual_joint_links: List[int]  = field(default_factory=list)

    LINK_SPLIT_MAP : dict = field(default_factory=dict)
    MASTER : dict = field(default_factory=dict)
# ============================================================
# FANUC CONFIGURATION
# ============================================================

fanuc_config = RobotConfig(
    n_joints=6,
    alpha=np.deg2rad([0, -90, 0, -90, 90, -90]),
    a=np.array([0, 0.500, 1.700, 0.350, 0, 0], dtype=np.float64),
    d=np.array([1.300, 0, 0, 1.500, 0, 0.6], dtype=np.float64),
    theta_offset=np.deg2rad([0, -90, 0, 0, 0, 0]),
    invert_joints=[False, False, True, True, True, True],
    joint_type=["R", "R", "R", "R", "R", "R"],
    convention=True,   # MDH
    coupling={
        "enabled": True,
        "type": "q2_plus_q1",
        "target": 2,
        "source": 1,
    },
    joint_limits=[
        (np.deg2rad(-165), np.deg2rad(165)),
        (np.deg2rad(-70),  np.deg2rad(90)),
        (np.deg2rad(-170), np.deg2rad(160)),
        (np.deg2rad(-360), np.deg2rad(360)),
        (np.deg2rad(-120), np.deg2rad(120)),
        (np.deg2rad(-360), np.deg2rad(360)),
    ],
    joint_constraints={
        "q3_from_q2": {
            "enabled": True,
            "table": [
                (-70, -10, 160), (-60, -20, 150), (-50, -30, 140),
                (-40, -40, 130), (-30, -50, 120), (-20, -60, 110),
                (-10, -70, 100), (0, -80, 90),   (10, -90, 80),
                (20, -100, 70),  (30, -110, 60),  (40, -120, 50),
                (50, -130, 40),  (60, -140, 30),  (70, -150, 20),
                (80, -160, 10),  (90, -170, 0),
            ],
        }
    },
    T_base=SE3(0, 0, -1.3).A,
    workspace_limits={
        "x": (-0.5, 3.650),
        "y": (-3.500, 2.300),
        "z": (-0.500, 3.000),
        "reach_max": 3.734,
    },
    parallel_link=True,
    coupled_master=1,
    coupled_slave=2,
    # virtual joints OFF for Fanuc by default — enable if needed
    use_virtual_joints=False,
    virtual_joint_links=[0, 1, 2, 3, 4, 5],
)


# ============================================================
# GENERIC CONFIGURATION (optional)
# ============================================================

generic_config = RobotConfig(
    n_joints=6,
    alpha=np.deg2rad([0, -90, 0, -90, 90, -90]),
    a=np.array([0, 0.150, 0.300, 0.0, 0, 0]),
    d=np.array([0.4, 0, 0, 0.3, 0, 0.1]),
    theta_offset=np.zeros(6),
    invert_joints=[False]*6,
    joint_type=["R", "R", "P", "R", "R", "R"],
    convention=False,   # classic DH
    coupling={"enabled": False},
    joint_limits=[
        (np.deg2rad(-165), np.deg2rad(165)),
        (np.deg2rad(-70),  np.deg2rad(90)),
        (np.deg2rad(-170), np.deg2rad(160)),
        (np.deg2rad(-360), np.deg2rad(360)),
        (np.deg2rad(-120), np.deg2rad(120)),
        (np.deg2rad(-360), np.deg2rad(360)),
    ],
    T_base=np.eye(4),
    workspace_limits={
        "x": (-0.5, 2.0),
        "y": (-2.0, 2.0),
        "z": (-0.2, 2.5),
        "reach_max": 2.5,
    },
    parallel_link=False,
    use_virtual_joints=False,
    virtual_joint_links=list(range(6)),
)


# ============================================================
# PLANAR HYRMAN — 5-DOF  (prismatic + 4 revolute)
# ============================================================

planar_hyrman = RobotConfig(
    n_joints=5,
    alpha=np.deg2rad([90, 0, 0, 0, 0]),
    a=np.array([0, 0.75, 0.75, 0.75, 0.65]),
    d=np.zeros(5),
    theta_offset=np.deg2rad([90, 90, 0, 0, 0]),
    invert_joints=[False]*5,
    joint_type=["P", "R", "R", "R", "R"],
    convention=False,   # classic DH
    coupling={"enabled": False},
    joint_limits=[
        (-0.3, 0.9),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-97), np.deg2rad(97)),
    ],
    workspace_limits={
        "x": [-0.01, 0.01],
        "y": [0,     2.67],
        "z": [-1.90, 2.59],
        "reach_max": 1,
    },
    T_base = np.array([
        [ 0,  0,  1,  0],   # X_new = Z_old
        [ 0, -1,  0,  0],   # Y_new = -Y_old
        [ 1,  0,  0,  0],   # Z_new = X_old
        [ 0,  0,  0,  1]
    ]),

    link_masses= {
        "link1": 1265.0*0.1,
        "link2": 194.0,
        "link3": 194.0,
        "link4": 194.0,
        "link5": 187.0,
    },    
    EA_LIST = np.array([
        3.4688e-10, 3.7000e-10, 3.7000e-10, 3.7000e-10, 5.4113e-10
    ]),

    GJ_LIST = np.array([
        2.5907e-08, 2.9580e-08, 2.9580e-08, 2.9580e-08, 3.3113e-08
    ]),

    EITRANS1_LIST = np.array([
        2.1501e-08, 2.2934e-08, 2.2934e-08, 2.2934e-08, 1.8038e-08
    ]),

    EITRANS2_LIST = np.array([
        1.8066e-08, 2.1926e-08, 2.1926e-08, 2.1926e-08, 4.0584e-08
    ]),
    R_COM_LOCAL = [
        np.array([0.0,    -0.04,    0.0]),      # 0.04
        np.array([-0.190,   0.0,     0.0]),      # 0.56
        np.array([-0.190,   0.0,     0.0]),      # 0.56
        np.array([-0.190,   0.0,     0.0]),      # 0.56
        np.array([-0.180,   0.0,     0.0]),      # 0.47
    ],
    #distanza com da base link, da usare per ratio
    R_COM_LOCAL_LINK = [
        np.array([0.0,    0.04,    0.0]),      # 0.04
        np.array([0.56,   0.0,     0.0]),      # 0.56
        np.array([0.56,   0.0,     0.0]),      # 0.56
        np.array([0.56,   0.0,     0.0]),      # 0.56
        np.array([0.47,   0.0,     0.0]),      # 0.47
    ],

    link_beam_axis_real = [
    np.array([ 0.0, 1,  0]),
    np.array([1,   0.0, 0.0]),
    np.array([1,   0.0, 0.0]),
    np.array([1,   0.0, 0.0]),
    np.array([1,   0.0, 0.0]),
    ],
    link_beam_axis_split= [
        np.array([ 0.0, -1,  0]),
        np.array([-1,   0.0, 0.0]),
        np.array([-1,   0.0, 0.0]),
        np.array([-1,   0.0, 0.0]),
        np.array([-1,   0.0, 0.0]),
    ],
    parallel_link=False,
    link_guided_length = [
        2.92,   # Link 0 — colonna prismatica su carrello, guida lunga 2.92m
        0.0,    # Link 1 — rotoidale, non applicabile
        0.0,    # Link 2 — rotoidale, non applicabile
        0.0,    # Link 3 — rotoidale, non applicabile
        0.0,    # Link 4 — rotoidale, non applicabile
    ],
    # ---- Virtual joints ON ----
    # One virtual joint per link, placed at mid-link (= accelerometer location).
    # Each virtual joint adds 2 angular parameters: δθ_i (rot. around z)
    # and δα_i (rot. around x), modelling small geometric misalignments.
    use_virtual_joints=True,
    virtual_joint_links=[0, 1, 2, 3, 4],   # all 5 links instrumented

    L_BEAM_REAL = np.array([
    0.480, 0.750, 0.750, 0.750, 0.650
    ]),    
)

planar_hyrman1 = RobotConfig(
    n_joints=12,
    alpha=np.deg2rad([90, 0, 0, 0, 0,90,-90,90,0,-90,90,0]),
    a=np.array([0, 0.75, 0.75, 0.75, 0.65,0,0,0,0,0,0,0]),
    d=np.array([0,0,0,0,0,0,0.62,0,1.089,0,0,0.433]),
    theta_offset=np.deg2rad([90, 90, 0, 0, 0,90,0,0,0,0,0,0]),
    invert_joints=[False]*12,
    joint_type=["P", "R", "R", "R", "R", "R", "R", "R","P","R","R","R"],
    convention=False,   # classic DH
    coupling={"enabled": False},
    joint_limits=[
        (-0.3, 0.3),
        (np.deg2rad(-50), np.deg2rad(50)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-179), np.deg2rad(179)),
        (np.deg2rad(-97), np.deg2rad(97)),   
        (0.0, 0.48),
        (np.deg2rad(-95), np.deg2rad(95)),
        (np.deg2rad(-97), np.deg2rad(97)),
        (np.deg2rad(-170), np.deg2rad(170)),          
    ],
    workspace_limits={
        "x": [0.25, 5.9],
        "y": [-5.2,     5.2],
        "z": [-0.10, 1.9],
        "reach_max": 5.042,
    },
    T_base = np.array([
        [ 0,  0,  1,  0],   # X_new = Z_old
        [ 0, -1,  0,  0],   # Y_new = -Y_old
        [ 1,  0,  0,  0],   # Z_new = X_old
        [ 0,  0,  0,  1]
    ]),

    T_TOOL_FOR_PAYLOAD = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0.],
            [0, 0, 1, 0.],
            [0, 0, 0, 1]
    ]),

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
    ],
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
    ],

    link_masses= {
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
    },

    link_beam_axis_real = [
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
    ],
    link_beam_axis_split= [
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
    ],
    
    EA_LIST = np.array([
        3.4688e-10, 3.7000e-10, 3.7000e-10, 3.7000e-10, 5.4113e-10, 1.4925e-10,
        2.7425e-10, 2.4874e-10, 0.0,        4.6673e-10, 4.7015e-10, 7.6224e-10
    ]),

    GJ_LIST = np.array([
        2.5907e-08, 2.9580e-08, 2.9580e-08, 2.9580e-08, 3.3113e-08, 8.3878e-09,
        1.8879e-08, 1.4100e-08, 0.0,        6.4468e-08, 1.2616e-07, 2.2764e-07
    ]),

    EITRANS1_LIST = np.array([
        2.1501e-08, 2.2934e-08, 2.2934e-08, 2.2934e-08, 1.8038e-08, 6.3712e-09,
        1.4340e-08, 1.0710e-08, 0.0,        4.8968e-08, 9.5827e-08, 1.7291e-07
    ]),

    EITRANS2_LIST = np.array([
        1.8066e-08, 2.1926e-08, 2.1926e-08, 2.1926e-08, 4.0584e-08, 6.3712e-09,
        1.4340e-08, 1.0710e-08, 0.0,        4.8968e-08, 9.5827e-08, 1.7291e-07
    ]),
    #EA_LIST = np.array([
    #    3.4690e-10, 3.7000e-10, 3.7000e-10, 3.7000e-10, 5.4110e-10, 1.4920e-10,
    #    2.7420e-10, 2.487e-10, 0.0, 4.6670e-10, 4.7020e-10, 7.6220e-10
    #]),

    #GJ_LIST = np.array([
    #    2.5907e-08, 2.9580e-08, 2.774973e-07, 2.468329e-07, 3.3113e-08, 1.45922292e-05,
    #    1.8879e-08, 1.410e-08, 0.0, 6.4468e-08, 1.2616e-07, 2.2764e-07
    #]),

    #EITRANS1_LIST = np.array([
    #    2.1501e-08, 2.2934e-08, 2.2934e-08, 2.2934e-08, 1.8038e-08, 6.3712e-09,
    #    1.4340e-08, 1.071e-08, 0.0, 4.8968e-08, 9.5827e-08, 1.7291e-07
    #]),

    #EITRANS2_LIST = np.array([
    #    1.8066e-08, 2.614566e-07, 2.1926e-08, 2.1926e-08, 4.0584e-08, 6.3712e-09,
    #    1.4340e-08, 1.071e-08, 0.0, 4.8968e-08, 9.5827e-08, 1.7291e-07
    #]),    
    ACCEL_LINK_INDICES = np.array([1, 2, 3, 4,5,6,7,8,9,10,11]),  
    CYLINDRICAL_LINKS = np.array([5,6,7,9,10]),
    EQUAL_LINKS = np.array([1,2,3,4]),
    MASTER = {1:[2,3]},
    parallel_link=False,
    link_guided_length = [
        2.92,   # Link 0 — colonna prismatica su carrello, guida lunga 2.92m
        0.0,    # Link 1 — rotoidale, non applicabile
        0.0,    # Link 2 — rotoidale, non applicabile
        0.0,    # Link 3 — rotoidale, non applicabile
        0.0,    # Link 4 — rotoidale, non applicabile
        0.0,    # Link 1 — rotoidale, non applicabile
        0.0,    # Link 2 — rotoidale, non applicabile
        0.0,    # Link 3 — rotoidale, non applicabile 
        0.0,    # Link 3 — rotoidale, non applicabile 
        0.0,    # Link 3 — rotoidale, non applicabile 
        0.0,    # Link 3 — rotoidale, non applicabile 
        0.0,    # Link 3 — rotoidale, non applicabile      
    ],
    # ---- Virtual joints ON ----
    # One virtual joint per link, placed at mid-link (= accelerometer location).
    # Each virtual joint adds 2 angular parameters: δθ_i (rot. around z)
    # and δα_i (rot. around x), modelling small geometric misalignments.
    use_virtual_joints=True,
    virtual_joint_links=[ 1, 2, 3, 4,5,6,7,8,9,10,11],   # all 5 links instrumented
    LINK_SPLIT_MAP = {5: 6, 7: 8, 9: 8, 10: 11},
    L_BEAM_REAL = np.array([
    0.480, 0.750, 0.750, 0.750, 0.650, 0.293,
    0.327, 0.753, 0.0, 0.336, 0.29, 0.173
    ]),
    
)