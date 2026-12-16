# Physics-Informed Anomaly Detection (PIAD) on Cyber-Physical Systems (HAI Dataset)

## 1. Project Overview & Objectives
Industrial Control Systems (ICS) and Cyber-Physical Systems (CPS) manage critical physical infrastructures such as power generation facilities, chemical plants, and water treatment networks. Data-driven anomaly detection models (e.g., standard Autoencoders or LSTMs) evaluate reconstruction or forecasting errors blindly without awareness of physical laws. Consequently, they suffer from high false positive rates and vulnerability to coordinated, stealthy false-data injection (FDI) attacks.

The objective of this project is to develop a **Physics-Informed Anomaly Detection (PIAD)** framework for the **HAI 23.05** benchmark dataset. By encoding first-principle dynamic constraints (mass conservation, valve-flow hydrodynamics, and turbine torque balance) directly into neural network loss functions, the model:
1. Learns the nominal operational envelope from uncorrupted multi-variate training data.
2. Penalizes state reconstructions that violate physical invariants.
3. Detects stealthy sensor spoofing, actuator jamming, and setpoint manipulation attacks.
4. Provides physics-residual explainability to pinpoint the targeted physical subsystem.

---

## 2. Dataset Architecture & Subsystems
The **HAI 23.05** dataset captures real-time physical dynamics from a multi-process cyber-physical testbed coupled with hardware-in-the-loop (HIL) simulation:

```
+-----------------------------------------------------------------------------+
|                               HAI Testbed                                   |
+----------------------+----------------------+-------------------------------+
|  Process 1 (P1):     |  Process 2 (P2):     |  Process 3 (P3):              |
|  Boiler System       |  Turbine & Rotor     |  Water Treatment & Pump       |
|  (Emerson Ovation)   |  (GE Mark-VIe)       |  (Siemens S7-300 PLC)         |
+----------------------+----------------------+-------------------------------+
|                      Process 4 (P4): HIL Simulator (dSPACE SCALEXIO)        |
+-----------------------------------------------------------------------------+
```

### Physical Subsystems:
1. **Process 1 ($P1$) - Boiler System:** Regulates water level, feed flow, steam generation, pressure, and thermal loop parameters via an Emerson Ovation DCS.
2. **Process 2 ($P2$) - Turbine System:** Controls steam turbine RPM, governor speed demand, and shaft vibration diagnostics via a GE Mark-VIe DCS.
3. **Process 3 ($P3$) - Water Treatment System:** Manages water purification, chemical buffering, reservoir tanks, and high-pressure pumping cycles via Siemens S7-300 PLCs.
4. **Process 4 ($P4$) - HIL Simulator:** Emulates cross-system thermodynamic and fluid dynamic feedback using dSPACE SCALEXIO.

---

## 3. Data Structure & Storage Organization

### 3.1 Repository File Organization
```text
data/
└── raw/
    └── hai-23.05/
        ├── hai-train1.csv       # Training Split 1 (Normal Operation, 280,800 rows)
        ├── hai-train2.csv       # Training Split 2 (Normal Operation, 291,600 rows)
        ├── hai-train3.csv       # Training Split 3 (Normal Operation, 126,000 rows)
        ├── hai-train4.csv       # Training Split 4 (Normal Operation, 198,000 rows)
        ├── hai-test1.csv        # Test Split 1 (54,000 rows, 14 Attack Windows)
        ├── hai-test2.csv        # Test Split 2 (230,400 rows, 38-40 Attack Windows)
        ├── label-test1.csv      # Ground Truth Binary Attack Labels (Column: 'label')
        ├── label-test2.csv      # Ground Truth Binary Attack Labels (Column: 'label')
        ├── summary_label1.txt   # Interval and Duration Breakdown (Test 1)
        └── summary_label2.txt   # Interval and Duration Breakdown (Test 2)
```

### 3.2 Dataset Summary
- **Sampling Interval:** $1\text{ second}$ ($1\text{ Hz}$).
- **Column Count:** $87$ columns (1 `timestamp` + 86 process tags).
- **Data Completeness:** $0$ missing values across all splits.
- **Attack Density:** Attacks represent $5.49\%$ of `test1` (2,981 points) and $3.79\%$ of `test2` time frames.

---

## 4. Comprehensive Tag Dictionary (All 86 Features)

*Nomenclature Convention:*
- `D`: Demand / Target setpoint signal sent by controller.
- `Z` / `R`: Actual measured feedback response from sensor/actuator.

### 4.1 Process 1: Boiler Subsystem (36 Tags)
| Tag Name | Type | Unit / Range | Physical Meaning |
| :--- | :--- | :--- | :--- |
| `P1_LIT01` | Sensor | $\text{mm}$ | Boiler drum water level |
| `P1_FT01` | Sensor | $\text{L/h}$ | Primary feedwater inflow rate (transmitter reading) |
| `P1_FT01Z` | Sensor | $\text{L/h}$ | Primary feedwater inflow rate (process feedback) |
| `P1_FT02` | Sensor | $\text{L/h}$ | Secondary feedwater inflow rate |
| `P1_FT02Z` | Sensor | $\text{L/h}$ | Secondary feedwater inflow rate feedback |
| `P1_FT03` | Sensor | $\text{L/h}$ | Steam discharge outflow rate |
| `P1_FT03Z` | Sensor | $\text{L/h}$ | Steam discharge outflow rate feedback |
| `P1_PIT01` | Sensor | $\text{bar}$ | Boiler internal drum pressure |
| `P1_PIT01_HH` | Sensor | Binary/Alarm | High-High drum pressure safety alarm flag |
| `P1_PIT02` | Sensor | $\text{bar}$ | Steam outlet pipeline pressure |
| `P1_TIT01` | Sensor | $^\circ\text{C}$ | Boiler feedwater inlet water temperature |
| `P1_TIT02` | Sensor | $^\circ\text{C}$ | Boiler internal water/steam temperature |
| `P1_TIT03` | Sensor | $^\circ\text{C}$ | Superheated steam outlet temperature |
| `P1_FCV01D` | Actuator | $\%$ | Flow Control Valve 01 opening demand |
| `P1_FCV01Z` | Actuator | $\%$ | Flow Control Valve 01 actual position |
| `P1_FCV02D` | Actuator | $\%$ | Flow Control Valve 02 opening demand |
| `P1_FCV02Z` | Actuator | $\%$ | Flow Control Valve 02 actual position |
| `P1_FCV03D` | Actuator | $\%$ | Flow Control Valve 03 opening demand |
| `P1_FCV03Z` | Actuator | $\%$ | Flow Control Valve 03 actual position |
| `P1_LCV01D` | Actuator | $\%$ | Level Control Valve 01 opening demand |
| `P1_LCV01Z` | Actuator | $\%$ | Level Control Valve 01 actual position |
| `P1_PCV01D` | Actuator | $\%$ | Pressure Control Valve 01 opening demand |
| `P1_PCV01Z` | Actuator | $\%$ | Pressure Control Valve 01 actual position |
| `P1_PCV02D` | Actuator | $\%$ | Pressure Control Valve 02 opening demand |
| `P1_PCV02Z` | Actuator | $\%$ | Pressure Control Valve 02 actual position |
| `P1_PP01AD` | Actuator | Binary | Feedwater Pump 01A start/stop demand |
| `P1_PP01AR` | Sensor | Binary | Feedwater Pump 01A running state |
| `P1_PP01BD` | Actuator | Binary | Feedwater Pump 01B start/stop demand |
| `P1_PP01BR` | Sensor | Binary | Feedwater Pump 01B running state |
| `P1_PP02D` | Actuator | Binary | Auxiliary Pump 02 demand |
| `P1_PP02R` | Sensor | Binary | Auxiliary Pump 02 running state |
| `P1_PP04` | Sensor | $\text{Hz / RPM}$ | Feedwater pump frequency / speed measurement |
| `P1_PP04D` | Actuator | $\text{Hz / RPM}$ | Feedwater pump frequency demand |
| `P1_PP04SP` | Control | $\text{RPM}$ | Feedwater pump speed controller setpoint |
| `P1_SOL01D` | Actuator | Binary | Solenoid Valve 01 trip demand |
| `P1_SOL03D` | Actuator | Binary | Solenoid Valve 03 trip demand |
| `P1_STSP` | Control | Binary/Value | Steam process start/stop setpoint parameter |

### 4.2 Process 2: Turbine Subsystem (24 Tags)
| Tag Name | Type | Unit / Range | Physical Meaning |
| :--- | :--- | :--- | :--- |
| `P2_SIT01` | Sensor | $\text{RPM}$ | Turbine rotor rotational shaft speed |
| `P2_AutoSD` | Control | $\text{RPM / %}$ | Automatic speed demand setpoint |
| `P2_ManualSD` | Control | $\text{RPM / %}$ | Manual speed demand setpoint |
| `P2_AutoGO` | Control | Binary | Automatic Governor control mode |
| `P2_ManualGO` | Control | Binary | Manual Governor control mode |
| `P2_VIBTR01` | Sensor | $\mu\text{m}$ | Turbine bearing #1 vibration amplitude |
| `P2_VIBTR02` | Sensor | $\mu\text{m}$ | Turbine bearing #2 vibration amplitude |
| `P2_VIBTR03` | Sensor | $\mu\text{m}$ | Turbine bearing #3 vibration amplitude |
| `P2_VIBTR04` | Sensor | $\mu\text{m}$ | Turbine bearing #4 vibration amplitude |
| `P2_VT01` | Sensor | $\text{mm/s}$ | Overall turbine velocity / displacement vibration |
| `P2_VTR01` | Sensor | $\text{V / mm/s}$ | Turbine radial vibration transducer 01 |
| `P2_VTR02` | Sensor | $\text{V / mm/s}$ | Turbine radial vibration transducer 02 |
| `P2_VTR03` | Sensor | $\text{V / mm/s}$ | Turbine radial vibration transducer 03 |
| `P2_VTR04` | Sensor | $\text{V / mm/s}$ | Turbine radial vibration transducer 04 |
| `P2_24Vdc` | Diagnostic | $\text{V}$ | 24V DC auxiliary power supply voltage |
| `P2_ATSW_Lamp`| Indicator | Binary | Auto-synchronization lamp status indicator |
| `P2_Emerg` | Safety | Binary | Emergency trip pushbutton status |
| `P2_MASW` | Control | Binary | Master auto-switch control selector |
| `P2_MASW_Lamp`| Indicator | Binary | Master auto-switch lamp status indicator |
| `P2_OnOff` | State | Binary | Turbine unit On/Off operation flag |
| `P2_RTR` | State | Binary | Turbine ready-to-run permissive signal |
| `P2_SCO` | Control | Binary | Speed controller override signal |
| `P2_SCST` | State | State Code | Speed controller state machine index |
| `P2_TripEx` | Safety | Binary | External emergency trip trip flag |

### 4.3 Process 3: Water Treatment Subsystem (9 Tags)
| Tag Name | Type | Unit / Range | Physical Meaning |
| :--- | :--- | :--- | :--- |
| `P3_LIT01` | Sensor | $\text{mm}$ | Water treatment storage tank water level |
| `P3_FIT01` | Sensor | $\text{L/h}$ | Water treatment flow rate measurement |
| `P3_PIT01` | Sensor | $\text{bar}$ | Water treatment pump outlet pressure |
| `P3_LH01` | Alarm | Binary | Level-High water alarm sensor |
| `P3_LL01` | Alarm | Binary | Level-Low water alarm sensor |
| `P3_LCP01D` | Actuator | Binary | Local chemical dosing pump demand |
| `P3_LCV01D` | Actuator | $\%$ | Level Control Valve 01 opening demand |

### 4.4 Process 4: HIL Simulator Coupling (11 Tags)
| Tag Name | Type | Unit / Range | Physical Meaning |
| :--- | :--- | :--- | :--- |
| `P4_HT_FD` | Simulation | Normalized | HIL Heater feed thermal demand parameter |
| `P4_HT_PO` | Simulation | $\text{kW}$ | HIL Heater thermal power output |
| `P4_HT_PS` | Simulation | State Code | HIL Heater power switch control state |
| `P4_LD` | Simulation | Normalized | Grid load demand emulated on turbine |
| `P4_ST_FD` | Simulation | $\text{kg/s}$ | Steam flow demand simulation parameter |
| `P4_ST_GOV` | Simulation | $\%$ | Steam governor valve simulated response |
| `P4_ST_LD` | Simulation | $\text{kW}$ | Steam turbine load simulation |
| `P4_ST_PO` | Simulation | $\text{kW}$ | Simulated electrical power output |
| `P4_ST_PS` | Simulation | State Code | Steam power supply simulator status |
| `P4_ST_PT01` | Simulation | $\text{bar}$ | Steam inlet pressure simulation tag |
| `P4_ST_TT01` | Simulation | $^\circ\text{C}$ | Steam inlet temperature simulation tag |

### 4.5 Internal Setpoints & Distributed Control Loop Tags (6 Tags)
| Tag Name | Type | Physical Meaning |
| :--- | :--- | :--- |
| `x1001_05_SETPOINT_OUT` | Controller SP | Sub-loop 1001 setpoint output parameter |
| `x1001_15_ASSIGN_OUT` | Controller SP | Sub-loop 1001 load assignment output signal |
| `x1002_07_SETPOINT_OUT` | Controller SP | Sub-loop 1002 thermal control setpoint |
| `x1002_08_SETPOINT_OUT` | Controller SP | Sub-loop 1002 pressure control setpoint |
| `x1003_10_SETPOINT_OUT` | Controller SP | Sub-loop 1003 pump flow setpoint |
| `x1003_18_SETPOINT_OUT` | Controller SP | Sub-loop 1003 level setpoint |
| `x1003_24_SUM_OUT` | Controller Signal| Sub-loop 1003 totalized feed summing output |

---

## 5. Feature Selection for Machine Learning

### 5.1 Training Preprocessing
1. **Drop `timestamp`:** Used solely for temporal alignment and plotting.
2. **Prune Constant / Zero-Variance Features:** Features where $\sigma_j = 0$ in normal data (e.g., static trip indicators `P2_TripEx`, `P2_Emerg`, `P1_PIT01_HH`) are filtered out to prevent division-by-zero during scaling.
3. **Multivariate Input Matrix ($X \in \mathbb{R}^{B \times T \times d}$):** The model consumes all $\approx 64\text{ to }66$ dynamic, non-constant process tags.

### 5.2 Core Feature Subset for Physics Invariants
Thirteen core features drive the physics-loss regularizers:
```python
PHYSICS_CORE_TAGS = [
    'P1_LIT01',   # Boiler drum level (h)
    'P1_FT01Z',   # Primary feedwater flow (Q_in1)
    'P1_FT02Z',   # Secondary feedwater flow (Q_in2)
    'P1_FT03Z',   # Steam outflow (Q_out)
    'P1_PIT01',   # Drum pressure (P_drum)
    'P1_PIT02',   # Outlet pressure (P_line)
    'P1_TIT01',   # Feedwater temperature (T_in)
    'P1_TIT02',   # Drum steam temperature (T_drum)
    'P1_LCV01Z',  # Level valve position (u_valve)
    'P2_SIT01',   # Turbine speed (omega)
    'P2_AutoSD',  # Turbine speed demand (omega_sp)
    'P3_LIT01',   # Water treatment level (h_p3)
    'P3_FIT01'    # Water treatment flow (Q_p3)
]
```

---

## 6. Mathematical Physics-Informed Formulations & Loss Embedding

### 6.1 Equation 1: Dynamic Mass Balance in Boiler Drum ($P1$)
The change in liquid height $h(t)$ is directly proportional to net volumetric inflow versus outflow:
$$\frac{dh(t)}{dt} = \frac{1}{A} \left( Q_{\text{in1}}(t) + Q_{\text{in2}}(t) - Q_{\text{out}}(t) \right) - \dot{m}_{\text{evap}}(t)$$

**Discrete Residual Formulation:**
$$R_{\text{mass}}(t) = \left( h(t) - h(t-1) \right) - \alpha \left( Q_{\text{in1}}(t) + Q_{\text{in2}}(t) - Q_{\text{out}}(t) \right)$$

Where:
- $h(t) = \hat{X}_{\text{P1\_LIT01}}(t)$
- $Q_{\text{in1}}(t) = \hat{X}_{\text{P1\_FT01Z}}(t)$
- $Q_{\text{in2}}(t) = \hat{X}_{\text{P1\_FT02Z}}(t)$
- $Q_{\text{out}}(t) = \hat{X}_{\text{P1\_FT03Z}}(t)$
- $\alpha$: Effective dimensional scaling parameter ($pprox \Delta t / A$).

### 6.2 Equation 2: Hydrodynamic Valve-Flow Relationship ($P1$)
The flow through level control valve `P1_LCV01Z` is constrained by valve opening position and differential pressure:
$$Q_{\text{in1}}(t) = C_v \cdot u_{\text{valve}}(t) \cdot \sqrt{\max(\Delta P(t), 0)}$$

**Discrete Residual Formulation:**
$$R_{\text{valve}}(t) = \hat{X}_{\text{P1\_FT01Z}}(t) - \beta \cdot \hat{X}_{\text{P1\_LCV01Z}}(t) \cdot \sqrt{\left| \hat{X}_{\text{P1\_PIT01}}(t) - \hat{X}_{\text{P1\_PIT02}}(t) \right| + \epsilon}$$

### 6.3 Equation 3: Turbine Rotational Speed Control Loop Tracking ($P2$)
Under nominal closed-loop governor operation, turbine speed $\omega(t)$ tracks controller setpoint demand $\omega_{\text{sp}}(t)$ through a first-order lag with time constant $\tau$:
$$\tau \frac{d\omega(t)}{dt} + \omega(t) = \omega_{\text{sp}}(t)$$

**Discrete Residual Formulation:**
$$R_{\text{speed}}(t) = \left( \hat{X}_{\text{P2\_SIT01}}(t) - \hat{X}_{\text{P2\_SIT01}}(t-1) \right) + \gamma \left( \hat{X}_{\text{P2\_SIT01}}(t) - \hat{X}_{\text{P2\_AutoSD}}(t) \right)$$

---

## 7. Composite Loss Function & Implementation

The network (Autoencoder or LSTM-AE) reconstructs normalized input vector $\hat{X} = f_\theta(X)$. The training objective is:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \lambda_1 \mathcal{L}_{\text{mass}} + \lambda_2 \mathcal{L}_{\text{valve}} + \lambda_3 \mathcal{L}_{\text{speed}}$$

Where:
$$\mathcal{L}_{\text{recon}} = \frac{1}{B \cdot d} \sum_{b=1}^{B} \sum_{j=1}^{d} \left( X_{b,j} - \hat{X}_{b,j} \right)^2$$
$$\mathcal{L}_{\text{mass}} = \frac{1}{B} \sum_{b=1}^{B} R_{\text{mass}}(b)^2$$
$$\mathcal{L}_{\text{valve}} = \frac{1}{B} \sum_{b=1}^{B} R_{\text{valve}}(b)^2$$
$$\mathcal{L}_{\text{speed}} = \frac{1}{B} \sum_{b=1}^{B} R_{\text{speed}}(b)^2$$

### PyTorch Loss Function Implementation
```python
import torch
import torch.nn as nn

class PhysicsInformedLoss(nn.Module):
    def __init__(self, idx_dict, lambda_mass=0.1, lambda_valve=0.05, lambda_speed=0.05):
        super(PhysicsInformedLoss, self).__init__()
        self.idx = idx_dict
        self.mse = nn.MSELoss()
        self.lambda_mass = lambda_mass
        self.lambda_valve = lambda_valve
        self.lambda_speed = lambda_speed

    def forward(self, x_pred, x_true):
        # 1. Standard Machine Learning Reconstruction Loss
        l_recon = self.mse(x_pred, x_true)

        # 2. Boiler Drum Mass Balance Loss
        # dh/dt ~ (Q_in1 + Q_in2 - Q_out)
        h = x_pred[:, self.idx['P1_LIT01']]
        q_in = x_pred[:, self.idx['P1_FT01Z']] + x_pred[:, self.idx['P1_FT02Z']]
        q_out = x_pred[:, self.idx['P1_FT03Z']]
        # Temporal finite difference across batch sequence or spatial proxy
        dh = h[1:] - h[:-1]
        net_flow = q_in[:-1] - q_out[:-1]
        l_mass = torch.mean((dh - net_flow) ** 2) if len(dh) > 0 else torch.tensor(0.0)

        # 3. Hydrodynamic Level Control Valve Loss
        valve_pos = x_pred[:, self.idx['P1_LCV01Z']]
        dp = torch.abs(x_pred[:, self.idx['P1_PIT01']] - x_pred[:, self.idx['P1_PIT02']])
        q_expected = valve_pos * torch.sqrt(dp + 1e-4)
        l_valve = torch.mean((x_pred[:, self.idx['P1_FT01Z']] - q_expected) ** 2)

        # 4. Turbine RPM Closed-Loop Tracking Loss
        speed_actual = x_pred[:, self.idx['P2_SIT01']]
        speed_demand = x_pred[:, self.idx['P2_AutoSD']]
        l_speed = torch.mean((speed_actual - speed_demand) ** 2)

        # Total Composite Loss
        total_loss = l_recon + self.lambda_mass * l_mass + self.lambda_valve * l_valve + self.lambda_speed * l_speed
        return total_loss, {
            'l_recon': l_recon.item(),
            'l_mass': l_mass.item() if isinstance(l_mass, torch.Tensor) else 0.0,
            'l_valve': l_valve.item(),
            'l_speed': l_speed.item()
        }
```

---

## 8. Anomaly Scoring & Evaluation Pipeline
- **Anomaly Score at Time $t$:**
  $$S(t) = \| X(t) - \hat{X}(t) \|_2^2 + \lambda_{\text{phy}} \sum_{k} R_k(t)^2$$
- **Detection Decision:** $\hat{y}(t) = \mathbb{I}(S(t) > \tau_{\text{threshold}})$, where $\tau_{\text{threshold}}$ is set based on the $99.5^{\text{th}}$ percentile of reconstruction scores on validation splits.
- **Evaluation Criteria:**
  - Point-wise Precision, Recall, and $F_1\text{-score}$.
  - Sequence-aware benchmark: **eTaPR** (enhanced Time-aware Precision and Recall) measuring detection timeliness and window overlap.
