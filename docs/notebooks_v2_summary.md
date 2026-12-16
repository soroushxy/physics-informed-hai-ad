# Physics-Informed Anomaly Detection (HAI 23.05 Dataset)

## 1. Feature Engineering: 41 Domain-Specific Features
* **Academic Reference:** Chahine & Noura (*Future Internet*, 2026).
* **Motivation:** Replaced 64 raw SCADA sensors (poor baseline recall: 4.8% on `test1`, 28.1% on `test2`) with 41 control-theoretic and physical features.

### A. Raw SCADA to Control Loop Mapping
* **P1_PC (Boiler Pressure Control):** $\text{SP} = \text{x1001\_05\_SETPOINT\_OUT}$, $\text{PV} = \text{P1\_PIT01}$, $\text{CV} = \text{P1\_PCV01D}$, $\text{FB} = \text{P1\_PCV01Z}$
* **P1_LC (Boiler Water Level Control):** $\text{SP} = \text{x1001\_15\_ASSIGN\_OUT}$, $\text{PV} = \text{P1\_LIT01}$, $\text{CV} = \text{P1\_LCV01D}$, $\text{FB} = \text{P1\_LCV01Z}$
* **P1_FC (Boiler Feed Flow Control):** $\text{PV} = \text{P1\_FT01}$, $\text{CV} = \text{P1\_FCV01D}$, $\text{FB} = \text{P1\_FCV01Z}$
* **P1_TC (Boiler Temp Control):** $\text{SP} = \text{P1\_STSP}$, $\text{PV} = \text{P1\_TIT01}$, $\text{CV} = \text{P1\_SOL01D}$
* **P1_CC (Boiler Combustion/Feed Pump):** $\text{SP} = \text{P1\_PP04SP}$, $\text{PV} = \text{P1\_PIT02}$, $\text{CV} = \text{P1\_PP04D}$, $\text{FB} = \text{P1\_PP04}$
* **P2_SC (Turbine Speed Control):** $\text{SP} = \text{x1002\_07\_SETPOINT\_OUT}$, $\text{PV} = \text{P2\_SIT01}$, $\text{CV} = \text{P2\_SCO}$, $\text{FB} = \text{P2\_RTR}$
* **P3_LC (Water Treatment Level Control):** $\text{SP} = \text{x1003\_10\_SETPOINT\_OUT}$, $\text{PV} = \text{P3\_LIT01}$, $\text{CV} = \text{P3\_LCV01D}$

### B. Mathematical Transformations (41 Features Total)
1. **Loop PID Features ($7 \text{ loops} \times 5 \text{ templates} = 35$ features):**
   * $\text{Tracking\_Error}_i(t) = \vert{}\text{SP}_i(t) - \text{PV}_i(t)\vert{}$
   * $\text{Tracking\_Deriv}_i(t) = \frac{d}{dt} \vert{}\text{SP}_i(t) - \text{PV}_i(t)\vert{}$
   * $\text{Valve\_Mismatch}_i(t) = \vert{}\text{CV}_i(t) - \text{FB}_i(t)\vert{}$
   * $\text{Valve\_Mismatch\_Deriv}_i(t) = \frac{d}{dt} \vert{}\text{CV}_i(t) - \text{FB}_i(t)\vert{}$
   * $\text{Sensor\_Liveness}_i(t) = \text{std}_{W=15s}(\text{PV}_i)$
2. **Cross-Loop Dynamics & Energy Balance (3 features):**
   * $\text{cross\_pressure\_flow\_corr} = \text{Corr}_{W=60s}(\text{P1\_PIT01}, \text{P1\_FT01})$
   * $\text{cross\_pressure\_level\_corr} = \text{Corr}_{W=60s}(\text{P1\_PIT01}, \text{P1\_LIT01})$
   * $\text{cross\_energy\_balance\_dev} = \vert{}\text{P1\_PC\_tracking\_error} - \text{P1\_FC\_tracking\_error}\vert{}$
3. **System Integrity & Network Watchdog (3 features):**
   * $\text{sensor\_freeze\_count} = \sum_{i=1}^{7} \mathbb{I}(\text{Sensor\_Liveness}_i(t) < 10^{-4})$
   * $\text{watchdog\_count} = \sum \mathbb{I}(\text{Watchdog\_Signals} \neq 0)$
   * $\text{watchdog\_max\_dev} = \max \vert{}\text{Watchdog\_Signals}\vert{}$

---

## 2. Model Architectures & Hyperparameters

### Common Hyperparameters
* **Window Size ($W$):** 60 seconds[cite: 2, 3, 4]
* **Input Features ($D$):** 41 dimensions[cite: 2, 3, 4]
* **Batch Size:** 256[cite: 2, 3, 4]
* **Optimizer / Learning Rate:** Adam ($lr = 10^{-3}$)[cite: 2, 3, 4]
* **Epochs:** 10[cite: 2, 3, 4]
* **Loss Function:** MSE[cite: 2, 3, 4]

### Models
1. **Stage 1 Baseline (Isolation Forest + MaxZ):**[cite: 1]
   * $\text{Score}(t) = 0.6 \cdot s_{\text{IF}}(t) + 0.4 \cdot s_{\text{MaxZ}}(t)$, where $s_{\text{MaxZ}}(t) = \frac{\min(\max(\vert{}X_{\text{scaled}}(t)\vert{}), 5.0)}{5.0}$[cite: 1]
2. **Pure Physics LSTM Forecasting:**[cite: 2]
   * Input: $(B, 60, 41) \to \text{LSTM}(41, 64) \to h_{60} \in \mathbb{R}^{B \times 64} \to \text{Linear}(64, 41) \to \hat{x}_{t+1} \in \mathbb{R}^{B \times 41}$[cite: 2]
   * Raw Residual: $e(t) = \frac{1}{41} \sum_{i=1}^{41} (x_i(t) - \hat{x}_i^{\text{pred}}(t))^2$[cite: 2]
   * Validation Loss Convergence: $\text{MSE} = 0.1605$[cite: 2]
3. **Pure Physics LSTM Seq2Seq (Autoencoder):**[cite: 3]
   * Encoder: $(B, 60, 41) \to \text{LSTM}(41, 64) \to \text{Linear}(64, 32) \to \text{ReLU} \to \text{Latent} \in \mathbb{R}^{B \times 32}$[cite: 3]
   * Decoder: $\text{Latent} \to \text{Linear}(32, 64) \to \text{Repeat}(B, 60, 64) \to \text{LSTM}(64, 64) \to \text{Linear}(64, 41) \to \hat{X} \in \mathbb{R}^{B \times 60 \times 41}$[cite: 3]
   * Raw Residual: $e(t) = \frac{1}{41} \sum_{i=1}^{41} (x_i(t) - \hat{x}_i^{\text{recon}}(t))^2$ (last timestep)[cite: 3]
   * Validation Loss Convergence: $\text{MSE} = 0.3408$[cite: 3]
4. **Pure Physics Vanilla RNN Seq2Seq:**[cite: 4]
   * Same architecture as (3), replacing LSTM cells with $\text{RNN}(\text{nonlinearity}=\text{'tanh'})$[cite: 4].
   * Validation Loss Convergence: $\text{MSE} = 0.4305$ (saturation due to vanishing gradients)[cite: 4].

---

## 3. Data Pipeline, EWMA & Leak-Free Thresholds

### Data Partitions
* **Training Baseline (`train1` to `4`):** 896,400 rows[cite: 1, 2].
  * Scaler fitted strictly on training data[cite: 1, 2].
  * Chronological split: 90% Train (806,760 rows) / 10% Normal Validation (89,640 rows)[cite: 2, 3, 4].
* **Testing Sets:**
  * `hai-test1.npy`: 53,940 aligned rows, 14 attack windows[cite: 2, 4].
  * `hai-test2.npy`: 230,340 aligned rows, 38 attack windows[cite: 2, 4].
  * Isolated inference per file to prevent cross-file window contamination.

### Score Smoothing (EWMA)
* **Academic Reference:** Cali et al. (2024, Eq. 12)[cite: 2, 3].
* $s(t) = \alpha \cdot e(t) + (1 - \alpha) \cdot s(t-1)$, with $\alpha = 0.1$[cite: 2, 3, 4].

### Leak-Free Thresholding Strategies
* **Strategy A (Chronological Split):**[cite: 1, 2, 3, 4]
  * Reference: Chahine & Noura (2026, Sec 6.1)[cite: 1].
  * 70% Past Test (199,080 rows / 35 attacks): Used strictly to tune $\tau^* = \arg\max_\tau F_{1\text{-PA}}$[cite: 1, 2, 3, 4].
  * 30% Future Test (85,320 rows / 17 attacks): Pure out-of-sample unseen evaluation[cite: 1, 2, 3, 4].
* **Strategy B (Statistical $z\sigma$ Rule):**[cite: 1, 2, 3, 4]
  * Reference: Cali et al. (2024, Eq. 13) / Pukelsheim (1994)[cite: 1, 2].
  * $\tau = \mu_{\text{val}} + 3.5 \cdot \sigma_{\text{val}}$ computed strictly on normal validation error[cite: 1, 2, 3, 4].
  * Zero attack label dependency (strictly unsupervised)[cite: 1].

---

## 4. Final Benchmark Results (Paper Evaluation Split - Unseen 30%)

| Model | Strategy | Threshold ($\tau$) | Point-F1 | Precision | Recall | PA-F1 | eTaPR-F1 | Window Hits (Test1) | Window Hits (Paper Eval) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 (Baseline)**[cite: 1] | Strat A[cite: 1] | 0.6450[cite: 1] | 0.5593[cite: 1] | 59.94%[cite: 1] | 52.43%[cite: 1] | 0.7102[cite: 1] | 0.1425[cite: 1] | — | 11/17 (64.7%)[cite: 1] |
| **Stage 1 (Baseline)**[cite: 1] | Strat B[cite: 1] | 0.6918[cite: 1] | 0.5635[cite: 1] | 71.80%[cite: 1] | 46.37%[cite: 1] | 0.7272[cite: 1] | 0.2744[cite: 1] | — | 9/17 (52.9%)[cite: 1] |
| **USAD (Paper Benchmark)** | — | — | — | 68.12% | 79.64% | 0.7343 | 0.2718 | — | — |
| **LSTM Forecasting**[cite: 2] | Strat A[cite: 2] | 1.2666[cite: 2] | 0.6113[cite: 2] | 70.64%[cite: 2] | **53.87%**[cite: 2] | **0.7370**[cite: 2] | 0.2494[cite: 2] | **12/14 (85.7%)**[cite: 2] | **10/17 (58.8%)**[cite: 2] |
| **LSTM Forecasting**[cite: 2] | Strat B[cite: 2] | 3.5504[cite: 2] | 0.6006[cite: 2] | **81.69%**[cite: 2] | 47.48%[cite: 2] | 0.7114[cite: 2] | **0.2835**[cite: 2] | 7/14 (50.0%)[cite: 2] | 7/17 (41.2%)[cite: 2] |
| **LSTM Seq2Seq**[cite: 3] | Strat A[cite: 3] | 1.9723[cite: 3] | 0.6157[cite: 3] | 71.67%[cite: 3] | 53.96%[cite: 3] | 0.7181[cite: 3] | 0.1478[cite: 3] | 12/14 (85.7%)[cite: 3] | 9/17 (52.9%)[cite: 3] |
| **LSTM Seq2Seq**[cite: 3] | Strat B[cite: 3] | 4.0216[cite: 3] | **0.6158**[cite: 3] | 78.96%[cite: 3] | 50.47%[cite: 3] | 0.7000[cite: 3] | 0.2042[cite: 3] | **11/14 (78.6%)**[cite: 3] | 7/17 (41.2%)[cite: 3] |
| **Vanilla RNN Seq2Seq**[cite: 4] | Strat A[cite: 4] | 1.9609[cite: 4] | 0.5852[cite: 4] | 63.40%[cite: 4] | 54.34%[cite: 4] | 0.6819[cite: 4] | 0.1425[cite: 4] | 12/14 (85.7%)[cite: 4] | 9/17 (52.9%)[cite: 4] |
| **Vanilla RNN Seq2Seq**[cite: 4] | Strat B[cite: 4] | 5.2314[cite: 4] | 0.5973[cite: 4] | 77.04%[cite: 4] | 48.78%[cite: 4] | 0.6957[cite: 4] | 0.2000[cite: 4] | 10/14 (71.4%)[cite: 4] | 7/17 (41.2%)[cite: 4] |