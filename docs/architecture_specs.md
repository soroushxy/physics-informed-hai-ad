# Deep Learning & Anomaly Detection Model Architectures

This document provides a concise, structured specification of the machine learning and deep learning architectures implemented across the notebooks. All models operate on the **41 control-theoretic physics features** derived from the HAI 23.05 industrial SCADA dataset.

## 1. Feature Representation & Data Pipeline Overview

All deep learning models share a unified temporal data pipeline:

* **Input Feature Dimension (**$D$**):** 41 physics-informed variables (35 PID control-loop features from 7 loops, 3 cross-loop thermodynamic correlations, 1 sensor freeze indicator, 2 watchdog communication metrics).

* **Sliding Window Size (**$T$**):** 60 time steps (representing 60 seconds of continuous telemetry).

* **Preprocessing:** `StandardScaler` fitted strictly on normal operational training data, with extreme floating-point sanitization (`clip` to $[-10^6, 10^6]$).

* **Smoothing Function:** Exponentially Weighted Moving Average (EWMA) applied to anomaly scores with smoothing factor $\alpha = 0.1$: 

  $$
  s_{\text{smooth}}(t) = \alpha \cdot s(t) + (1 - \alpha) \cdot s_{\text{smooth}}(t - 1)
  $$

## 2. Model 1: Hybrid Isolation Forest + MaxZ (`Stage 1 Detector`)

### 2.1 Description

A classical, non-deep-learning anomaly detection baseline combining ensemble tree partitioning with an extreme statistical deviation metric (MaxZ).

### 2.2 Processing Flow & Architecture

1. **Feature Normalization:** Standardized feature vector $Z(t) \in \mathbb{R}^{41}$.

2. **Isolation Forest Component (**$s_{\text{IF}}$**):** Evaluates path length anomaly score, min-max normalized to $[0, 1]$.

3. **MaxZ Component (**$s_{\text{MaxZ}}$**):** Calculates maximum absolute deviation across features: 

   $$
   s_{\text{MaxZ}}(t) = \frac{\min(\max_i \vert{}Z_i(t)\vert{}, 5.0)}{5.0} \in [0, 1]
   $$

4. **Ensemble Scoring:** 

   $$
   s(t) = 0.6 \cdot s_{\text{IF}}(t) + 0.4 \cdot s_{\text{MaxZ}}(t)
   $$

### 2.3 Hyperparameter Specifications

| Parameter | Value | Description | 
 | ----- | ----- | ----- | 
| `n_estimators` | 200 | Number of isolation trees | 
| `contamination` | 0.01 | Expected training anomaly proportion | 
| `random_state` | 42 | Deterministic seed | 
| `alpha` (Ensemble weight) | 0.6 | Weight for $s_{\text{IF}}$ (0.4 for $s_{\text{MaxZ}}$) | 
| `EWMA alpha` | 0.1 | Error smoothing factor | 
| Train/Val Split | 90% / 10% | Chronological split of normal data | 

## 3. Model 2: Pure Physics LSTM Forecasting (`PurePhysicsLSTM`)

### 3.1 Description

An autoregressive recurrent model trained to forecast telemetry at time $t$ given the prior window of 60 seconds $[t-60, t-1]$. Deviations between forecast and actual measurements indicate system anomalies.

### 3.2 Layer-by-Layer Architecture & Tensor Flow

```
Input: (Batch, 60, 41) 
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ LSTM Layer: input_size=41, hidden_size=64, num_layers=1│
└────────────────────────────────────────────────────────┘
   │
   ├──> Full Sequence Output: (Batch, 60, 64) [Unused]
   └──> Final Hidden State (h_n): (1, Batch, 64) ──> Squeeze to (Batch, 64)
         │
         ▼
┌────────────────────────────────────────────────────────┐
│ Fully Connected (Dense): Linear(64, 41)                │
└────────────────────────────────────────────────────────┘
   │
   ▼
Prediction Output: (Batch, 41)

```

| Layer Stage | Module Type | Input Shape | Output Shape | Parameters / Activation | 
 | ----- | ----- | ----- | ----- | ----- | 
| **Input** | Tensor | $(B, 60, 41)$ | $(B, 60, 41)$ | Raw window sequence | 
| **Encoder** | `nn.LSTM` | $(B, 60, 41)$ | $(B, 64)$ | Hidden: 64, Layers: 1, `batch_first=True` | 
| **Output Head** | `nn.Linear` | $(B, 64)$ | $(B, 41)$ | Linear projection (predicts $y_t$) | 

### 3.3 Hyperparameters & Optimization

| Hyperparameter | Value | Description | 
 | ----- | ----- | ----- | 
| `Window Size` | 60 | Temporal history in seconds | 
| `Input Features` | 41 | Physics-informed channels | 
| `Hidden Units` | 64 | LSTM cell state dimension | 
| `Batch Size` | 256 | Optimization mini-batch | 
| `Optimizer` | Adam | Adaptive moment estimation | 
| `Learning Rate` | 0.001 ($10^{-3}$) | Base learning rate | 
| `Epochs` | 10 | Training passes | 
| `Loss Function` | Mean Squared Error (MSE) | $\frac{1}{41} \sum_{i=1}^{41} (\hat{y}_i - y_i)^2$ | 
| `Error Metric` | Pointwise MSE $\to$ EWMA | Per-timestep deviation score | 

## 4. Model 3: LSTM Seq2Seq Autoencoder (`LSTMSeq2SeqAutoencoder`)

### 4.1 Description

A sequence-to-sequence reconstruction autoencoder compressing the 60-step temporal pattern into an information bottleneck before reconstructing the original sequence.

### 4.2 Layer-by-Layer Architecture & Tensor Flow

```
Input Sequence: (Batch, 60, 41)
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Encoder LSTM: input_size=41, hidden_size=64            │
└────────────────────────────────────────────────────────┘
   │ Output h_n[-1]: (Batch, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Linear Bottleneck: Linear(64, 32) + ReLU               │
└────────────────────────────────────────────────────────┘
   │ Latent Vector: (Batch, 32)
   ▼
┌────────────────────────────────────────────────────────┐
│ Latent Expansion: Linear(32, 64) + ReLU                │
│ Unsqueeze & Repeat: (Batch, 1, 64) -> (Batch, 60, 64)  │
└────────────────────────────────────────────────────────┘
   │ Decoder Input: (Batch, 60, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Decoder LSTM: input_size=64, hidden_size=64            │
└────────────────────────────────────────────────────────┘
   │ Decoder Output: (Batch, 60, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Output Projection: Linear(64, 41)                      │
└────────────────────────────────────────────────────────┘
   │
   ▼
Reconstructed Sequence: (Batch, 60, 41)

```

| Layer Stage | Module Type | Input Shape | Output Shape | Activation / Details | 
 | ----- | ----- | ----- | ----- | ----- | 
| **Encoder** | `nn.LSTM` | $(B, 60, 41)$ | $(B, 64)$ | Extracts last state $h_n[-1]$ | 
| **Bottleneck (Compression)** | `nn.Linear` | $(B, 64)$ | $(B, 32)$ | `ReLU` activation | 
| **Bottleneck (Expansion)** | `nn.Linear` | $(B, 32)$ | $(B, 64)$ | `ReLU` activation | 
| **Repeat Vector** | `.repeat()` | $(B, 1, 64)$ | $(B, 60, 64)$ | Broadcasts latent across $T=60$ | 
| **Decoder** | `nn.LSTM` | $(B, 60, 64)$ | $(B, 60, 64)$ | Sequential temporal expansion | 
| **Output Head** | `nn.Linear` | $(B, 60, 64)$ | $(B, 60, 41)$ | Channel reconstruction | 

### 4.3 Hyperparameters & Optimization

| Hyperparameter | Value | Description | 
 | ----- | ----- | ----- | 
| `Window Size` | 60 | Input sequence length | 
| `Input / Output Features` | 41 | Feature dimension | 
| `Encoder / Decoder Hidden` | 64 | Recurrent state dimension | 
| `Latent Bottleneck Size` | 32 | Dimension of compressed code | 
| `Batch Size` | 256 | Optimization mini-batch | 
| `Optimizer` | Adam ($lr = 10^{-3}$) | Parameter update rule | 
| `Epochs` | 10 | Total training epochs | 
| `Loss Function` | Sequence MSE | Computed across all 60 steps & 41 features | 
| `Inference Anomaly Score` | Last Timestep MSE $\to$ EWMA | $\frac{1}{41} \sum_{i=1}^{41} (\hat{x}_{60, i} - x_{60, i})^2$ | 

## 5. Model 4: Vanilla RNN Seq2Seq Autoencoder (`RNNSeq2SeqAutoencoder`)

### 5.1 Description

A baseline sequence autoencoder matching the structure of Model 3, but replacing gated LSTM memory cells with standard Elman recurrent neural networks (`nn.RNN`) using hyperbolic tangent ($\tanh$) non-linearities.

### 5.2 Layer-by-Layer Architecture & Tensor Flow

```
Input Sequence: (Batch, 60, 41)
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Encoder RNN: input_size=41, hidden_size=64, tanh       │
└────────────────────────────────────────────────────────┘
   │ Output h_n[-1]: (Batch, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Linear Bottleneck: Linear(64, 32) + ReLU               │
└────────────────────────────────────────────────────────┘
   │ Latent Vector: (Batch, 32)
   ▼
┌────────────────────────────────────────────────────────┐
│ Latent Expansion: Linear(32, 64) + ReLU                │
│ Unsqueeze & Repeat: (Batch, 1, 64) -> (Batch, 60, 64)  │
└────────────────────────────────────────────────────────┘
   │ Decoder Input: (Batch, 60, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Decoder RNN: input_size=64, hidden_size=64, tanh       │
└────────────────────────────────────────────────────────┘
   │ Decoder Output: (Batch, 60, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Output Projection: Linear(64, 41)                      │
└────────────────────────────────────────────────────────┘
   │
   ▼
Reconstructed Sequence: (Batch, 60, 41)

```

| Layer Stage | Module Type | Input Shape | Output Shape | Activation / Details | 
 | ----- | ----- | ----- | ----- | ----- | 
| **Encoder** | `nn.RNN` | $(B, 60, 41)$ | $(B, 64)$ | `nonlinearity='tanh'`, last hidden state | 
| **Bottleneck (Compression)** | `nn.Linear` | $(B, 64)$ | $(B, 32)$ | `ReLU` activation | 
| **Bottleneck (Expansion)** | `nn.Linear` | $(B, 32)$ | $(B, 64)$ | `ReLU` activation | 
| **Repeat Vector** | `.repeat()` | $(B, 1, 64)$ | $(B, 60, 64)$ | Broadcasts latent representation | 
| **Decoder** | `nn.RNN` | $(B, 60, 64)$ | $(B, 60, 64)$ | `nonlinearity='tanh'` | 
| **Output Head** | `nn.Linear` | $(B, 60, 64)$ | $(B, 60, 41)$ | Linear mapping to input space | 

### 5.3 Hyperparameters & Optimization

| Hyperparameter | Value | Description | 
 | ----- | ----- | ----- | 
| `Window Size` | 60 | Temporal sequence length | 
| `Input / Output Features` | 41 | Feature dimension | 
| `RNN Hidden Units` | 64 | Hidden dimension | 
| `Latent Bottleneck Size` | 32 | Bottleneck dimension | 
| `Recurrent Activation` | `tanh` | Non-gated Elman unit transition | 
| `Feedforward Activation` | `ReLU` | Bottleneck dense transitions | 
| `Batch Size` | 256 | Batch size | 
| `Optimizer` | Adam ($lr = 10^{-3}$) | Optimizer | 
| `Epochs` | 10 | Training passes | 
| `Inference Anomaly Score` | Last Timestep MSE $\to$ EWMA | Evaluated at $t=60$ across 41 features | 

## 6. Model 5: 1D Fourier Neural Operator (`FNO1D`)

### 6.1 Description

A neural operator designed to learn mappings between infinite-dimensional function spaces. It transforms sequence temporal data into the Fourier domain, filters high-frequency noise by parameterizing weights across the lowest frequency modes, and inverts back to the physical time domain.

### 6.2 Layer-by-Layer Architecture & Tensor Flow

```
Input Sequence: (Batch, 60, 41)
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Lifting Layer: Linear(41, 64) -> Permute to (B, 64, 60)│
└────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Fourier Block 0:                                       │
│   ├── SpectralConv1d(in=64, out=64, modes=16)          │
│   └── Skip Conv1d(in=64, out=64, kernel_size=1)        │
│   └── Output: ReLU(Spectral + Skip) -> (B, 64, 60)     │
└────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Fourier Block 1: SpectralConv1d + Conv1d + ReLU        │
└────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Fourier Block 2: SpectralConv1d + Conv1d + ReLU        │
└────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Fourier Block 3: SpectralConv1d + Conv1d + ReLU        │
└────────────────────────────────────────────────────────┘
   │ Output: (Batch, 64, 60) -> Permute to (Batch, 60, 64)
   ▼
┌────────────────────────────────────────────────────────┐
│ Projection Layer: Linear(64, 41)                       │
└────────────────────────────────────────────────────────┘
   │
   ▼
Reconstructed Sequence: (Batch, 60, 41)

```

### 6.3 Detailed Spectral Convolution Tensor Flow (`SpectralConv1d`)

For each input $x \in \mathbb{R}^{B \times 64 \times 60}$:

1. **Real FFT:** $x_{\text{ft}} = \text{rfft}(x) \in \mathbb{C}^{B \times 64 \times 31}$ (since $60 // 2 + 1 = 31$).

2. **Mode Truncation & Complex Multiply:** Retains the first $k_{\text{modes}} = 16$ Fourier coefficients and performs complex tensor contraction: 

   $$
   \text{out\_ft}_{b, o, k} = \sum_{i} x_{\text{ft}}[b, i, k] \cdot W[i, o, k], \quad k \in [0, 15]
   $$

    where $W \in \mathbb{C}^{64 \times 64 \times 16}$.

3. **Inverse Real FFT:** Transforms truncated coefficients back to the temporal domain: 

   $$
   x_{\text{out}} = \text{irfft}(\text{out\_ft}, n=60) \in \mathbb{R}^{B \times 64 \times 60}
   $$

| Layer Stage | Module Type | Input Shape | Output Shape | Parameters / Operations | 
 | ----- | ----- | ----- | ----- | ----- | 
| **Lifting (**$P$**)** | `nn.Linear` + `permute` | $(B, 60, 41)$ | $(B, 64, 60)$ | Projects 41 features to width 64 | 
| **Spectral Block 0** | `SpectralConv1d` + `Conv1d` | $(B, 64, 60)$ | $(B, 64, 60)$ | Modes: 16, Skip kernel: 1, `ReLU` | 
| **Spectral Block 1** | `SpectralConv1d` + `Conv1d` | $(B, 64, 60)$ | $(B, 64, 60)$ | Modes: 16, Skip kernel: 1, `ReLU` | 
| **Spectral Block 2** | `SpectralConv1d` + `Conv1d` | $(B, 64, 60)$ | $(B, 64, 60)$ | Modes: 16, Skip kernel: 1, `ReLU` | 
| **Spectral Block 3** | `SpectralConv1d` + `Conv1d` | $(B, 64, 60)$ | $(B, 64, 60)$ | Modes: 16, Skip kernel: 1, `ReLU` | 
| **Projection (**$Q$**)** | `permute` + `nn.Linear` | $(B, 64, 60)$ | $(B, 60, 41)$ | Projects width 64 back to 41 features | 

### 6.4 Hyperparameters & Optimization

| Hyperparameter | Value | Description | 
 | ----- | ----- | ----- | 
| `Window Size` | 60 | Temporal domain sequence length | 
| `Input / Output Channels` | 41 | Number of SCADA physics features | 
| `Fourier Modes` ($k_{\text{max}}$) | 16 | Truncated low-frequency spectral components | 
| `Width` (Channels) | 64 | Latent operator channel dimension | 
| `Spectral Layers` | 4 | Number of cascaded Fourier integral blocks | 
| `Weight Initialization` | Complex random | Scaled by $\frac{1}{64 \times 64}$ | 
| `Batch Size` | 256 | Mini-batch size | 
| `Optimizer` | Adam ($lr = 10^{-3}$) | Optimization algorithm | 
| `Epochs` | 10 | Training passes | 
| `Best Val MSE` | 0.00046033 | Lowest reconstruction error among all models | 

## 7. Comparative Architecture & Hyperparameter Summary

| Specification | Model 1: IF + MaxZ | Model 2: LSTM Forecast | Model 3: LSTM Seq2Seq | Model 4: RNN Seq2Seq | Model 5: FNO-1D | 
 | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Model Category** | Ensemble / Statistical | Autoregressive Forecast | Seq2Seq Reconstruction | Seq2Seq Reconstruction | Spectral Operator Recon | 
| **Input Shape** | $(B, 41)$ | $(B, 60, 41)$ | $(B, 60, 41)$ | $(B, 60, 41)$ | $(B, 60, 41)$ | 
| **Target Output** | Binary / Anomaly score | $(B, 41)$ \[Next step\] | $(B, 60, 41)$ \[Full window\] | $(B, 60, 41)$ \[Full window\] | $(B, 60, 41)$ \[Full window\] | 
| **Hidden Units / Width** | 200 Trees | 64 | 64 | 64 | 64 (channel width) | 
| **Bottleneck / Modes** | N/A | N/A | 32 (Latent vector) | 32 (Latent vector) | 16 (Fourier modes) | 
| **Recurrent Cells** | None | 1 LSTM Layer | 2 LSTM Layers (Enc/Dec) | 2 RNN Layers (Enc/Dec) | None (FFT + Conv1D) | 
| **Activation Functions** | N/A | $\tanh$ (LSTM), Linear | $\tanh$ (LSTM), `ReLU` | `tanh` (RNN), `ReLU` | `ReLU` (Spectral skips) | 
| **Optimizer & LR** | N/A | Adam ($10^{-3}$) | Adam ($10^{-3}$) | Adam ($10^{-3}$) | Adam ($10^{-3}$) | 
| **Batch Size** | N/A | 256 | 256 | 256 | 256 | 
| **Training Epochs** | Single fit | 10 | 10 | 10 | 10 | 
| **Best Val Loss (MSE)** | N/A | 0.16059699 | 0.34089476 | 0.43054365 | **0.00046033** | 
| **Error Scoring Head** | IF score + MaxZ | Timestep Prediction MSE | Timestep Reconstruction MSE | Timestep Reconstruction MSE | Timestep Reconstruction MSE | 
| **Post-Processing** | EWMA ($\alpha=0.1$) | EWMA ($\alpha=0.1$) | EWMA ($\alpha=0.1$) | EWMA ($\alpha=0.1$) | EWMA ($\alpha=0.1$) | 

## 8. Calibration & Thresholding Strategies (Common to All Models)

Each model evaluates anomaly detection performance using two reference leak-free threshold calibration strategies:

1. **Strategy A (Chronological Validation Split):**

   * Calibration split: Past 70% of test stream ($N = 199,080$).

   * Evaluated strictly out-of-sample on unseen future 30% ($N = 85,320$).

   * Tunes $\tau$ over 50 quantiles in $[q_{0.90}, q_{0.999}]$ targeting maximum Point-Adjusted F1 (PA-F1).

2. **Strategy B (Unsupervised** $z$**-sigma Rule on Normal Validation Errors):**

   * Uses the 10% held-out normal validation set from training ($N = 89,640$).

   * Threshold calculated as: 

     $$
     \tau = \mu_{\text{val}} + z \cdot \sigma_{\text{val}}, \quad \text{with } z = 3.5
     $$

   * Strictly unsupervised with zero leakage of attack labels.

