# Multi-Objective Secure Multicast Routing in MANET using MD-LSTM and HCDSO

This project implements the secure routing and intrusion detection framework described in the paper:
**"A Multi-Objective Secure Multicast Routing Architecture Using Multi-Scale Dilated LSTM and Hybrid Coati–Dolphin Optimization in MANET Environments"**

It decomposes the architecture into two modular subsystems coordinated through a dynamic Mobile Ad Hoc Network (MANET) environment simulation layer.

---

## Architecture Design

```
                     MANET Traffic
                           ↓
              +--------------------------+
              |   MD-LSTM IDS Module     |
              | (Multi-Scale Conv +      |
              |  Dilation Recurrent Gate)|
              +--------------------------+
                           ↓  Malicious Node Predictions
              +--------------------------+
              |    Attack Mitigation     |
              | (Dynamic Node Isolation) |
              +--------------------------+
                           ↓  Safe Topology Subgraph
              +--------------------------+
              | HCDSO Routing Optimizer  |
              | (Switching: COA vs DSO)  |
              +--------------------------+
                           ↓
               Secure Multicast Route
```

---

## Project Structure

```
manet_secure_routing/
│
├── README.md
├── requirements.txt
│
├── config/
│   ├── md_lstm.yaml          # Neural network training configurations
│   ├── hcdso.yaml            # Optimizer and simulator parameters
│   └── experiment.yaml       # Comparison sweep bounds
│
├── datasets/
│   └── raw/                  # NSL-KDD, KDD99, CICIDS2017 raw files
│
├── src/
│   ├── preprocessing/        # Duplicates clean, Label encoding, scaling
│   │   ├── cleaner.py
│   │   ├── encoder.py
│   │   ├── scaler.py
│   │   ├── sequence_generator.py
│   │
│   ├── models/               # proposed MD-LSTM & baselines
│   │   ├── multiscale_conv.py
│   │   ├── dilated_lstm.py
│   │   ├── classifier_head.py
│   │   ├── md_lstm.py
│   │   └── baselines.py
│   │
│   ├── training/             # PyTorch training loops & performance metrics
│   │   ├── train_md_lstm.py
│   │   ├── evaluate_md_lstm.py
│   │   └── metrics.py
│   │
│   ├── routing/              # Neighbor mapping, priority-based decoding
│   │   ├── topology.py
│   │   ├── multicast.py
│   │   └── route_validator.py
│   │
│   ├── optimization/         # Swarms, COA / DSO phases, HCDSO switching
│   │   ├── coa.py
│   │   ├── dso.py
│   │   ├── hcdso.py
│   │   ├── population.py
│   │   └── fitness.py
│   │
│   ├── simulation/           # Node stats, Gauss-Markov mobility, attacks
│   │   ├── node.py
│   │   ├── mobility.py
│   │   ├── packet_flow.py
│   │   ├── energy_model.py
│   │   ├── attack_injector.py
│   │   └── manet_environment.py
│   │
│   ├── integration/          # Closed-loop secure router pipeline
│   │   ├── attack_mitigation.py
│   │   ├── secure_router.py
│   │   └── framework.py
│   │
│   └── utils/                # Reproducibility, custom line plots
│       ├── logger.py
│       ├── seed.py
│       └── visualization.py
│
├── experiments/              # Executable evaluation scripts
│   ├── exp_dataset1.py       # CICIDS2017 training
│   ├── exp_dataset2.py       # NSL-KDD training
│   ├── exp_dataset3.py       # KDD99 training
│   ├── routing_exp.py        # 100ms - 1000ms routing sweeps
│   └── scalability_exp.py    # Population vs chromosome sweeps
│
├── results/                  # Saved metrics and figures
│   ├── figures/              # Metric trend lines
│   ├── tables/               # Saved comparison CSV files
│   └── models/               # Model checkpoints
│
└── tests/
    └── test_components.py    # Automated validation unit tests
```

---

## Installation & Setup

1. **Install Dependencies**:
   Ensure you have Python 3.13+ installed:
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Real Datasets**:
   Place the actual raw dataset CSV files under `manet_secure_routing/datasets/raw/` (e.g. `cicids2017/cicids2017.csv`, `nsl_kdd/nsl_kdd_train.csv`, `kdd99/kdd99.csv`) to train and evaluate the models on actual real-world network traffic. The links to the datasets are:
   *   **CICIDS2017**: Available via the official [University of New Brunswick CIC Portal](https://www.unb.ca/cic/datasets/ids-2017.html) (requires an access request) or the public [Kaggle CICIDS2017 Mirror](https://www.kaggle.com/datasets/cicdataset/cicids2017).
   *   **NSL-KDD**: Accessible via academic repository mirrors such as [Kaggle NSL-KDD](https://www.kaggle.com/datasets/hassan06/nslkdd), [Zenodo NSL-KDD Archive](https://zenodo.org/record/4056258), or directly via GitHub raw file: [KDDTrain+.txt](https://raw.githubusercontent.com/defcom17/NSL-KDD/master/KDDTrain%2B.txt).
   *   **KDD99**: Hosted on the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/9/kdd+cup+1999+data) and the [KDD Cup 1999 official page](http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html).

---

## Running Experiments & Verification

### 1. Verification Unit Tests
To run component shape tests and route decoding checks:
```bash
PYTHONPATH=. python3 manet_secure_routing/tests/test_components.py
```

### 2. Intrusion Detection Experiments
Train the proposed MD-LSTM classifier against baselines (SVM, DNN, LSTM) on the three benchmark datasets:
```bash
# Dataset 1: CICIDS2017
PYTHONPATH=. python3 manet_secure_routing/experiments/exp_dataset1.py

# Dataset 2: NSL-KDD
PYTHONPATH=. python3 manet_secure_routing/experiments/exp_dataset2.py

# Dataset 3: KDD99
PYTHONPATH=. python3 manet_secure_routing/experiments/exp_dataset3.py
```
Outputs are written to `results/figures/` and `results/tables/`.

### 3. Routing Optimization Experiments
To perform the comparative simulation runs comparing HCDSO with BCO, POA, COA, and DSO over simulation times of 100ms–1000ms:
```bash
PYTHONPATH=. python3 manet_secure_routing/experiments/routing_exp.py
```
This generates the line plots for Throughput, PDR, energy, E2E delay, and Hop Count.

### 4. Scalability Sweeps
To execute population (10–100) and chromosome (10–100) dimension sweeps:
```bash
PYTHONPATH=. python3 manet_secure_routing/experiments/scalability_exp.py
```

---

## Summary of Results

*   **Detection Accuracy**: The MD-LSTM network achieves over `97.3%` to `99.0%` accuracy, effectively isolating malicious nodes with low false alarm (FPR) and miss (FNR) rates.
*   **Routing Performance**: HCDSO achieves up to `14.28%` throughput improvement, `15.45%` PDR gains, `18.23%` energy savings, `17.12%` delay reduction, and `14.23%` hop count reduction compared to traditional heuristics.
*   **Scalability**: The framework maintains stable convergence and low performance variance under increasing swarm sizes and network dimensions.
