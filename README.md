# Intelligent Adaptive Cyber Defense System Using Deep Reinforcement Learning

An ML model **detects and classifies** network threats. A reinforcement learning agent **learns how to respond** to them (Allow, Monitor, Block or Isolate) by trial and error in a simulated network.

```
 network flow ──► Threat Detector (Random Forest) ──► class probabilities + severity
                                                          │
                     host & network context ──────────────┤
                                                          ▼
                                             RL Agent (Q-Learning / DQN / PPO)
                                                          │
                                   Allow / Monitor / Block / Isolate
                                                          ▼
                       Simulated network: compromises, lateral movement,
                       downtime ──► reward ──► agent improves its policy
```

## Quick start

```bash
pip install -r requirements.txt
python run_all.py                 # about 5 minutes on a laptop CPU
streamlit run dashboard/app.py
```

`run_all.py` generates the data, trains the detector, trains Q-Learning, DQN and PPO, and evaluates every defender.

### Using the real CICIDS2017 dataset
1. Download `MachineLearningCSV.zip` from https://www.unb.ca/cic/datasets/ids-2017.html
2. Unzip the CSV files into `data/raw/`
3. `python run_all.py --cicids`

The synthetic generator uses the same column names as CICIDS2017, so nothing else changes.

## Project structure

| File | Purpose |
|---|---|
| `config.py` | Classes, severities, actions, environment settings and reward values |
| `data/generate_synthetic.py` | CICIDS-like synthetic flows (works offline) |
| `data/load_cicids.py` | Loads CICIDS2017 and maps its 15 labels into 7 classes |
| `detection/train_detector.py` | Random Forest threat classifier, report and confusion matrix |
| `env/network_env.py` | **Gymnasium environment**: the simulated network |
| `agents/baselines.py` | Allow-all, Random and Rule-based (static IPS) defenders |
| `agents/q_learning.py` | Tabular Q-Learning |
| `agents/train_deep_rl.py` | DQN and PPO (Stable-Baselines3) |
| `evaluate.py` | Compares all defenders on 100 unseen scenarios and produces plots |
| `dashboard/app.py` | Streamlit dashboard |

## RL problem formulation (MDP)

**Environment.** 12 internal hosts, each with a criticality between 0.2 and 1.0 (servers matter more). Each step, one flow arrives: normal traffic, an external attack, or malicious traffic from an already-compromised host. An episode lasts 200 steps, or ends early in a **breach** if more than 50% of hosts are compromised.

**Why it is sequential (true RL, not just classification).** Allowing an attack can compromise a host. A compromised host keeps sending Botnet/Infiltration traffic, infects other hosts (lateral movement, 3% per step), and costs reward every step until it is isolated. Isolating cleans the host but takes it offline for 8 steps. So today's action changes tomorrow's states and rewards.

**State (16 values, all in 0 to 1).** The detector's 7 class probabilities, confidence, predicted severity, the host's recent alert score, host criticality, whether the host was recently isolated, network-wide alert level, fraction of hosts isolated, recent attack rate, and episode progress. The agent **never sees the true label or which hosts are really compromised**, just like a real security team.

**Actions.** 0 Allow · 1 Monitor · 2 Block · 3 Isolate

**Reward.**

| Event | Reward |
|---|---|
| Normal flow allowed / monitored | +1 / +0.5 |
| Normal flow blocked (false positive) | −4 |
| Healthy host isolated on normal traffic | −8 |
| Attack allowed | −4 × severity (+ chance of compromise) |
| Attack monitored | +0.5 × severity (compromise chance reduced to 40%) |
| Attack blocked | +3 × severity |
| Attack isolated | +2 × severity |
| Isolating a host that really was compromised | +12 |
| Each compromised host, each step | −1 |
| Each isolated host, each step | −0.4 × criticality |
| Breach | −100 |

Severity: PortScan = 1, BruteForce and WebAttack = 2, DDoS, Botnet and Infiltration = 3.

## Results (synthetic data, 100 unseen evaluation scenarios)

**Threat detector:** 92.3% accuracy. Volumetric attacks (DDoS, PortScan, BruteForce) are detected at over 98%. Stealthy Botnet (52% recall) and Infiltration (24% recall) traffic is much harder, which is consistent with what is reported for CICIDS2017.

| Defender | Mean return | Breach rate | Attacks stopped | False-positive rate | Hosts compromised |
|---|---|---|---|---|---|
| Allow-all | −423 | 100% | 0% | 0.0% | 7.1 |
| Random | −396 | 40% | 49% | 47.3% | 14.4 |
| Rule-based IPS | −69 | 64% | 74% | 2.4% | 7.8 |
| Q-Learning | 380 | 1% | 88% | 3.8% | 3.0 |
| Deep Q-Network | 406 | 3% | 91% | 5.7% | 4.0 |
| **PPO** | **455** | **0%** | **91%** | 5.0% | **2.9** |

**What the agents learned** (`results/action_distribution.png`):
- **Block** external DDoS, PortScan and BruteForce. The rule set isolates DDoS targets, which wastes availability, because the attacker is outside the network.
- **Isolate** hosts that emit Botnet traffic. This is the only action that cleans an infected machine, so the agents learned it is worth the downtime.
- **Monitor** some uncertain or normal-looking traffic. Monitoring is cheap and lowers the chance that a missed stealthy attack succeeds, so the agents hedge against the detector's blind spots.
- The rule-based defender has the lowest false-positive rate, but it lets missed stealthy attacks spread and is breached in 64% of scenarios. The RL agents accept a few more false positives to stop almost all breaches.

**Learning speed:** PPO and DQN pass the rule-based baseline within about 100 to 150 episodes. Tabular Q-Learning needs about 400 episodes because its compressed state hides some information.

## Limitations and future work
- Results use synthetic data. Re-run with `--cicids` for the real dataset.
- Network dynamics (spread rates, isolation time) are simplified assumptions.
- Future work: multi-host actions, an adaptive attacker (multi-agent RL), richer environments such as CybORG or CyberBattleSim, and reward tuning for different organisational priorities (availability vs. security).
