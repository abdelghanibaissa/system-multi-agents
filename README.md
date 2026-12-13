# Rabat Emergency Multi-Agent Traffic & Routing Simulation

An asynchronous **Multi-Agent System** built on Rabat's real street network (`OSMnx` + `NetworkX`) where **Q-learning emergency ambulances**, **adaptive RL traffic lights**, and **autonomous background traffic** interact in real time.

![Rabat Multi-Agent Simulation](rabat_final_simulation.gif)

---

## Agents & Architecture

1. **`SmartTrafficLightAgent` (Q-Learning Intersection Control)**
   - Deployed at intersections with degree ≥ 3 on Rabat's drive road graph (`700m` radius around `(34.0181, -6.8355)`).
   - Observes queue congestion across signal phase groups, selects phases via ε-greedy Q-learning, and learns from negative waiting-count rewards.
   - Supports **emergency green-wave override** when an ambulance approaches.

2. **`SmartAmbulance` (RL Hospital Selection + Congestion-Aware Routing)**
   - Simulates `5` ambulance agents selecting among `3` hospitals (`4` beds each) using Q-learning rewards based on admission success and trip duration.
   - Routes dynamically over `NetworkX` shortest paths weighted by real-time road congestion: `length * (1 + active_cars)`.
   - Automatically blacklists full hospitals and re-routes.

3. **`AutoCar` & `hospital_manager`**
   - `40` autonomous vehicle agents generating realistic intersection congestion while respecting signal states.
   - Asynchronous background hospital bed turnover simulation.

---

## Tech Stack

- **Python** (`asyncio`, `threading`)
- **OSMnx** & **NetworkX** (real urban road-network graph)
- **Tabular Q-Learning** (multi-agent adaptive decisions)
- **Matplotlib / Pillow** (animated simulation export to `rabat_final_simulation.gif`)

---

## Run

```bash
pip install osmnx networkx matplotlib pillow
python main.py
```
