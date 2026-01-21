import asyncio
import time
import random
import threading
import networkx as nx
import math
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for GIF generation
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import osmnx as ox

# --- CONFIGURATION ---
NUM_AMBULANCES = 5
NUM_CARS = 40           
SIMULATION_STEPS = 200  
LOCATION_QUERY = (34.0181, -6.8355) # Rabat, Morocco (City Center)
DIST_RADIUS = 700       

# --- SHARED STATE & GLOBAL VARS ---
state_lock = threading.Lock()

print(f"--- 🌍 DOWNLOADING MAP: Rabat (Radius: {DIST_RADIUS}m) ---")
city_graph = ox.graph_from_point(LOCATION_QUERY, dist=DIST_RADIUS, network_type='drive')

try:
    city_graph = ox.convert.to_undirected(city_graph)
except AttributeError:
    city_graph = ox.utils_graph.get_undirected(city_graph)

node_positions = {node: (data['x'], data['y']) for node, data in city_graph.nodes(data=True)}
all_nodes = list(city_graph.nodes())

# Global Dynamic State
agent_positions = {}      
agent_traces = {}         
hospital_data = {}        
edge_congestion = {}      
traffic_light_agents = {} 
ambulance_q_table = {}    

# Initialize Congestion Map
for u, v in city_graph.edges():
    edge_congestion[(u, v)] = 0
    edge_congestion[(v, u)] = 0

# --- INITIALIZE HOSPITALS ---
hospital_nodes = random.sample(all_nodes, 3)
for i, node in enumerate(hospital_nodes):
    hospital_data[f"hosp_{i}"] = {'node': node, 'beds': 4, 'free': 4}


# ==========================================
# AGENT 1: SMART TRAFFIC LIGHT (RL)
# ==========================================
class SmartTrafficLightAgent:
    def __init__(self, node_id):
        self.node = node_id
        self.q_table = {} 
        self.alpha = 0.5 
        self.epsilon = 0.2
        self.emergency_override = False
        
        neighbors = list(city_graph.neighbors(node_id))
        mid = len(neighbors) // 2
        self.phase_groups = {
            0: neighbors[:mid],  
            1: neighbors[mid:]   
        }
        self.current_phase = 0 

    def get_waiting_counts(self):
        counts = {0: 0, 1: 0}
        with state_lock:
            for phase, neighbors in self.phase_groups.items():
                for n in neighbors:
                    counts[phase] += edge_congestion.get((n, self.node), 0)
        return counts[0], counts[1]

    def is_green_for(self, coming_from_node):
        if self.emergency_override: return True 
        return coming_from_node in self.phase_groups[self.current_phase]

    async def run(self):
        while True:
            if self.emergency_override:
                await asyncio.sleep(0.5)
                continue

            # 1. OBSERVE
            c0, c1 = self.get_waiting_counts()
            state = (c0 > 0, c1 > 0) 

            if state not in self.q_table: self.q_table[state] = [0.0, 0.0]

            # 2. DECIDE 
            if random.random() < self.epsilon:
                action = random.choice([0, 1])
            else:
                action = 0 if self.q_table[state][0] > self.q_table[state][1] else 1
            
            self.current_phase = action

            await asyncio.sleep(2)

            # 3. LEARN
            new_c0, new_c1 = self.get_waiting_counts()
            reward = -(new_c0 + new_c1)
            
            next_state = (new_c0 > 0, new_c1 > 0)
            if next_state not in self.q_table: self.q_table[next_state] = [0.0, 0.0]
            
            old_q = self.q_table[state][action]
            max_future = max(self.q_table[next_state])
            self.q_table[state][action] = old_q + self.alpha * (reward + 0.9 * max_future - old_q)


# ==========================================
# AGENT 2: AUTONOMOUS CAR (TRAFFIC)
# ==========================================
class AutoCar:
    def __init__(self, name, start_node):
        self.name = name
        self.node = start_node
        self.path = []
        self.current_edge = None
        with state_lock:
            agent_positions[self.name] = node_positions[start_node]

    async def run(self):
        while True:
            if not self.path:
                dest = random.choice(all_nodes)
                try:
                    self.path = nx.shortest_path(city_graph, self.node, dest, weight='length')
                    if self.path: self.path.pop(0)
                except: pass

            if self.path:
                next_node = self.path[0]
                can_move = True
                
                if next_node in traffic_light_agents:
                    agent = traffic_light_agents[next_node]
                    if not agent.is_green_for(self.node):
                        can_move = False 
                
                if can_move:
                    with state_lock:
                        if self.current_edge:
                            u, v = self.current_edge
                            if edge_congestion.get((u, v), 0) > 0: edge_congestion[(u, v)] -= 1
                            if edge_congestion.get((v, u), 0) > 0: edge_congestion[(v, u)] -= 1
                        
                        edge_key = (self.node, next_node)
                        if edge_key not in edge_congestion: edge_congestion[edge_key] = 0
                        edge_congestion[edge_key] += 1
                        self.current_edge = edge_key

                    self.node = self.path.pop(0)
                    with state_lock:
                        agent_positions[self.name] = node_positions[self.node]
                    
                    # Cars move fast
                    await asyncio.sleep(0.1) 
                else:
                    await asyncio.sleep(0.5) 
            else:
                await asyncio.sleep(1)


# ==========================================
# AGENT 3: SMART AMBULANCE (SLOWED DOWN)
# ==========================================
class SmartAmbulance:
    def __init__(self, name, start_node):
        self.name = name
        self.node = start_node
        self.start_ref = start_node
        self.path = []
        self.target_h = None
        self.blacklisted_hospitals = [] 
        self.epsilon = 0.3
        self.trip_start_time = 0
        
        with state_lock:
            agent_positions[self.name] = node_positions[start_node]
            agent_traces[self.name] = [node_positions[start_node]]

    def get_traffic_weight(self, u, v, d):
        base = d.get('length', 10)
        cars = edge_congestion.get((u, v), 0) + edge_congestion.get((v, u), 0)
        return base * (1 + cars)

    async def run(self):
        while True:
            # --- PHASE 1: CHOOSE TARGET ---
            if not self.target_h:
                if not self.blacklisted_hospitals:
                    self.start_ref = self.node
                    if self.start_ref not in ambulance_q_table:
                        ambulance_q_table[self.start_ref] = {h: 0.0 for h in hospital_data}

                choices = [h for h in hospital_data.keys() if h not in self.blacklisted_hospitals]
                
                if not choices:
                    print(f"[{self.name}] ⚠️ ALL HOSPITALS FULL! Waiting...")
                    await asyncio.sleep(2)
                    self.blacklisted_hospitals = [] 
                    continue

                if random.random() < self.epsilon:
                    self.target_h = random.choice(choices)
                else:
                    q_vals = ambulance_q_table[self.start_ref]
                    valid_q = {k: v for k, v in q_vals.items() if k in choices}
                    self.target_h = max(valid_q, key=valid_q.get)

                dest_node = hospital_data[self.target_h]['node']
                self.trip_start_time = time.time()
                
                try:
                    self.path = nx.shortest_path(city_graph, self.node, dest_node, weight=self.get_traffic_weight)
                    if self.path: self.path.pop(0)
                except:
                    self.target_h = None; continue

            # --- PHASE 2: DRIVE ---
            if self.path:
                next_node = self.path[0]
                
                if next_node in traffic_light_agents:
                    traffic_light_agents[next_node].emergency_override = True

                self.node = self.path.pop(0)
                pos = node_positions[self.node]
                
                with state_lock:
                    agent_positions[self.name] = pos
                    agent_traces[self.name].append(pos)

                if next_node in traffic_light_agents:
                    asyncio.create_task(self.release_light(next_node))

                # --- AMBULANCE SPEED: SLOW (0.3s) ---
                await asyncio.sleep(0.3) 
            
            # --- PHASE 3: ARRIVAL & CHECK ---
            else:
                h_data = hospital_data[self.target_h]
                admitted = False
                
                with state_lock:
                    if h_data['free'] > 0:
                        h_data['free'] -= 1
                        admitted = True
                
                duration = time.time() - self.trip_start_time
                old_q = ambulance_q_table[self.start_ref][self.target_h]

                if admitted:
                    reward = 100 - duration
                    ambulance_q_table[self.start_ref][self.target_h] = old_q + 0.6 * (reward - old_q)
                    print(f"[{self.name}] ✅ ADMITTED at {self.target_h}. Time: {duration:.1f}s")
                    
                    await asyncio.sleep(1)
                    self.blacklisted_hospitals = []
                    self.target_h = None
                    new_start = random.choice(all_nodes)
                    self.node = new_start
                    with state_lock: 
                        agent_traces[self.name] = [node_positions[new_start]]
                        agent_positions[self.name] = node_positions[new_start]
                else:
                    print(f"[{self.name}] ❌ FULL at {self.target_h}. Re-routing...")
                    
                    reward = -100 - duration
                    ambulance_q_table[self.start_ref][self.target_h] = old_q + 0.6 * (reward - old_q)
                    
                    self.blacklisted_hospitals.append(self.target_h)
                    self.target_h = None

    async def release_light(self, node_id):
        await asyncio.sleep(0.5)
        if node_id in traffic_light_agents:
            traffic_light_agents[node_id].emergency_override = False

# --- BACKGROUND TASK: FREE UP BEDS ---
async def hospital_manager():
    while True:
        await asyncio.sleep(6) 
        with state_lock:
            for h in hospital_data.values():
                if h['free'] < h['beds']:
                    if random.random() > 0.4:
                        h['free'] += 1

# --- ANIMATION GENERATOR ---
def generate_gif():
    print(f"--- 🎥 GENERATING GIF ({SIMULATION_STEPS} Frames) ---")
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.subplots_adjust(0,0,1,1)
    
    edge_lines = []
    for u, v in city_graph.edges():
        edge_lines.append(([node_positions[u][0], node_positions[v][0]], 
                           [node_positions[u][1], node_positions[v][1]]))

    def update(frame):
        ax.clear()
        ax.set_axis_off()
        ax.set_title(f"Rabat AI Traffic Sim | Frame {frame}", fontsize=14)

        # Draw Roads
        for xs, ys in edge_lines:
            ax.plot(xs, ys, color='#dddddd', linewidth=1, zorder=1)

        # Draw Traffic Lights (Small - Size 3.5)
        with state_lock:
            for node, agent in traffic_light_agents.items():
                if agent.emergency_override:
                    color = 'cyan'
                else:
                    color = 'red' if agent.current_phase == 0 else 'green'
                
                px, py = node_positions[node]
                ax.plot(px, py, 'o', color=color, markersize=3.5, markeredgecolor='black', markeredgewidth=0.5, zorder=3)

        # Draw Hospitals
        for h_id, data in hospital_data.items():
            color = '#00cc00' if data['free'] > 0 else '#cc0000'
            hx, hy = node_positions[data['node']]
            ax.plot(hx, hy, 'P', color=color, markersize=14, markeredgecolor='white', zorder=5)

        # Draw Agents
        with state_lock:
            for name, trace in agent_traces.items():
                if len(trace) > 1:
                    xs, ys = zip(*trace)
                    ax.plot(xs, ys, color='#00aaff', alpha=0.3, linewidth=1, zorder=3)
            
            for name, pos in agent_positions.items():
                if "amb" in name:
                    # Blue Squares for Ambulance
                    ax.plot(pos[0], pos[1], 's', color='#0055ff', markersize=9, markeredgecolor='white', zorder=6)
                else:
                    # Black Dots for Cars
                    ax.plot(pos[0], pos[1], 'o', color='#333333', markersize=5, zorder=4)

    ani = FuncAnimation(fig, update, frames=SIMULATION_STEPS)
    ani.save("rabat_final_simulation.gif", writer='pillow', fps=4)
    print("--- ✅ DONE: Saved 'rabat_final_simulation.gif' ---")

# --- MAIN EXECUTION ---
async def main():
    print("Initializing AI Traffic Lights...")
    for node in all_nodes:
        if city_graph.degree[node] >= 3:
            agent = SmartTrafficLightAgent(node)
            traffic_light_agents[node] = agent
            asyncio.create_task(agent.run())

    asyncio.create_task(hospital_manager())

    for i in range(NUM_AMBULANCES):
        start = random.choice(all_nodes)
        asyncio.create_task(SmartAmbulance(f"amb_{i}", start).run())

    for i in range(NUM_CARS):
        start = random.choice(all_nodes)
        asyncio.create_task(AutoCar(f"car_{i}", start).run())

    print("--- 🚀 SIMULATION RUNNING ---")
    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass

if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    
    def run_loop(l):
        asyncio.set_event_loop(l)
        l.run_until_complete(main())

    t = threading.Thread(target=run_loop, args=(loop,), daemon=True)
    t.start()
    
    time.sleep(5) 
    
    print(f"Running simulation for {SIMULATION_STEPS/5} seconds...")
    try:
        time.sleep(35) 
    except KeyboardInterrupt:
        pass
    
    generate_gif()