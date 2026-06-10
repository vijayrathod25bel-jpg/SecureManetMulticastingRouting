import numpy as np
import pandas as pd
from manet_secure_routing.src.simulation.node import Node
from manet_secure_routing.src.routing.topology import Topology
from manet_secure_routing.src.simulation.mobility import GaussMarkov, RandomWaypoint
from manet_secure_routing.src.simulation.energy_model import EnergyModel
from manet_secure_routing.src.simulation.attack_injector import AttackInjector
from manet_secure_routing.src.simulation.packet_flow import PacketFlowSimulator

class MANETEnvironment:
    def __init__(self, config):
        self.config = config
        self.sim_cfg = config['simulator']
        self.opt_cfg = config['optimization']
        
        self.node_count = self.sim_cfg['node_count']
        self.tx_range = self.sim_cfg['transmission_range']
        
        # Initialize nodes
        self.nodes = {}
        for i in range(self.node_count):
            # Place nodes randomly in the grid
            pos = np.random.uniform([0.0, 0.0], [self.sim_cfg['grid_width'], self.sim_cfg['grid_height']])
            self.nodes[i] = Node(
                node_id=i, 
                position=pos, 
                energy=self.sim_cfg['init_energy']
            )
            
        # Initialize subsystems
        self.topology = Topology(tx_range=self.tx_range)
        self.energy_model = EnergyModel(
            tx_rate=self.sim_cfg['tx_energy_rate'],
            rx_rate=self.sim_cfg['rx_energy_rate'],
            proc_rate=self.sim_cfg['proc_energy_rate']
        )
        self.attack_injector = AttackInjector()
        self.packet_simulator = PacketFlowSimulator(self.energy_model, self.attack_injector)
        
        # Initialize mobility model
        if self.sim_cfg['mobility_model'] == 'gauss_markov':
            self.mobility = GaussMarkov(
                width=self.sim_cfg['grid_width'], 
                height=self.sim_cfg['grid_height'], 
                max_speed=self.sim_cfg['max_speed'],
                alpha=self.sim_cfg['gauss_markov_alpha']
            )
        else:
            self.mobility = RandomWaypoint(
                width=self.sim_cfg['grid_width'], 
                height=self.sim_cfg['grid_height'], 
                max_speed=self.sim_cfg['max_speed'],
                pause_time=self.sim_cfg['random_waypoint_pause']
            )
            
        self.topology.update(self.nodes)
        self.time_step = 0
        
    def inject_attacks(self, attack_type, malicious_nodes_list):
        """Injects a specific attack type into multiple nodes."""
        # Clean previous attacks first
        for node in self.nodes.values():
            node.is_malicious = False
            node.attack_type = None
            node.wormhole_partner = None
            
        # Inject new attacks
        for i, nid in enumerate(malicious_nodes_list):
            if attack_type == 'wormhole' and i < len(malicious_nodes_list) - 1:
                # Pair nodes as wormhole partners
                self.attack_injector.inject_attack(self.nodes, nid, attack_type, wormhole_partner_id=malicious_nodes_list[i+1])
            else:
                self.attack_injector.inject_attack(self.nodes, nid, attack_type)
                
    def step(self, dt=1.0):
        """Simulates one time step: node mobility, topology updates, and energy drain."""
        self.time_step += 1
        
        # 1. Update positions
        for nid, node in self.nodes.items():
            if node.is_alive():
                new_pos = self.mobility.update(nid, node.position, dt=dt)
                node.position = new_pos
                
        # 2. Update topology
        self.topology.update(self.nodes)
        
        # 3. Simulate background traffic to gather packets stats and drain energy
        alive_ids = [nid for nid, node in self.nodes.items() if node.is_alive()]
        if len(alive_ids) > 1:
            for _ in range(5):  # 5 random packet transmissions per step
                src = np.random.choice(alive_ids)
                dst = np.random.choice(alive_ids)
                if src != dst:
                    # Find a short path to simulate background forwarding
                    try:
                        import networkx as nx
                        path = nx.shortest_path(self.topology.graph, source=src, target=dst)
                        for i in range(len(path)-1):
                            u = self.nodes[path[i]]
                            v = self.nodes[path[i+1]]
                            
                            # Forwarding event
                            if u.is_alive() and v.is_alive():
                                forwarded = self.attack_injector.process_packet_forward(u, 0, v.id, self.energy_model)
                                if forwarded:
                                    v.packets_received += 1
                                    self.energy_model.consume_rx(v)
                                else:
                                    break
                    except Exception:
                        pass
                        
    def extract_node_features(self):
        """Extracts a 15-dimensional feature vector for each node."""
        feature_data = []
        node_ids = sorted(self.nodes.keys())
        
        for nid in node_ids:
            node = self.nodes[nid]
            if not node.is_alive():
                # Dead node features (all zeros except energy which is 0)
                feat = [0.0] * 14 + [0.0]
                feature_data.append(feat)
                continue
                
            # Traffic stats
            sent = node.packets_sent
            received = node.packets_received
            forwarded = node.packets_forwarded
            dropped = node.packets_dropped
            
            total_active = forwarded + dropped
            drop_ratio = dropped / total_active if total_active > 0 else 0.0
            
            # Neighborhood stats
            neighbors = node.neighbors
            neighbor_count = len(neighbors)
            avg_n_energy = np.mean([self.nodes[nb].energy for nb in neighbors]) if neighbor_count > 0 else 0.0
            avg_n_trust = np.mean([self.nodes[nb].trust for nb in neighbors]) if neighbor_count > 0 else 0.0
            
            # Speed from mobility
            speed = 0.0
            if isinstance(self.mobility, GaussMarkov):
                speed = self.mobility.velocities.get(nid, 0.0)
            elif isinstance(self.mobility, RandomWaypoint):
                speed = self.mobility.speeds.get(nid, 0.0)
                
            # Compile feature list
            feat = [
                float(sent),
                float(received),
                float(forwarded),
                float(dropped),
                float(drop_ratio),
                float(node.energy),
                float(node.trust),
                float(speed),
                float(neighbor_count),
                float(avg_n_energy),
                float(avg_n_trust),
                float(sent / max(1.0, self.time_step)),
                float(forwarded / max(1.0, self.time_step)),
                float(received / max(1.0, self.time_step)),
                float(dropped / max(1.0, self.time_step))
            ]
            feature_data.append(feat)
            
        return np.array(feature_data, dtype=np.float32)
