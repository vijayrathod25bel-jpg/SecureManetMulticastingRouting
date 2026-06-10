import numpy as np

class Node:
    def __init__(self, node_id, position=(0.0, 0.0), energy=100.0, trust=1.0, is_malicious=False):
        self.id = node_id
        self.position = np.array(position, dtype=np.float32)
        self.energy = float(energy)
        self.trust = float(trust)
        self.is_malicious = bool(is_malicious)
        
        self.neighbors = []
        
        # Traffic statistics (useful for features)
        self.packets_sent = 0
        self.packets_received = 0
        self.packets_forwarded = 0
        self.packets_dropped = 0
        
        # Attack behaviors
        self.attack_type = None  # None, 'blackhole', 'wormhole', etc.
        self.wormhole_partner = None  # Partner node ID for wormhole tunnel
        
    def reset_stats(self):
        self.packets_sent = 0
        self.packets_received = 0
        self.packets_forwarded = 0
        self.packets_dropped = 0
        
    def consume_energy(self, amount):
        self.energy = max(0.0, self.energy - amount)
        if self.energy == 0.0:
            self.trust = 0.0  # A dead node has no trust
            
    def is_alive(self):
        return self.energy > 0.0
        
    def __repr__(self):
        return f"Node(ID: {self.id}, Pos: {self.position}, Energy: {self.energy:.2f}, Trust: {self.trust:.2f}, Malicious: {self.is_malicious})"
