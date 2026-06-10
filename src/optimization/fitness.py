import numpy as np
from manet_secure_routing.src.routing.multicast import RouteDecoder

class FitnessEvaluator:
    def __init__(self, env, source_id, destinations, config):
        self.env = env
        self.source_id = source_id
        self.destinations = destinations
        self.config = config
        self.opt_cfg = config['optimization']
        self.weights = self.opt_cfg['fitness_weights']
        
    def evaluate(self, priority_vector):
        """
        Decodes the priority vector, simulates packet flow, and computes a multi-objective fitness score.
        Returns:
            float: fitness value (higher is better)
        """
        # 1. Decode priorities into a multicast tree in the current topology
        graph = self.env.topology.graph
        paths = RouteDecoder.decode_multicast_tree(graph, priority_vector, self.source_id, self.destinations)
        
        # Check if routing is possible (at least one valid path)
        valid_paths = {d: p for d, p in paths.items() if len(p) > 1}
        if not valid_paths:
            # Complete failure - return very low fitness
            return -1e6
            
        # 2. Run a fast, lightweight packet flow simulation (e.g. 20 packets) to evaluate quality
        sim_results = self.env.packet_simulator.simulate_multicast(
            source_id=self.source_id,
            destinations=self.destinations,
            paths=paths,
            nodes_dict=self.env.nodes,
            num_packets=20, # Fast simulation for fitness updates
            packet_size=self.config['simulator']['packet_size']
        )
        
        # 3. Normalize metrics to [0, 1] range
        th = sim_results['throughput']
        pdr = sim_results['pdr']
        energy = sim_results['energy']
        delay = sim_results['delay']
        hop_count = sim_results['hop_count']
        
        # Reference normalization values
        th_norm = min(1.0, th / 120000.0) if th > 0 else 0.0
        pdr_norm = pdr / 100.0
        
        # Minimize energy, delay, hop count -> maximize their reciprocals
        # We add epsilon to prevent division by zero
        eps = 1e-5
        energy_score = 1.0 / (max(0.1, energy) + eps)
        delay_score = 100.0 / (max(10.0, delay) + eps)
        hop_score = 5.0 / (max(2.0, hop_count) + eps)
        
        # 4. Compute weighted sum
        fitness = (
            self.weights['w_throughput'] * th_norm +
            self.weights['w_pdr'] * pdr_norm +
            self.weights['w_energy'] * energy_score +
            self.weights['w_delay'] * delay_score +
            self.weights['w_hop_count'] * hop_score
        )
        
        return float(fitness)
