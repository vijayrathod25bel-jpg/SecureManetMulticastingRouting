import os
import yaml
from manet_secure_routing.src.simulation.manet_environment import MANETEnvironment
from manet_secure_routing.src.integration.attack_mitigation import AttackMitigation
from manet_secure_routing.src.integration.secure_router import SecureRouter

class SecureRoutingFramework:
    def __init__(self, config_dir="/Users/Siddhesh/My-Files/MANET/manet_secure_routing/config"):
        # Load configs
        with open(os.path.join(config_dir, "md_lstm.yaml"), "r") as f:
            self.md_lstm_cfg = yaml.safe_load(f)
        with open(os.path.join(config_dir, "hcdso.yaml"), "r") as f:
            self.hcdso_cfg = yaml.safe_load(f)
        with open(os.path.join(config_dir, "experiment.yaml"), "r") as f:
            self.exp_cfg = yaml.safe_load(f)
            
        self.config = {
            **self.md_lstm_cfg,
            **self.hcdso_cfg,
            **self.exp_cfg
        }
        
    def run_secure_routing_simulation(self, model=None, attack_type="blackhole", 
                                      malicious_nodes=None, use_mitigation=True, 
                                      num_packets=100, simulation_steps=25,
                                      algorithm="HCDSO"):
        """Runs the entire secure routing simulation pipeline."""
        if malicious_nodes is None:
            malicious_nodes = [10, 20, 30]  # default attackers
            
        # 1. Initialize environment
        print("[Framework] Initializing MANET environment...")
        env = MANETEnvironment(self.config)
        
        # 2. Inject attacks
        env.inject_attacks(attack_type, malicious_nodes)
        
        # 3. Initialize mitigation manager with model
        mitigation = AttackMitigation(model=model)
        
        # 4. Warm up environment (simulate 25 steps to generate traffic patterns for sequences)
        print(f"[Framework] Simulating {simulation_steps} initial steps to generate node traffic features...")
        for step in range(simulation_steps):
            env.step()
            # Record features at each step
            features = env.extract_node_features()
            for nid in range(env.node_count):
                mitigation.record_node_features(nid, features[nid])
                
        # 5. Initialize secure router and find routes
        router = SecureRouter(env, mitigation, self.config)
        source = self.exp_cfg['experiments']['routing']['source_node']
        destinations = self.exp_cfg['experiments']['routing']['multicast_destinations']
        
        result = router.find_secure_route(
            source_id=source,
            destinations=destinations,
            use_mitigation=use_mitigation,
            algorithm=algorithm
        )
        
        # 6. Evaluate routing performance over target number of packets
        print(f"[Framework] Running evaluation: transmitting {num_packets} packets along secure multicast tree...")
        eval_metrics = env.packet_simulator.simulate_multicast(
            source_id=source,
            destinations=destinations,
            paths=result['paths'],
            nodes_dict=env.nodes,
            num_packets=num_packets,
            packet_size=self.config['simulator']['packet_size']
        )
        
        return {
            'sim_results': eval_metrics,
            'routing_result': result,
            'env': env
        }
