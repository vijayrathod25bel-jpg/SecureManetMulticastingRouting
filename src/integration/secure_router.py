from manet_secure_routing.src.optimization.fitness import FitnessEvaluator
from manet_secure_routing.src.optimization.hcdso import HCDSO
from manet_secure_routing.src.optimization.coa import CoatiOptimizer
from manet_secure_routing.src.optimization.dso import DolphinOptimizer
from manet_secure_routing.src.optimization.poa import PelicanOptimizer
from manet_secure_routing.src.optimization.bco import BorderCollieOptimizer
from manet_secure_routing.src.routing.multicast import RouteDecoder

class SecureRouter:
    def __init__(self, env, mitigation, config):
        self.env = env
        self.mitigation = mitigation
        self.config = config
        
    def find_secure_route(self, source_id, destinations, use_mitigation=True, algorithm="HCDSO"):
        """
        Executes the secure routing pipeline:
        1. Records features & predicts malicious nodes.
        2. Isolates malicious nodes from topology.
        3. Optimizes paths using the specified optimizer algorithm.
        """
        # 1. Traffic monitoring & feature extraction
        features = self.env.extract_node_features()
        for nid in range(self.env.node_count):
            self.mitigation.record_node_features(nid, features[nid])
            
        # 2. Intrusion detection & isolation
        if use_mitigation:
            malicious_nodes = self.mitigation.predict_malicious_nodes(self.env.nodes)
            isolated_graph = self.mitigation.mitigate_and_isolate(
                graph=self.env.topology.graph,
                malicious_nodes=malicious_nodes,
                nodes_dict=self.env.nodes
            )
        else:
            malicious_nodes = []
            isolated_graph = self.env.topology.graph
            
        # 3. Instantiate the selected routing optimizer
        pop_size = self.config['optimization']['population_size']
        max_iters = self.config['optimization']['max_iterations']
        dim = self.env.node_count
        
        if algorithm == "HCDSO":
            optimizer = HCDSO(dimension=dim, pop_size=pop_size, max_iterations=max_iters)
        elif algorithm == "COA":
            optimizer = CoatiOptimizer(dimension=dim)
        elif algorithm == "DSO":
            optimizer = DolphinOptimizer(dimension=dim)
        elif algorithm == "POA":
            optimizer = PelicanOptimizer(dimension=dim)
        elif algorithm == "BCO":
            optimizer = BorderCollieOptimizer(dimension=dim)
        else:
            raise ValueError(f"Unknown optimizer algorithm: {algorithm}")
            
        # Instantiate evaluator with isolated graph environment
        original_graph = self.env.topology.graph
        self.env.topology.graph = isolated_graph
        
        evaluator = FitnessEvaluator(
            env=self.env,
            source_id=source_id,
            destinations=destinations,
            config=self.config
        )
        
        # 4. Run optimization
        print(f"[SecureRouter] Running {algorithm} path optimization (Isolating: {malicious_nodes})...")
        best_priority, fit_history = optimizer.optimize(evaluator, pop_size=pop_size, max_iterations=max_iters)
            
        # 5. Restore original graph topology
        self.env.topology.graph = original_graph
        
        # Decode the final best route in the isolated graph to guarantee security
        secure_paths = RouteDecoder.decode_multicast_tree(
            graph=isolated_graph, 
            priority_vector=best_priority, 
            source=source_id, 
            destinations=destinations
        )
        
        return {
            'malicious_nodes': malicious_nodes,
            'paths': secure_paths,
            'best_priority': best_priority,
            'fit_history': fit_history
        }
