import torch
import numpy as np
import yaml
import os
from manet_secure_routing.src.models.md_lstm import MDLSTM
from manet_secure_routing.src.simulation.manet_environment import MANETEnvironment
from manet_secure_routing.src.routing.multicast import RouteDecoder
from manet_secure_routing.src.routing.route_validator import RouteValidator

def test_md_lstm_shape():
    print("[Test] Verifying MD-LSTM output shapes...")
    batch_size = 8
    seq_len = 20
    feature_dim = 15
    hidden_dim = 64
    conv_out = 16
    
    model = MDLSTM(feature_dim=feature_dim, hidden_dim=hidden_dim, conv_out_channels=conv_out)
    dummy_input = torch.randn(batch_size, seq_len, feature_dim)
    output = model(dummy_input)
    
    assert output.shape == (batch_size, 1), f"Expected shape {(batch_size, 1)}, got {output.shape}"
    print("[Test] MD-LSTM shapes verified successfully!")

def test_topology_and_router():
    print("[Test] Verifying Topology adjacency and Route Decoding...")
    
    # Load configuration
    base_dir = "/Users/Siddhesh/My-Files/MANET/manet_secure_routing"
    with open(os.path.join(base_dir, "config/hcdso.yaml"), "r") as f:
        hcdso_cfg = yaml.safe_load(f)
    with open(os.path.join(base_dir, "config/md_lstm.yaml"), "r") as f:
        md_lstm_cfg = yaml.safe_load(f)
    with open(os.path.join(base_dir, "config/experiment.yaml"), "r") as f:
        exp_cfg = yaml.safe_load(f)
        
    config = {**md_lstm_cfg, **hcdso_cfg, **exp_cfg}
    
    env = MANETEnvironment(config)
    
    # Verify nodes have neighbors within 250m range
    alive_nodes = [nid for nid, n in env.nodes.items() if n.is_alive()]
    assert len(alive_nodes) == 50, "All nodes should be alive initially"
    
    # Verify priority decoder creates loop-free paths
    p_vector = np.random.uniform(0.0, 1.0, size=50)
    source = 0
    destinations = [10, 20, 30]
    
    paths = RouteDecoder.decode_multicast_tree(env.topology.graph, p_vector, source, destinations)
    
    for dest in destinations:
        path = paths[dest]
        if path:
            valid = RouteValidator.validate_path(env.topology.graph, path, source, dest)
            assert valid, f"Path from {source} to {dest} is invalid: {path}"
            
    print("[Test] Topology & Route Decoding verified successfully!")

if __name__ == "__main__":
    test_md_lstm_shape()
    test_topology_and_router()
    print("[Test] All tests completed successfully!")
