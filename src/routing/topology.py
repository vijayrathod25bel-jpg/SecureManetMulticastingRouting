import networkx as nx
import numpy as np

class Topology:
    def __init__(self, tx_range=250.0):
        self.tx_range = tx_range
        self.graph = nx.Graph()
        
    def update(self, nodes_dict):
        """Rebuilds the network graph based on physical proximity of alive nodes."""
        self.graph.clear()
        
        # Find all alive nodes
        alive_nodes = [nid for nid, node in nodes_dict.items() if node.is_alive()]
        self.graph.add_nodes_from(alive_nodes)
        
        # Add edges for nodes within transmission range
        num_nodes = len(alive_nodes)
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                nid_a = alive_nodes[i]
                nid_b = alive_nodes[j]
                node_a = nodes_dict[nid_a]
                node_b = nodes_dict[nid_b]
                
                distance = np.linalg.norm(node_a.position - node_b.position)
                if distance <= self.tx_range:
                    # The edge weight is the physical distance (useful for delay/cost computations)
                    self.graph.add_edge(nid_a, nid_b, weight=distance)
                    
        # Update neighbor lists in each Node object
        for nid in nodes_dict.keys():
            if nid in self.graph:
                nodes_dict[nid].neighbors = list(self.graph.neighbors(nid))
            else:
                nodes_dict[nid].neighbors = []
                
        return self.graph
