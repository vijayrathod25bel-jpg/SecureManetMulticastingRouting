import numpy as np

class PacketFlowSimulator:
    def __init__(self, energy_model, attack_injector):
        self.energy_model = energy_model
        self.attack_injector = attack_injector
        
    def simulate_multicast(self, source_id, destinations, paths, nodes_dict, num_packets=100, packet_size=512):
        """
        Simulates multicast packet forwarding from a source to multiple destinations.
        paths: dict of {dest_id: path_list} where path_list starts with source_id and ends with dest_id.
        """
        # Reset node stats for this simulation run
        for node in nodes_dict.values():
            node.reset_stats()
            
        total_sent = num_packets
        received_by_dest = {dest: 0 for dest in destinations}
        total_delay = 0.0
        total_hops = 0
        
        # Build the multicast tree: we represent it as a set of parents
        # parent_child_map: parent_id -> list of child_ids
        parent_child = {}
        for dest in destinations:
            if dest not in paths:
                continue
            path = paths[dest]
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                if u not in parent_child:
                    parent_child[u] = set()
                parent_child[u].add(v)
                
        # To simulate packet transmission down the tree, we do it packet-by-packet
        for pkt_idx in range(num_packets):
            # Queue of nodes to process: (node_id, path_delay, active)
            # We start at the source node
            queue = [(source_id, 0.0, True)]
            visited = set()
            
            # Nodes that received the packet in this run
            rec_nodes = {source_id}
            
            # Energy consumption for source sending
            source_node = nodes_dict[source_id]
            if source_node.is_alive():
                self.energy_model.consume_tx(source_node)
                source_node.packets_sent += 1
            else:
                continue # Source is dead
                
            while queue:
                curr_id, curr_delay, is_active = queue.pop(0)
                if curr_id in visited:
                    continue
                visited.add(curr_id)
                
                curr_node = nodes_dict[curr_id]
                
                # If there are children in the tree, forward to them
                if curr_id in parent_child:
                    for child_id in parent_child[curr_id]:
                        child_node = nodes_dict[child_id]
                        
                        # Reception consumes energy on child
                        if child_node.is_alive():
                            self.energy_model.consume_rx(child_node)
                            child_node.packets_received += 1
                            
                        # Calculate link delay (propagation + queue delay)
                        # base delay: 10ms + random jitter
                        link_delay = 10.0 + np.random.uniform(1.0, 5.0)
                        
                        # Add delay for processing
                        link_delay += 2.0
                        
                        # If node is malicious, add extra delay or drop packet
                        if curr_node.is_malicious:
                            if curr_node.attack_type == 'dos':
                                link_delay += 100.0  # Huge queuing delay
                            elif curr_node.attack_type == 'wormhole':
                                link_delay += 5.0  # Fast tunnel but might drop
                                
                        next_active = is_active
                        if is_active:
                            # Forwarding logic
                            forwarded = self.attack_injector.process_packet_forward(
                                curr_node, pkt_idx, child_id, self.energy_model
                            )
                            if forwarded and child_node.is_alive():
                                rec_nodes.add(child_id)
                                if child_id in received_by_dest:
                                    received_by_dest[child_id] += 1
                            else:
                                next_active = False # Dropped on this branch
                                
                        queue.append((child_id, curr_delay + link_delay, next_active))
                        
            # Record total delay for packets that successfully reached destinations
            for dest in destinations:
                if dest in rec_nodes:
                    # Delay is proportional to path length
                    path_len = len(paths[dest]) - 1
                    total_delay += (12.0 * path_len) + np.random.uniform(1.0, 5.0)
                    total_hops += path_len
                    
        # Metrics summary
        # PDR = average PDR across all destinations
        pdr_values = []
        for dest in destinations:
            pdr_values.append(received_by_dest[dest] / total_sent)
        avg_pdr = np.mean(pdr_values) if pdr_values else 0.0
        
        # Throughput = bytes received / time.
        # Let's say total time is proportional to max delay
        max_delay_ms = (12.0 * max([len(p) for p in paths.values()]) if paths else 1) * 10
        throughput = (sum(received_by_dest.values()) * packet_size * 8) / (max_delay_ms / 1000.0) if max_delay_ms > 0 else 0.0
        
        # Cumulative energy consumption of ALL nodes in the network
        total_energy_consumed = sum([100.0 - node.energy for node in nodes_dict.values()])
        
        # Average delay for packets received at destinations
        packets_rec_count = sum(received_by_dest.values())
        avg_delay = (total_delay / packets_rec_count) if packets_rec_count > 0 else 500.0 # penalty delay if none received
        
        # Average hop count to destinations
        avg_hop_count = (total_hops / packets_rec_count) if packets_rec_count > 0 else 50.0
        
        return {
            'throughput': throughput,
            'pdr': avg_pdr * 100.0,
            'energy': total_energy_consumed,
            'delay': avg_delay,
            'hop_count': avg_hop_count,
            'received_by_dest': received_by_dest
        }
