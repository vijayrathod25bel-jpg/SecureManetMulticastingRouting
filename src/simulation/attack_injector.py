import numpy as np

class AttackInjector:
    @staticmethod
    def inject_attack(nodes_dict, node_id, attack_type, wormhole_partner_id=None):
        """Injects a specific attack type into a node."""
        if node_id not in nodes_dict:
            return
            
        node = nodes_dict[node_id]
        node.is_malicious = True
        node.attack_type = attack_type
        
        if attack_type == 'wormhole' and wormhole_partner_id is not None:
            node.wormhole_partner = wormhole_partner_id
            if wormhole_partner_id in nodes_dict:
                partner = nodes_dict[wormhole_partner_id]
                partner.is_malicious = True
                partner.attack_type = 'wormhole'
                partner.wormhole_partner = node_id
                
        print(f"[AttackInjector] Injected {attack_type} attack on Node {node_id}" + 
              (f" (Partner: {wormhole_partner_id})" if wormhole_partner_id else ""))
              
    @staticmethod
    def process_packet_forward(node, packet, next_node, energy_model):
        """
        Determines if a packet is successfully forwarded by a node.
        Returns:
            bool: True if forwarded, False if dropped.
        """
        if not node.is_alive():
            node.packets_dropped += 1
            return False
            
        # Drain energy for processing and transmission
        energy_model.consume_proc(node)
        energy_model.consume_tx(node)
        node.packets_forwarded += 1
        
        # Check malicious behaviors
        if node.is_malicious:
            if node.attack_type == 'blackhole':
                # Blackhole drops all packets
                node.packets_dropped += 1
                return False
                
            elif node.attack_type == 'dropping':
                # Selective dropping (50% drop rate)
                if np.random.rand() > 0.5:
                    node.packets_dropped += 1
                    return False
                    
            elif node.attack_type == 'wormhole':
                # Wormhole nodes tunnel to partner, but might drop or introduce delay
                # For simplicity, we drop 50% or add massive delay
                if np.random.rand() > 0.3:
                    node.packets_dropped += 1
                    return False
                    
        return True
