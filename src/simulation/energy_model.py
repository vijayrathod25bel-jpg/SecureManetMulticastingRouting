class EnergyModel:
    def __init__(self, tx_rate=0.005, rx_rate=0.003, proc_rate=0.001):
        """
        tx_rate: Energy consumed per packet transmitted (Joules)
        rx_rate: Energy consumed per packet received (Joules)
        proc_rate: Energy consumed per packet processed (Joules)
        """
        self.tx_rate = tx_rate
        self.rx_rate = rx_rate
        self.proc_rate = proc_rate
        
    def consume_tx(self, node, num_packets=1):
        node.consume_energy(self.tx_rate * num_packets)
        
    def consume_rx(self, node, num_packets=1):
        node.consume_energy(self.rx_rate * num_packets)
        
    def consume_proc(self, node, num_packets=1):
        node.consume_energy(self.proc_rate * num_packets)
