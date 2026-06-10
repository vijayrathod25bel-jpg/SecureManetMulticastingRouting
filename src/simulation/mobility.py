import numpy as np

class MobilityModel:
    def __init__(self, width=1000.0, height=1000.0):
        self.width = width
        self.height = height

class RandomWaypoint(MobilityModel):
    def __init__(self, width=1000.0, height=1000.0, max_speed=10.0, pause_time=2.0):
        super(RandomWaypoint, self).__init__(width, height)
        self.max_speed = max_speed
        self.pause_time = pause_time
        
        # Keep track of states for each node: target_pos, current_speed, remaining_pause
        self.targets = {}
        self.speeds = {}
        self.pauses = {}
        
    def init_node(self, node_id, pos):
        self.targets[node_id] = np.random.uniform([0, 0], [self.width, self.height])
        self.speeds[node_id] = np.random.uniform(1.0, self.max_speed)
        self.pauses[node_id] = 0.0
        
    def update(self, node_id, pos, dt=1.0):
        if node_id not in self.targets:
            self.init_node(node_id, pos)
            
        if self.pauses[node_id] > 0:
            self.pauses[node_id] -= dt
            return pos
            
        target = self.targets[node_id]
        speed = self.speeds[node_id]
        
        direction = target - pos
        distance = np.linalg.norm(direction)
        
        if distance < speed * dt:
            # Reached target, set pause
            new_pos = target.copy()
            self.pauses[node_id] = self.pause_time
            self.targets[node_id] = np.random.uniform([0, 0], [self.width, self.height])
            self.speeds[node_id] = np.random.uniform(1.0, self.max_speed)
        else:
            # Move towards target
            new_pos = pos + (direction / distance) * speed * dt
            
        return np.clip(new_pos, [0, 0], [self.width, self.height])

class GaussMarkov(MobilityModel):
    def __init__(self, width=1000.0, height=1000.0, max_speed=15.0, alpha=0.75):
        super(GaussMarkov, self).__init__(width, height)
        self.max_speed = max_speed
        self.alpha = alpha
        
        # State: velocity magnitude and direction angle (radians)
        self.velocities = {}
        self.angles = {}
        
    def init_node(self, node_id):
        self.velocities[node_id] = np.random.uniform(0.0, self.max_speed)
        self.angles[node_id] = np.random.uniform(0.0, 2 * np.pi)
        
    def update(self, node_id, pos, dt=1.0):
        if node_id not in self.velocities:
            self.init_node(node_id)
            
        # Standard Gauss-Markov updates
        v_prev = self.velocities[node_id]
        theta_prev = self.angles[node_id]
        
        mean_v = self.max_speed / 2.0
        mean_theta = np.pi  # Random orientation preference
        
        # Random perturbation
        rand_v = np.random.normal(0, 1.0)
        rand_theta = np.random.normal(0, 1.0)
        
        # Equations
        v_new = self.alpha * v_prev + (1 - self.alpha) * mean_v + np.sqrt(1 - self.alpha**2) * rand_v
        theta_new = self.alpha * theta_prev + (1 - self.alpha) * mean_theta + np.sqrt(1 - self.alpha**2) * rand_theta
        
        v_new = np.clip(v_new, 0.0, self.max_speed)
        
        self.velocities[node_id] = v_new
        self.angles[node_id] = theta_new
        
        # Calculate new position
        dx = v_new * np.cos(theta_new) * dt
        dy = v_new * np.sin(theta_new) * dt
        
        new_pos = pos + np.array([dx, dy], dtype=np.float32)
        
        # Boundary collision check - reflect angle if out of bounds
        x, y = new_pos
        if x < 0 or x > self.width:
            self.angles[node_id] = np.pi - self.angles[node_id]
        if y < 0 or y > self.height:
            self.angles[node_id] = -self.angles[node_id]
            
        new_pos = np.clip(new_pos, [0, 0], [self.width, self.height])
        return new_pos
