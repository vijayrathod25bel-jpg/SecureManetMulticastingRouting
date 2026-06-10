class RouteValidator:
    @staticmethod
    def validate_path(graph, path, source, destination):
        """
        Validates whether a path is a continuous, loop-free, valid path in the topology graph.
        """
        if not path:
            return False
            
        # 1. Start and end checks
        if path[0] != source or path[-1] != destination:
            return False
            
        # 2. Check for loops
        if len(path) != len(set(path)):
            return False
            
        # 3. Check link continuity
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            if not graph.has_edge(u, v):
                return False
                
        return True

    @staticmethod
    def validate_multicast_tree(graph, paths, source, destinations):
        """
        Validates all paths in a multicast tree.
        """
        for dest in destinations:
            if dest not in paths:
                return False
            if not RouteValidator.validate_path(graph, paths[dest], source, dest):
                return False
        return True
