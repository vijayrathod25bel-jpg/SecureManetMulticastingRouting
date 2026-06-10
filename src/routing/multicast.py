import networkx as nx

class RouteDecoder:
    @staticmethod
    def decode_unicast_path(graph, priority_vector, source, destination):
        """
        Decodes a continuous priority vector into a valid loop-free path from source to destination.
        priority_vector: list or array of size N containing priority values for each node in [0, 1].
        """
        if source not in graph or destination not in graph:
            return []
            
        path = [source]
        current = source
        visited = {source}
        
        # Keep track of choices for backtracking
        # node -> list of (neighbor_id, priority) sorted by priority desc
        choices = {}
        
        while current != destination:
            neighbors = list(graph.neighbors(current))
            unvisited_neighbors = [nb for nb in neighbors if nb not in visited]
            
            if not unvisited_neighbors:
                # No unvisited neighbors - backtrack
                if len(path) <= 1:
                    # Backtracked to source and no paths available - routing failed
                    return []
                path.pop()
                current = path[-1]
                continue
                
            # Sort neighbors by priority in descending order
            neighbor_priorities = [(nb, priority_vector[nb]) for nb in unvisited_neighbors]
            neighbor_priorities.sort(key=lambda item: item[1], reverse=True)
            
            # Select neighbor with highest priority
            next_node = neighbor_priorities[0][0]
            path.append(next_node)
            visited.add(next_node)
            current = next_node
            
        return path

    @staticmethod
    def decode_multicast_tree(graph, priority_vector, source, destinations):
        """
        Decodes a priority vector into a multicast tree (a dict of paths from source to each destination).
        """
        paths = {}
        for dest in destinations:
            path = RouteDecoder.decode_unicast_path(graph, priority_vector, source, dest)
            if path:
                paths[dest] = path
            else:
                # If any path fails, we can fall back to the standard shortest path in NetworkX
                # to keep the simulation running and evaluate a fallback path
                try:
                    shortest_path = nx.shortest_path(graph, source=source, target=dest)
                    paths[dest] = shortest_path
                except Exception:
                    paths[dest] = [] # Truly unreachable or isolated
        return paths
