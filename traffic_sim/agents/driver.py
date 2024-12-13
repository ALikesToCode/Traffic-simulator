"""
Driver agent module for traffic simulation.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from ..network.graph import TrafficNetwork

class DriverPreferences:
    """Class representing driver preferences and characteristics."""
    
    def __init__(self,
                 value_of_time: float = 1.0,
                 reliability_weight: float = 0.5,
                 toll_sensitivity: float = 1.0,
                 max_detour_factor: float = 1.5):
        """Initialize driver preferences.
        
        Args:
            value_of_time: How much the driver values time (cost/hour)
            reliability_weight: Weight given to travel time reliability [0-1]
            toll_sensitivity: Sensitivity to toll costs [0-inf]
            max_detour_factor: Maximum acceptable detour as factor of shortest path
        """
        self.value_of_time = value_of_time
        self.reliability_weight = reliability_weight
        self.toll_sensitivity = toll_sensitivity
        self.max_detour_factor = max_detour_factor

class RouteMemory:
    """Class for storing and updating route experience."""
    
    def __init__(self, memory_length: int = 5):
        """Initialize route memory.
        
        Args:
            memory_length: Number of past experiences to remember
        """
        self.memory_length = memory_length
        self.route_times: Dict[Tuple[int, ...], List[float]] = {}  # path -> list of travel times
        self.route_costs: Dict[Tuple[int, ...], List[float]] = {}  # path -> list of costs
        
    def add_experience(self, path: Tuple[int, ...], travel_time: float, cost: float):
        """Add a new experience for a route.
        
        Args:
            path: Tuple of node IDs representing the path
            travel_time: Experienced travel time
            cost: Total cost (including tolls)
        """
        if path not in self.route_times:
            self.route_times[path] = []
            self.route_costs[path] = []
            
        self.route_times[path].append(travel_time)
        self.route_costs[path].append(cost)
        
        # Keep only recent experiences
        if len(self.route_times[path]) > self.memory_length:
            self.route_times[path] = self.route_times[path][-self.memory_length:]
            self.route_costs[path] = self.route_costs[path][-self.memory_length:]
    
    def get_route_stats(self, path: Tuple[int, ...]) -> Dict[str, float]:
        """Get statistics for a route based on past experiences.
        
        Args:
            path: Tuple of node IDs representing the path
            
        Returns:
            Dictionary with route statistics
        """
        if path not in self.route_times or not self.route_times[path]:
            return {
                'mean_time': float('inf'),
                'time_variance': float('inf'),
                'mean_cost': float('inf'),
                'reliability': 0.0
            }
            
        times = self.route_times[path]
        costs = self.route_costs[path]
        
        return {
            'mean_time': np.mean(times),
            'time_variance': np.var(times) if len(times) > 1 else 0,
            'mean_cost': np.mean(costs),
            'reliability': 1.0 - (np.std(times) / np.mean(times)) if len(times) > 1 else 1.0
        }

class DriverAgent:
    """Class representing an individual driver agent."""
    
    def __init__(self,
                 driver_id: int,
                 origin: int,
                 destination: int,
                 preferences: Optional[DriverPreferences] = None,
                 memory_length: int = 5):
        """Initialize a driver agent.
        
        Args:
            driver_id: Unique identifier for the driver
            origin: Origin node ID
            destination: Destination node ID
            preferences: Driver preferences instance
            memory_length: Length of route memory
        """
        self.driver_id = driver_id
        self.origin = origin
        self.destination = destination
        self.preferences = preferences or DriverPreferences()
        self.memory = RouteMemory(memory_length)
        self.current_path: Optional[List[int]] = None
        
    def choose_route(self, network: TrafficNetwork, k_paths: int = 3) -> List[int]:
        """Choose a route based on preferences and past experiences.
        
        Args:
            network: TrafficNetwork instance
            k_paths: Number of alternative paths to consider
            
        Returns:
            List of node IDs representing chosen path
        """
        # Get k shortest paths
        paths = self._get_k_shortest_paths(network, k_paths)
        
        if not paths:
            return []
            
        # Compute utility for each path
        path_utilities = []
        min_time = float('inf')
        
        # Find minimum free-flow time for normalization
        for path in paths:
            path_time = sum(network.graph[path[i]][path[i+1]]['free_flow_time'] 
                          for i in range(len(path)-1))
            min_time = min(min_time, path_time)
        
        # Evaluate each path
        for path in paths:
            # Get historical performance
            stats = self.memory.get_route_stats(tuple(path))
            
            # Compute current conditions
            current_time = 0
            current_cost = 0
            for i in range(len(path)-1):
                u, v = path[i], path[i+1]
                current_time += network.get_travel_time(u, v)
                current_cost += network.graph[u][v].get('toll', 0.0)
            
            # Skip paths that exceed maximum detour factor
            if current_time > min_time * self.preferences.max_detour_factor:
                path_utilities.append(float('-inf'))
                continue
            
            # Compute utility components
            time_cost = current_time * self.preferences.value_of_time
            reliability = stats['reliability']
            toll_cost = current_cost * self.preferences.toll_sensitivity
            
            # Combined utility (negative because we want to minimize)
            utility = -(time_cost * (1 + (1 - reliability) * self.preferences.reliability_weight) + toll_cost)
            path_utilities.append(utility)
        
        # Choose path with highest utility
        best_path_idx = np.argmax(path_utilities)
        chosen_path = paths[best_path_idx]
        self.current_path = chosen_path
        
        return chosen_path
    
    def update_experience(self, travel_time: float, cost: float):
        """Update route memory with latest experience.
        
        Args:
            travel_time: Experienced travel time
            cost: Total trip cost
        """
        if self.current_path:
            self.memory.add_experience(tuple(self.current_path), travel_time, cost)
    
    def _get_k_shortest_paths(self, network: TrafficNetwork, k: int) -> List[List[int]]:
        """Get k shortest paths between origin and destination.
        
        Args:
            network: TrafficNetwork instance
            k: Number of paths to find
            
        Returns:
            List of paths, where each path is a list of node IDs
        """
        paths = []
        current_path = network.get_shortest_path(self.origin, self.destination)
        
        if not current_path:
            return paths
            
        paths.append(current_path)
        
        # Simple k-shortest paths implementation
        # In practice, you might want to use a more sophisticated algorithm
        for _ in range(k-1):
            # Try finding an alternative path by temporarily increasing costs
            # of edges in the previous path
            temp_costs = {}
            for i in range(len(current_path)-1):
                u, v = current_path[i], current_path[i+1]
                temp_costs[(u, v)] = network.graph[u][v]['free_flow_time']
                network.graph[u][v]['free_flow_time'] *= 2.0
            
            # Find alternative path
            alt_path = network.get_shortest_path(self.origin, self.destination)
            
            # Restore original costs
            for (u, v), cost in temp_costs.items():
                network.graph[u][v]['free_flow_time'] = cost
            
            if alt_path and alt_path not in paths:
                paths.append(alt_path)
            
            current_path = alt_path
        
        return paths 