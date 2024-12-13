"""
Core simulation engine for traffic network simulation.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from ..network.graph import TrafficNetwork

class SimulationEngine:
    """Manages the core simulation logic including time steps and flow computation."""
    
    def __init__(self, network: TrafficNetwork, time_step_size: float = 5.0):
        """Initialize the simulation engine.
        
        Args:
            network: TrafficNetwork instance
            time_step_size: Size of each time step in minutes
        """
        self.network = network
        self.time_step_size = time_step_size
        self.current_time = 0.0  # Current simulation time in minutes
        self.demand_matrix: Dict[Tuple[int, int], float] = {}  # OD demand matrix
        
    def set_od_demand(self, origin: int, destination: int, demand: float) -> None:
        """Set the demand between an origin-destination pair.
        
        Args:
            origin: Origin node ID
            destination: Destination node ID
            demand: Hourly demand (vehicles per hour)
        """
        self.demand_matrix[(origin, destination)] = demand
        
    def step(self) -> Dict:
        """Advance simulation by one time step.
        
        Returns:
            Dictionary containing simulation metrics for this time step
        """
        # Convert hourly demands to per-time-step demands
        step_scale = self.time_step_size / 60.0  # Convert minutes to hours
        
        # Reset flows for this time step
        for u, v in self.network.graph.edges():
            self.network.update_edge_flow(u, v, 0.0)
        
        # Compute and assign flows for each OD pair
        for (origin, destination), demand in self.demand_matrix.items():
            step_demand = demand * step_scale
            path = self.network.get_shortest_path(origin, destination)
            
            if path:
                # Add flow along the shortest path
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    current_flow = self.network.graph[u][v]['current_flow']
                    self.network.update_edge_flow(u, v, current_flow + step_demand)
        
        # Update simulation time
        self.current_time += self.time_step_size
        
        # Compute and return metrics
        return self._compute_metrics()
    
    def run_until(self, end_time: float) -> List[Dict]:
        """Run simulation until specified end time.
        
        Args:
            end_time: Time to run until (in minutes)
            
        Returns:
            List of metrics dictionaries for each time step
        """
        metrics_history = []
        while self.current_time < end_time:
            metrics = self.step()
            metrics_history.append(metrics)
        return metrics_history
    
    def _compute_metrics(self) -> Dict:
        """Compute simulation metrics for current time step.
        
        Returns:
            Dictionary containing current simulation metrics
        """
        total_travel_time = 0.0
        total_distance = 0.0
        
        for u, v, data in self.network.graph.edges(data=True):
            flow = data['current_flow']
            travel_time = self.network.get_travel_time(u, v)
            total_travel_time += flow * travel_time
            total_distance += flow * data.get('length', 1.0)  # Default length of 1 if not specified
            
        return {
            'time': self.current_time,
            'total_flow': sum(data['current_flow'] for _, _, data in self.network.graph.edges(data=True)),
            'total_travel_time': total_travel_time,
            'total_distance': total_distance,
            'average_speed': total_distance / total_travel_time if total_travel_time > 0 else float('inf')
        } 