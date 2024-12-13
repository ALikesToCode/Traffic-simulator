"""
Equilibrium solvers for traffic assignment problems.
"""
from typing import Dict, List, Tuple, Optional
import numpy as np
from ..network.graph import TrafficNetwork

class EquilibriumSolver:
    """Base class for traffic equilibrium solvers."""
    
    def __init__(self, network: TrafficNetwork, max_iterations: int = 100, convergence_threshold: float = 0.01):
        """Initialize the equilibrium solver.
        
        Args:
            network: TrafficNetwork instance
            max_iterations: Maximum number of iterations
            convergence_threshold: Convergence criterion threshold
        """
        self.network = network
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        
    def _compute_gap(self, old_flows: Dict[Tuple[int, int], float], 
                    new_flows: Dict[Tuple[int, int], float]) -> float:
        """Compute relative gap between two flow patterns.
        
        Args:
            old_flows: Previous iteration's edge flows
            new_flows: Current iteration's edge flows
            
        Returns:
            Relative gap measure
        """
        if not old_flows:
            return float('inf')
            
        total_diff = 0.0
        total_flow = 0.0
        
        for edge, flow in new_flows.items():
            diff = abs(flow - old_flows.get(edge, 0.0))
            total_diff += diff
            total_flow += flow
            
        return total_diff / (total_flow + 1e-10)  # Avoid division by zero

class MSASolver(EquilibriumSolver):
    """Method of Successive Averages (MSA) solver."""
    
    def solve(self, demand_matrix: Dict[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
        """Find user equilibrium flows using MSA.
        
        Args:
            demand_matrix: OD demand matrix {(origin, destination): demand}
            
        Returns:
            Dictionary of equilibrium flows {(from_node, to_node): flow}
        """
        # Initialize with all-or-nothing assignment
        current_flows = {}
        for (origin, destination), demand in demand_matrix.items():
            path = self.network.get_shortest_path(origin, destination)
            if path:
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    current_flows[(u, v)] = current_flows.get((u, v), 0.0) + demand
                    
        # Main MSA loop
        for iteration in range(self.max_iterations):
            # Store old flows
            old_flows = current_flows.copy()
            
            # Update edge travel times based on current flows
            for (u, v), flow in current_flows.items():
                self.network.update_edge_flow(u, v, flow)
                
            # Compute auxiliary flows (all-or-nothing assignment with updated times)
            auxiliary_flows = {}
            for (origin, destination), demand in demand_matrix.items():
                path = self.network.get_shortest_path(origin, destination, weight='free_flow_time')
                if path:
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        auxiliary_flows[(u, v)] = auxiliary_flows.get((u, v), 0.0) + demand
            
            # Update flows using MSA step size
            step_size = 1.0 / (iteration + 1)
            current_flows = {}
            for edge in set(old_flows.keys()) | set(auxiliary_flows.keys()):
                old_flow = old_flows.get(edge, 0.0)
                aux_flow = auxiliary_flows.get(edge, 0.0)
                current_flows[edge] = (1 - step_size) * old_flow + step_size * aux_flow
            
            # Check convergence
            gap = self._compute_gap(old_flows, current_flows)
            if gap < self.convergence_threshold:
                break
                
        return current_flows

class FrankWolfeSolver(EquilibriumSolver):
    """Frank-Wolfe algorithm for traffic assignment."""
    
    def solve(self, demand_matrix: Dict[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
        """Find user equilibrium flows using Frank-Wolfe algorithm.
        
        Args:
            demand_matrix: OD demand matrix {(origin, destination): demand}
            
        Returns:
            Dictionary of equilibrium flows {(from_node, to_node): flow}
        """
        # Initialize with empty flows
        current_flows = {(u, v): 0.0 for u, v in self.network.graph.edges()}
        
        # Main Frank-Wolfe loop
        for iteration in range(self.max_iterations):
            # Store old flows
            old_flows = current_flows.copy()
            
            # Update edge travel times
            for (u, v), flow in current_flows.items():
                self.network.update_edge_flow(u, v, flow)
            
            # Compute auxiliary flows (all-or-nothing assignment)
            auxiliary_flows = {}
            for (origin, destination), demand in demand_matrix.items():
                path = self.network.get_shortest_path(origin, destination)
                if path:
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i + 1]
                        auxiliary_flows[(u, v)] = auxiliary_flows.get((u, v), 0.0) + demand
            
            # Line search for optimal step size
            def objective(alpha: float) -> float:
                """Compute total system travel time for given step size."""
                total_cost = 0.0
                for (u, v) in self.network.graph.edges():
                    flow = (1 - alpha) * current_flows.get((u, v), 0.0) + alpha * auxiliary_flows.get((u, v), 0.0)
                    self.network.update_edge_flow(u, v, flow)
                    total_cost += flow * self.network.get_travel_time(u, v)
                return total_cost
            
            # Simple line search (could be improved with golden section search)
            best_alpha = 0.0
            best_cost = float('inf')
            for alpha in np.linspace(0, 1, 11):
                cost = objective(alpha)
                if cost < best_cost:
                    best_alpha = alpha
                    best_cost = cost
            
            # Update flows
            for edge in set(current_flows.keys()) | set(auxiliary_flows.keys()):
                old_flow = current_flows.get(edge, 0.0)
                aux_flow = auxiliary_flows.get(edge, 0.0)
                current_flows[edge] = (1 - best_alpha) * old_flow + best_alpha * aux_flow
            
            # Check convergence
            gap = self._compute_gap(old_flows, current_flows)
            if gap < self.convergence_threshold:
                break
                
        return current_flows 