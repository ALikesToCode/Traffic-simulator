"""
Policy optimization module for traffic management.
"""
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np
from scipy.optimize import minimize
from ..network.graph import TrafficNetwork
from ..core.simulation import SimulationEngine

class TollOptimizer:
    """Optimizer for dynamic toll pricing policies."""
    
    def __init__(self, network: TrafficNetwork, simulation: SimulationEngine):
        """Initialize toll optimizer.
        
        Args:
            network: TrafficNetwork instance
            simulation: SimulationEngine instance
        """
        self.network = network
        self.simulation = simulation
        self.current_tolls: Dict[Tuple[int, int], float] = {}
        
    def optimize_tolls(self,
                      target_edges: List[Tuple[int, int]],
                      objective: str = 'system_time',
                      constraints: Optional[Dict] = None) -> Dict[Tuple[int, int], float]:
        """Optimize toll values for target edges.
        
        Args:
            target_edges: List of edges to optimize tolls for
            objective: Optimization objective ('system_time', 'revenue', 'throughput')
            constraints: Optional constraints on toll values
            
        Returns:
            Dictionary mapping edges to optimal toll values
        """
        # Initialize toll values
        x0 = [self.current_tolls.get(edge, 0.0) for edge in target_edges]
        
        # Set bounds for toll values
        bounds = [(0, 50.0) for _ in target_edges]  # Tolls between 0 and 50
        
        # Define objective function
        def objective_function(x):
            # Set tolls
            for edge, toll in zip(target_edges, x):
                self.network.graph[edge[0]][edge[1]]['toll'] = toll
            
            # Run simulation
            metrics = self.simulation.run_until(60.0)  # Run for 1 hour
            
            if objective == 'system_time':
                return sum(m['total_travel_time'] for m in metrics)
            elif objective == 'revenue':
                return -sum(toll * self.network.graph[u][v]['current_flow'] 
                          for (u, v), toll in zip(target_edges, x))
            else:  # throughput
                return -sum(m['total_flow'] for m in metrics)
        
        # Optimize
        result = minimize(
            objective_function,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=self._create_constraints(constraints)
        )
        
        # Update and return optimal tolls
        optimal_tolls = {}
        for edge, toll in zip(target_edges, result.x):
            optimal_tolls[edge] = toll
            self.current_tolls[edge] = toll
            
        return optimal_tolls
    
    def _create_constraints(self, constraints: Optional[Dict]) -> List[Dict]:
        """Create optimization constraints.
        
        Args:
            constraints: Dictionary of constraint specifications
            
        Returns:
            List of constraint dictionaries for scipy.optimize
        """
        if not constraints:
            return []
            
        constraint_list = []
        
        if 'max_total_toll' in constraints:
            constraint_list.append({
                'type': 'ineq',
                'fun': lambda x: constraints['max_total_toll'] - sum(x)
            })
            
        if 'min_throughput' in constraints:
            def throughput_constraint(x):
                # Set tolls
                for edge, toll in zip(self.current_tolls.keys(), x):
                    self.network.graph[edge[0]][edge[1]]['toll'] = toll
                
                # Run simulation
                metrics = self.simulation.run_until(60.0)
                total_flow = sum(m['total_flow'] for m in metrics)
                
                return total_flow - constraints['min_throughput']
            
            constraint_list.append({
                'type': 'ineq',
                'fun': throughput_constraint
            })
            
        return constraint_list

class SignalOptimizer:
    """Optimizer for traffic signal timing plans."""
    
    def __init__(self, network: TrafficNetwork, simulation: SimulationEngine):
        """Initialize signal optimizer.
        
        Args:
            network: TrafficNetwork instance
            simulation: SimulationEngine instance
        """
        self.network = network
        self.simulation = simulation
        self.current_timings: Dict[int, Dict[str, float]] = {}
    
    def optimize_signals(self,
                        intersections: List[int],
                        period_length: float = 120.0,
                        min_green: float = 20.0) -> Dict[int, Dict[str, float]]:
        """Optimize signal timings for target intersections.
        
        Args:
            intersections: List of intersection node IDs
            period_length: Cycle length in seconds
            min_green: Minimum green time per phase
            
        Returns:
            Dictionary mapping intersections to timing plans
        """
        optimal_timings = {}
        
        for node in intersections:
            incoming = list(self.network.graph.predecessors(node))
            if len(incoming) <= 1:
                continue
                
            # Optimize split of green time between incoming approaches
            def objective_function(x):
                # Set green times
                green_times = {in_edge: gt for in_edge, gt in zip(incoming, x)}
                self.network.graph.nodes[node]['signal_timings'] = green_times
                
                # Run simulation
                metrics = self.simulation.run_until(60.0)
                return sum(m['total_travel_time'] for m in metrics)
            
            # Initialize with equal splits
            n_approaches = len(incoming)
            x0 = [period_length / n_approaches] * n_approaches
            
            # Constraints
            constraints = [
                {'type': 'eq', 'fun': lambda x: sum(x) - period_length},  # Sum to cycle length
                {'type': 'ineq', 'fun': lambda x: x - min_green}  # Minimum green times
            ]
            
            # Optimize
            result = minimize(
                objective_function,
                x0,
                method='SLSQP',
                constraints=constraints,
                bounds=[(min_green, period_length)] * n_approaches
            )
            
            # Store optimal timings
            optimal_timings[node] = {
                'cycle_length': period_length,
                'green_times': {in_edge: gt for in_edge, gt in zip(incoming, result.x)}
            }
            
        return optimal_timings
    
    def evaluate_timing_plan(self, timing_plan: Dict[int, Dict[str, float]]) -> Dict:
        """Evaluate a signal timing plan.
        
        Args:
            timing_plan: Signal timing plan to evaluate
            
        Returns:
            Dictionary of performance metrics
        """
        # Apply timing plan
        for node, timings in timing_plan.items():
            self.network.graph.nodes[node]['signal_timings'] = timings['green_times']
        
        # Run simulation
        metrics = self.simulation.run_until(60.0)
        
        # Compute performance metrics
        return {
            'total_delay': sum(m['total_travel_time'] for m in metrics),
            'average_speed': np.mean([m['average_speed'] for m in metrics]),
            'throughput': sum(m['total_flow'] for m in metrics)
        } 