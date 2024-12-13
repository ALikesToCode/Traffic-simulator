"""
Population management module for traffic simulation.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from .driver import DriverAgent, DriverPreferences
from ..network.graph import TrafficNetwork

class DriverPopulation:
    """Manages a population of driver agents with different characteristics."""
    
    def __init__(self):
        """Initialize an empty driver population."""
        self.drivers: Dict[int, DriverAgent] = {}
        self.next_id = 0
    
    def create_driver_group(self,
                          count: int,
                          origin: int,
                          destination: int,
                          preference_distribution: str = 'normal',
                          **kwargs) -> List[int]:
        """Create a group of drivers with similar characteristics but varying preferences.
        
        Args:
            count: Number of drivers to create
            origin: Origin node ID
            destination: Destination node ID
            preference_distribution: Type of distribution for preferences
            **kwargs: Base values for preferences
            
        Returns:
            List of created driver IDs
        """
        driver_ids = []
        
        # Set default preference parameters
        base_params = {
            'value_of_time': kwargs.get('value_of_time', 1.0),
            'reliability_weight': kwargs.get('reliability_weight', 0.5),
            'toll_sensitivity': kwargs.get('toll_sensitivity', 1.0),
            'max_detour_factor': kwargs.get('max_detour_factor', 1.5)
        }
        
        # Create drivers with varying preferences
        for _ in range(count):
            if preference_distribution == 'normal':
                # Add random variations to preferences
                preferences = DriverPreferences(
                    value_of_time=max(0.1, np.random.normal(base_params['value_of_time'], 0.2)),
                    reliability_weight=np.clip(np.random.normal(base_params['reliability_weight'], 0.1), 0, 1),
                    toll_sensitivity=max(0, np.random.normal(base_params['toll_sensitivity'], 0.2)),
                    max_detour_factor=max(1.0, np.random.normal(base_params['max_detour_factor'], 0.1))
                )
            else:
                # Use base preferences without variation
                preferences = DriverPreferences(**base_params)
            
            driver = DriverAgent(self.next_id, origin, destination, preferences)
            self.drivers[self.next_id] = driver
            driver_ids.append(self.next_id)
            self.next_id += 1
        
        return driver_ids
    
    def create_heterogeneous_population(self,
                                      od_demands: Dict[Tuple[int, int], int],
                                      driver_types: List[Dict] = None) -> None:
        """Create a heterogeneous population with different driver types.
        
        Args:
            od_demands: Dictionary mapping (origin, destination) to number of drivers
            driver_types: List of dictionaries defining driver types and their proportions
        """
        if driver_types is None:
            driver_types = [
                {
                    'name': 'standard',
                    'proportion': 0.6,
                    'preferences': {
                        'value_of_time': 1.0,
                        'reliability_weight': 0.5,
                        'toll_sensitivity': 1.0,
                        'max_detour_factor': 1.5
                    }
                },
                {
                    'name': 'premium',
                    'proportion': 0.2,
                    'preferences': {
                        'value_of_time': 2.0,
                        'reliability_weight': 0.8,
                        'toll_sensitivity': 0.5,
                        'max_detour_factor': 1.3
                    }
                },
                {
                    'name': 'economy',
                    'proportion': 0.2,
                    'preferences': {
                        'value_of_time': 0.5,
                        'reliability_weight': 0.3,
                        'toll_sensitivity': 2.0,
                        'max_detour_factor': 1.8
                    }
                }
            ]
        
        # Normalize proportions
        total_proportion = sum(dt['proportion'] for dt in driver_types)
        for dt in driver_types:
            dt['proportion'] /= total_proportion
        
        # Create drivers for each OD pair
        for (origin, destination), count in od_demands.items():
            remaining = count
            
            # Create drivers of each type
            for dt in driver_types[:-1]:  # All but last type
                type_count = int(count * dt['proportion'])
                self.create_driver_group(
                    type_count,
                    origin,
                    destination,
                    preference_distribution='normal',
                    **dt['preferences']
                )
                remaining -= type_count
            
            # Create remaining drivers of last type
            if remaining > 0:
                self.create_driver_group(
                    remaining,
                    origin,
                    destination,
                    preference_distribution='normal',
                    **driver_types[-1]['preferences']
                )
    
    def update_routes(self, network: TrafficNetwork, k_paths: int = 3) -> Dict[Tuple[int, int], float]:
        """Update routes for all drivers and return resulting flows.
        
        Args:
            network: TrafficNetwork instance
            k_paths: Number of alternative paths to consider
            
        Returns:
            Dictionary mapping edge pairs to total flow
        """
        flows: Dict[Tuple[int, int], float] = {}
        
        # Have each driver choose their route
        for driver in self.drivers.values():
            path = driver.choose_route(network, k_paths)
            
            if path:
                # Add to edge flows
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    flows[(u, v)] = flows.get((u, v), 0) + 1
        
        return flows
    
    def update_experiences(self, network: TrafficNetwork):
        """Update experiences for all drivers based on current network state.
        
        Args:
            network: TrafficNetwork instance
        """
        for driver in self.drivers.values():
            if driver.current_path:
                # Calculate actual travel time and cost
                total_time = 0
                total_cost = 0
                
                for i in range(len(driver.current_path) - 1):
                    u, v = driver.current_path[i], driver.current_path[i + 1]
                    total_time += network.get_travel_time(u, v)
                    total_cost += network.graph[u][v].get('toll', 0.0)
                
                driver.update_experience(total_time, total_cost)
    
    def get_population_stats(self) -> Dict:
        """Get statistics about the driver population.
        
        Returns:
            Dictionary containing population statistics
        """
        vot_values = [d.preferences.value_of_time for d in self.drivers.values()]
        reliability_values = [d.preferences.reliability_weight for d in self.drivers.values()]
        toll_values = [d.preferences.toll_sensitivity for d in self.drivers.values()]
        
        return {
            'total_drivers': len(self.drivers),
            'value_of_time': {
                'mean': np.mean(vot_values),
                'std': np.std(vot_values),
                'min': min(vot_values),
                'max': max(vot_values)
            },
            'reliability_weight': {
                'mean': np.mean(reliability_values),
                'std': np.std(reliability_values),
                'min': min(reliability_values),
                'max': max(reliability_values)
            },
            'toll_sensitivity': {
                'mean': np.mean(toll_values),
                'std': np.std(toll_values),
                'min': min(toll_values),
                'max': max(toll_values)
            }
        } 