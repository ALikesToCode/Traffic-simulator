"""
Tests for agent models and population management.
"""
import pytest
import numpy as np
from traffic_sim.network.graph import TrafficNetwork
from traffic_sim.agents.driver import DriverAgent, DriverPreferences, RouteMemory
from traffic_sim.agents.population import DriverPopulation

def create_test_network():
    """Create a simple test network."""
    network = TrafficNetwork()
    
    # Create a simple network with parallel routes
    for i in range(1, 5):
        network.add_node(i)
    
    # Path 1: 1 -> 2 -> 3 -> 4 (shorter but with toll)
    network.add_edge(1, 2, capacity=2000, free_flow_time=10, toll=5.0)
    network.add_edge(2, 3, capacity=2000, free_flow_time=10, toll=5.0)
    network.add_edge(3, 4, capacity=2000, free_flow_time=10, toll=5.0)
    
    # Path 2: 1 -> 4 (longer but free)
    network.add_edge(1, 4, capacity=2000, free_flow_time=40, toll=0.0)
    
    return network

def test_driver_preferences():
    """Test driver preferences initialization and behavior."""
    prefs = DriverPreferences(
        value_of_time=2.0,
        reliability_weight=0.7,
        toll_sensitivity=1.5,
        max_detour_factor=1.3
    )
    
    assert prefs.value_of_time == 2.0
    assert prefs.reliability_weight == 0.7
    assert prefs.toll_sensitivity == 1.5
    assert prefs.max_detour_factor == 1.3

def test_route_memory():
    """Test route memory functionality."""
    memory = RouteMemory(memory_length=3)
    
    # Add some experiences
    path = (1, 2, 3)
    memory.add_experience(path, travel_time=10.0, cost=5.0)
    memory.add_experience(path, travel_time=12.0, cost=5.0)
    
    # Check statistics
    stats = memory.get_route_stats(path)
    assert stats['mean_time'] == 11.0
    assert stats['mean_cost'] == 5.0
    assert 0.0 <= stats['reliability'] <= 1.0
    
    # Test memory length limit
    for i in range(5):  # Add more than memory_length
        memory.add_experience(path, travel_time=10.0 + i, cost=5.0)
    
    assert len(memory.route_times[path]) == 3

def test_driver_route_choice():
    """Test driver route choice behavior."""
    network = create_test_network()
    
    # Create drivers with different preferences
    time_sensitive = DriverAgent(
        driver_id=1,
        origin=1,
        destination=4,
        preferences=DriverPreferences(value_of_time=2.0, toll_sensitivity=0.5)
    )
    
    cost_sensitive = DriverAgent(
        driver_id=2,
        origin=1,
        destination=4,
        preferences=DriverPreferences(value_of_time=0.5, toll_sensitivity=2.0)
    )
    
    # Test initial route choices
    time_sensitive_path = time_sensitive.choose_route(network)
    cost_sensitive_path = cost_sensitive.choose_route(network)
    
    # Time-sensitive driver should prefer shorter path despite toll
    assert 2 in time_sensitive_path  # Should use path through node 2
    
    # Cost-sensitive driver should prefer toll-free path
    assert time_sensitive_path != cost_sensitive_path

def test_driver_learning():
    """Test driver learning from experiences."""
    network = create_test_network()
    driver = DriverAgent(1, 1, 4)
    
    # Make some route choices and update experiences
    path = driver.choose_route(network)
    driver.update_experience(travel_time=30.0, cost=15.0)
    
    # Choose route again with experience
    new_path = driver.choose_route(network)
    
    # Path should exist
    assert new_path
    assert isinstance(new_path, list)
    assert len(new_path) > 1

def test_population_creation():
    """Test creation of driver population."""
    population = DriverPopulation()
    
    # Create a group of drivers
    driver_ids = population.create_driver_group(
        count=10,
        origin=1,
        destination=4,
        preference_distribution='normal',
        value_of_time=1.0
    )
    
    assert len(driver_ids) == 10
    assert len(population.drivers) == 10
    
    # Test that preferences vary
    vot_values = [population.drivers[id].preferences.value_of_time 
                  for id in driver_ids]
    assert len(set(vot_values)) > 1  # Should have some variation

def test_heterogeneous_population():
    """Test creation of heterogeneous population."""
    population = DriverPopulation()
    
    od_demands = {(1, 4): 100}  # 100 drivers from node 1 to 4
    
    # Create population with default driver types
    population.create_heterogeneous_population(od_demands)
    
    stats = population.get_population_stats()
    assert stats['total_drivers'] == 100
    
    # Check that we have variation in preferences
    assert stats['value_of_time']['std'] > 0
    assert stats['reliability_weight']['std'] > 0
    assert stats['toll_sensitivity']['std'] > 0

def test_population_route_updates():
    """Test route updates for entire population."""
    network = create_test_network()
    population = DriverPopulation()
    
    # Create some drivers
    population.create_driver_group(10, 1, 4)
    
    # Update routes
    flows = population.update_routes(network)
    
    # Check that flows exist and are reasonable
    assert len(flows) > 0
    assert sum(flows.values()) == 10  # Total flow should equal number of drivers
    
    # Update experiences
    population.update_experiences(network)
    
    # All drivers should have some experience recorded
    for driver in population.drivers.values():
        if driver.current_path:
            stats = driver.memory.get_route_stats(tuple(driver.current_path))
            assert stats['mean_time'] > 0 