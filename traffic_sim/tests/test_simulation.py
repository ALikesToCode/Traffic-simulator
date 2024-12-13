"""
Tests for simulation engine and equilibrium solvers.
"""
import pytest
import numpy as np
from traffic_sim.network.graph import TrafficNetwork
from traffic_sim.core.simulation import SimulationEngine
from traffic_sim.core.equilibrium import MSASolver, FrankWolfeSolver

def create_test_network():
    """Create a simple test network."""
    network = TrafficNetwork()
    
    # Create a simple network with parallel routes
    for i in range(1, 5):
        network.add_node(i)
    
    # Add two parallel paths from 1 to 4
    # Path 1: 1 -> 2 -> 3 -> 4
    network.add_edge(1, 2, capacity=2000, free_flow_time=10)
    network.add_edge(2, 3, capacity=2000, free_flow_time=10)
    network.add_edge(3, 4, capacity=2000, free_flow_time=10)
    
    # Path 2: 1 -> 4 (direct but longer)
    network.add_edge(1, 4, capacity=2000, free_flow_time=40)
    
    return network

def test_simulation_step():
    """Test basic simulation stepping."""
    network = create_test_network()
    sim = SimulationEngine(network, time_step_size=5.0)
    
    # Set some demand
    sim.set_od_demand(1, 4, 1000)  # 1000 vehicles per hour
    
    # Run one step
    metrics = sim.step()
    
    assert sim.current_time == 5.0
    assert metrics['total_flow'] > 0
    assert metrics['total_travel_time'] > 0
    assert metrics['total_distance'] > 0

def test_simulation_run():
    """Test running simulation for multiple time steps."""
    network = create_test_network()
    sim = SimulationEngine(network, time_step_size=5.0)
    
    # Set some demand
    sim.set_od_demand(1, 4, 1000)
    
    # Run for 1 hour
    metrics_history = sim.run_until(60.0)
    
    assert len(metrics_history) == 12  # 12 5-minute intervals
    assert sim.current_time == 60.0
    
    # Check that metrics are reasonable
    for metrics in metrics_history:
        assert metrics['total_flow'] >= 0
        assert metrics['total_travel_time'] >= 0
        assert metrics['average_speed'] > 0

def test_msa_equilibrium():
    """Test MSA equilibrium solver."""
    network = create_test_network()
    solver = MSASolver(network)
    
    # Create demand
    demand_matrix = {(1, 4): 2000}  # 2000 vehicles per hour
    
    # Solve for equilibrium
    flows = solver.solve(demand_matrix)
    
    # Check that flows exist
    assert len(flows) > 0
    
    # Check that flows are distributed across paths
    # In equilibrium, some flow should use both paths
    path1_flow = sum(flows.get((u, v), 0) for u, v in [(1, 2), (2, 3), (3, 4)])
    path2_flow = flows.get((1, 4), 0)
    
    assert path1_flow > 0
    assert path2_flow > 0

def test_frankwolfe_equilibrium():
    """Test Frank-Wolfe equilibrium solver."""
    network = create_test_network()
    solver = FrankWolfeSolver(network)
    
    # Create demand
    demand_matrix = {(1, 4): 2000}
    
    # Solve for equilibrium
    flows = solver.solve(demand_matrix)
    
    # Basic checks
    assert len(flows) > 0
    
    # Check flow conservation
    total_outflow = sum(flow for (u, _), flow in flows.items() if u == 1)
    assert abs(total_outflow - 2000) < 1e-6  # Should match demand within numerical tolerance
    
    # Check that both paths are used
    path1_flow = sum(flows.get((u, v), 0) for u, v in [(1, 2), (2, 3), (3, 4)])
    path2_flow = flows.get((1, 4), 0)
    
    assert path1_flow > 0
    assert path2_flow > 0

def test_equilibrium_convergence():
    """Test that equilibrium solutions converge with different solvers."""
    network = create_test_network()
    msa_solver = MSASolver(network)
    fw_solver = FrankWolfeSolver(network)
    
    demand_matrix = {(1, 4): 2000}
    
    # Get solutions from both solvers
    msa_flows = msa_solver.solve(demand_matrix)
    fw_flows = fw_solver.solve(demand_matrix)
    
    # Compare solutions (they should be similar but not necessarily identical)
    for edge in set(msa_flows.keys()) | set(fw_flows.keys()):
        msa_flow = msa_flows.get(edge, 0)
        fw_flow = fw_flows.get(edge, 0)
        
        # Check that flows are within 10% of each other
        if max(msa_flow, fw_flow) > 0:
            relative_diff = abs(msa_flow - fw_flow) / max(msa_flow, fw_flow)
            assert relative_diff < 0.1 