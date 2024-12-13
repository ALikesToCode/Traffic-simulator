"""
Visualization module for traffic network and simulation results.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from ..network.graph import TrafficNetwork
from ..core.simulation import SimulationEngine

class NetworkVisualizer:
    """Visualizer for traffic network state and metrics."""
    
    def __init__(self, network: TrafficNetwork, figsize: Tuple[int, int] = (12, 8)):
        """Initialize network visualizer.
        
        Args:
            network: TrafficNetwork instance
            figsize: Figure size for plots
        """
        self.network = network
        self.figsize = figsize
        self.pos = None  # Node positions for consistent layout
        
    def plot_network(self,
                    edge_color: str = 'congestion',
                    node_color: str = 'degree',
                    with_labels: bool = True,
                    ax: Optional[plt.Axes] = None) -> plt.Axes:
        """Plot the network with various coloring schemes.
        
        Args:
            edge_color: What to base edge colors on ('congestion', 'flow', 'toll')
            node_color: What to base node colors on ('degree', 'centrality')
            with_labels: Whether to show node labels
            ax: Optional axes to plot on
            
        Returns:
            matplotlib Axes object
        """
        if ax is None:
            _, ax = plt.subplots(figsize=self.figsize)
        
        # Compute node positions if not already computed
        if self.pos is None:
            self.pos = nx.spring_layout(self.network.graph)
        
        # Prepare edge colors
        if edge_color == 'congestion':
            edge_colors = [
                self.network.graph[u][v]['current_flow'] / 
                self.network.graph[u][v]['capacity']
                for u, v in self.network.graph.edges()
            ]
        elif edge_color == 'flow':
            edge_colors = [
                self.network.graph[u][v]['current_flow']
                for u, v in self.network.graph.edges()
            ]
        else:  # toll
            edge_colors = [
                self.network.graph[u][v].get('toll', 0.0)
                for u, v in self.network.graph.edges()
            ]
        
        # Prepare node colors
        if node_color == 'degree':
            node_colors = [self.network.graph.degree(n) for n in self.network.graph.nodes()]
        else:  # centrality
            centrality = nx.betweenness_centrality(self.network.graph)
            node_colors = [centrality[n] for n in self.network.graph.nodes()]
        
        # Draw the network
        nx.draw_networkx_edges(
            self.network.graph,
            self.pos,
            edge_color=edge_colors,
            edge_cmap=plt.cm.RdYlGn_r,
            width=2,
            ax=ax
        )
        
        nx.draw_networkx_nodes(
            self.network.graph,
            self.pos,
            node_color=node_colors,
            node_size=500,
            cmap=plt.cm.viridis,
            ax=ax
        )
        
        if with_labels:
            nx.draw_networkx_labels(
                self.network.graph,
                self.pos,
                ax=ax
            )
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn_r)
        sm.set_array(edge_colors)
        plt.colorbar(sm, ax=ax, label=edge_color.capitalize())
        
        ax.set_title(f'Traffic Network State - Color by {edge_color}')
        ax.axis('off')
        
        return ax
    
    def plot_metrics(self,
                    metrics: List[Dict],
                    metrics_to_plot: Optional[List[str]] = None) -> plt.Figure:
        """Plot simulation metrics over time.
        
        Args:
            metrics: List of metric dictionaries from simulation
            metrics_to_plot: Optional list of specific metrics to plot
            
        Returns:
            matplotlib Figure object
        """
        if metrics_to_plot is None:
            metrics_to_plot = ['total_flow', 'total_travel_time', 'average_speed']
        
        fig, axes = plt.subplots(len(metrics_to_plot), 1, figsize=self.figsize)
        if len(metrics_to_plot) == 1:
            axes = [axes]
        
        time_points = [m['time'] for m in metrics]
        
        for ax, metric in zip(axes, metrics_to_plot):
            values = [m[metric] for m in metrics]
            ax.plot(time_points, values, '-o')
            ax.set_xlabel('Time (minutes)')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.grid(True)
        
        plt.tight_layout()
        return fig
    
    def plot_path_flows(self, 
                       od_pair: Tuple[int, int],
                       path_flows: Dict[Tuple[int, ...], float]) -> plt.Figure:
        """Visualize flow distribution across different paths.
        
        Args:
            od_pair: (origin, destination) pair
            path_flows: Dictionary mapping paths to their flows
            
        Returns:
            matplotlib Figure object
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize)
        
        # Plot network with highlighted paths
        self.plot_network(with_labels=True, ax=ax1)
        
        # Highlight each path with different colors
        colors = plt.cm.tab10(np.linspace(0, 1, len(path_flows)))
        
        for path, color in zip(path_flows.keys(), colors):
            path_edges = list(zip(path[:-1], path[1:]))
            nx.draw_networkx_edges(
                self.network.graph,
                self.pos,
                edgelist=path_edges,
                edge_color=[color],
                width=3,
                ax=ax1
            )
        
        # Plot flow distribution
        paths = list(path_flows.keys())
        flows = [path_flows[p] for p in paths]
        
        ax2.bar(range(len(flows)), flows, color=colors)
        ax2.set_xlabel('Path Index')
        ax2.set_ylabel('Flow')
        ax2.set_title(f'Flow Distribution for OD Pair {od_pair}')
        ax2.grid(True)
        
        plt.tight_layout()
        return fig
    
    def create_animation_frame(self,
                             frame_data: Dict,
                             fig: Optional[plt.Figure] = None,
                             ax: Optional[plt.Axes] = None) -> Tuple[plt.Figure, plt.Axes]:
        """Create a single frame for network state animation.
        
        Args:
            frame_data: Network state data for this frame
            fig: Optional figure to update
            ax: Optional axes to update
            
        Returns:
            Tuple of (figure, axes)
        """
        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
            
        ax.clear()
        
        # Update network state with frame data
        for (u, v), flow in frame_data['flows'].items():
            self.network.update_edge_flow(u, v, flow)
        
        # Plot updated network
        self.plot_network(ax=ax)
        
        # Add timestamp
        ax.set_title(f'Time: {frame_data["time"]:.1f} minutes')
        
        return fig, ax
    
    def save_animation(self,
                      simulation: SimulationEngine,
                      duration: float,
                      output_file: str,
                      fps: int = 10):
        """Create and save an animation of the simulation.
        
        Args:
            simulation: SimulationEngine instance
            duration: Duration to simulate in minutes
            output_file: Path to save animation file
            fps: Frames per second
        """
        try:
            import matplotlib.animation as animation
        except ImportError:
            print("matplotlib animation support not available")
            return
            
        # Run simulation and collect frame data
        metrics = simulation.run_until(duration)
        frame_data = []
        
        for m in metrics:
            flows = {(u, v): data['current_flow'] 
                    for (u, v, data) in self.network.graph.edges(data=True)}
            frame_data.append({
                'time': m['time'],
                'flows': flows
            })
        
        # Create animation
        fig, ax = plt.subplots(figsize=self.figsize)
        
        def update(frame):
            self.create_animation_frame(frame, fig, ax)
            return ax,
        
        anim = animation.FuncAnimation(
            fig,
            update,
            frames=frame_data,
            interval=1000/fps,
            blit=True
        )
        
        # Save animation
        anim.save(output_file, writer='pillow', fps=fps) 