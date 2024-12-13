"""
Interactive visualization module with advanced analysis tools.
"""
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from typing import Dict, List, Tuple, Optional
from ..network.graph import TrafficNetwork

class InteractiveVisualizer:
    """Interactive visualization tools for traffic simulation."""
    
    def __init__(self, network: TrafficNetwork):
        """Initialize visualizer.
        
        Args:
            network: TrafficNetwork instance
        """
        self.network = network
        self.layout = None
        self._compute_layout()
    
    def _compute_layout(self):
        """Compute network layout for consistent visualization."""
        G = self.network.graph
        if any('pos' in G.nodes[n] for n in G.nodes()):
            self.layout = {n: G.nodes[n].get('pos', (0, 0)) for n in G.nodes()}
        else:
            self.layout = nx.spring_layout(G, k=1/np.sqrt(G.number_of_nodes()))
    
    def create_network_figure(self,
                            edge_color: str = 'congestion',
                            node_color: str = 'degree',
                            edge_width: str = 'flow',
                            show_labels: bool = True) -> go.Figure:
        """Create interactive network visualization.
        
        Args:
            edge_color: Metric for edge colors
            node_color: Metric for node colors
            edge_width: Metric for edge widths
            show_labels: Whether to show node labels
            
        Returns:
            Plotly figure object
        """
        # Create figure
        fig = go.Figure()
        
        # Add edges
        edge_x = []
        edge_y = []
        edge_colors = []
        edge_widths = []
        edge_texts = []
        
        for u, v, data in self.network.graph.edges(data=True):
            x0, y0 = self.layout[u]
            x1, y1 = self.layout[v]
            
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            # Compute edge properties
            if edge_color == 'congestion':
                color = data['current_flow'] / data['capacity']
            elif edge_color == 'flow':
                color = data['current_flow']
            else:
                color = data.get(edge_color, 0)
            edge_colors.extend([color, color, None])
            
            if edge_width == 'flow':
                width = np.sqrt(data['current_flow'] + 1)
            else:
                width = np.sqrt(data.get(edge_width, 1))
            edge_widths.extend([width, width, None])
            
            # Create hover text
            text = (
                f"Edge {u}->{v}<br>"
                f"Flow: {data['current_flow']:.2f}<br>"
                f"Capacity: {data['capacity']:.2f}<br>"
                f"Travel Time: {self.network.get_travel_time(u, v):.2f}"
            )
            edge_texts.extend([text, text, None])
        
        # Add edge trace
        fig.add_trace(go.Scatter(
            x=edge_x,
            y=edge_y,
            mode='lines',
            line=dict(
                color=edge_colors,
                width=edge_widths,
                colorscale='RdYlGn_r'
            ),
            hoverinfo='text',
            text=edge_texts,
            name='Edges'
        ))
        
        # Add nodes
        node_x = []
        node_y = []
        node_colors = []
        node_texts = []
        
        for node in self.network.graph.nodes():
            x, y = self.layout[node]
            node_x.append(x)
            node_y.append(y)
            
            # Compute node properties
            if node_color == 'degree':
                color = self.network.graph.degree(node)
            else:
                color = self.network.graph.nodes[node].get(node_color, 0)
            node_colors.append(color)
            
            # Create hover text
            text = f"Node {node}<br>Degree: {self.network.graph.degree(node)}"
            node_texts.append(text)
        
        # Add node trace
        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text' if show_labels else 'markers',
            marker=dict(
                size=10,
                color=node_colors,
                colorscale='Viridis',
                line=dict(width=2)
            ),
            text=[str(n) for n in self.network.graph.nodes()] if show_labels else None,
            hoverinfo='text',
            hovertext=node_texts,
            name='Nodes'
        ))
        
        # Update layout
        fig.update_layout(
            title=f'Network State (Edge: {edge_color}, Node: {node_color})',
            showlegend=True,
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
        
        return fig
    
    def create_analysis_dashboard(self, metrics_history: List[Dict]) -> go.Figure:
        """Create interactive analysis dashboard.
        
        Args:
            metrics_history: List of metrics dictionaries
            
        Returns:
            Plotly figure object
        """
        # Create subplots
        fig = make_subplots(
            rows=3,
            cols=2,
            subplot_titles=(
                'Network Flow Over Time',
                'Travel Time Distribution',
                'Speed vs. Density',
                'Flow vs. Density',
                'Edge Utilization',
                'System Performance'
            )
        )
        
        # Time series of flow
        fig.add_trace(
            go.Scatter(
                x=[m['time'] for m in metrics_history],
                y=[m['total_flow'] for m in metrics_history],
                name='Total Flow',
                mode='lines+markers'
            ),
            row=1, col=1
        )
        
        # Travel time distribution
        travel_times = []
        for u, v, data in self.network.graph.edges(data=True):
            if data['current_flow'] > 0:
                travel_times.append(self.network.get_travel_time(u, v))
        
        fig.add_trace(
            go.Histogram(
                x=travel_times,
                name='Travel Times',
                nbinsx=20
            ),
            row=1, col=2
        )
        
        # Speed vs. Density scatter
        densities = []
        speeds = []
        for u, v, data in self.network.graph.edges(data=True):
            if data['current_flow'] > 0:
                density = data['current_flow'] / data.get('length', 1.0)
                speed = data.get('length', 1.0) / self.network.get_travel_time(u, v)
                densities.append(density)
                speeds.append(speed)
        
        fig.add_trace(
            go.Scatter(
                x=densities,
                y=speeds,
                mode='markers',
                name='Speed-Density',
                marker=dict(
                    size=8,
                    color=speeds,
                    colorscale='Viridis',
                    showscale=True
                )
            ),
            row=2, col=1
        )
        
        # Flow vs. Density scatter
        fig.add_trace(
            go.Scatter(
                x=densities,
                y=[data['current_flow'] for _, _, data in self.network.graph.edges(data=True)],
                mode='markers',
                name='Flow-Density',
                marker=dict(
                    size=8,
                    color='red',
                    opacity=0.6
                )
            ),
            row=2, col=2
        )
        
        # Edge utilization
        utilizations = [
            data['current_flow'] / data['capacity']
            for _, _, data in self.network.graph.edges(data=True)
        ]
        
        fig.add_trace(
            go.Bar(
                x=[f"{u}->{v}" for u, v in self.network.graph.edges()],
                y=utilizations,
                name='Utilization',
                marker_color=utilizations,
                marker_colorscale='RdYlGn_r'
            ),
            row=3, col=1
        )
        
        # System performance metrics
        performance_metrics = {
            'Average Speed': np.mean([m['average_speed'] for m in metrics_history]),
            'Total Flow': np.mean([m['total_flow'] for m in metrics_history]),
            'Total Travel Time': np.mean([m['total_travel_time'] for m in metrics_history])
        }
        
        fig.add_trace(
            go.Bar(
                x=list(performance_metrics.keys()),
                y=list(performance_metrics.values()),
                name='Performance',
                marker_color='blue'
            ),
            row=3, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=1000,
            showlegend=True,
            title_text="Network Analysis Dashboard",
            hovermode='closest'
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Time", row=1, col=1)
        fig.update_xaxes(title_text="Travel Time", row=1, col=2)
        fig.update_xaxes(title_text="Density", row=2, col=1)
        fig.update_xaxes(title_text="Density", row=2, col=2)
        fig.update_xaxes(title_text="Edge", row=3, col=1)
        fig.update_xaxes(title_text="Metric", row=3, col=2)
        
        fig.update_yaxes(title_text="Flow", row=1, col=1)
        fig.update_yaxes(title_text="Count", row=1, col=2)
        fig.update_yaxes(title_text="Speed", row=2, col=1)
        fig.update_yaxes(title_text="Flow", row=2, col=2)
        fig.update_yaxes(title_text="Utilization", row=3, col=1)
        fig.update_yaxes(title_text="Value", row=3, col=2)
        
        return fig
    
    def create_path_analysis(self, 
                           origin: int,
                           destination: int,
                           k_paths: int = 5) -> go.Figure:
        """Create interactive path analysis visualization.
        
        Args:
            origin: Origin node ID
            destination: Destination node ID
            k_paths: Number of paths to analyze
            
        Returns:
            Plotly figure object
        """
        # Find k shortest paths
        paths = []
        current_path = self.network.get_shortest_path(origin, destination)
        
        if current_path:
            paths.append(current_path)
            
            # Find alternative paths
            for _ in range(k_paths - 1):
                # Temporarily increase costs of edges in the previous path
                temp_costs = {}
                for i in range(len(current_path) - 1):
                    u, v = current_path[i], current_path[i + 1]
                    temp_costs[(u, v)] = self.network.graph[u][v]['free_flow_time']
                    self.network.graph[u][v]['free_flow_time'] *= 2.0
                
                # Find alternative path
                alt_path = self.network.get_shortest_path(origin, destination)
                
                # Restore original costs
                for (u, v), cost in temp_costs.items():
                    self.network.graph[u][v]['free_flow_time'] = cost
                
                if alt_path and alt_path not in paths:
                    paths.append(alt_path)
                
                current_path = alt_path
        
        # Create figure with subplots
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                'Path Visualization',
                'Path Comparison',
                'Travel Time Breakdown',
                'Reliability Analysis'
            )
        )
        
        # Path visualization
        fig.add_trace(
            self.create_network_figure().data[0],  # Add edge trace
            row=1, col=1
        )
        
        # Add paths with different colors
        colors = px.colors.qualitative.Set3
        for i, path in enumerate(paths):
            path_x = []
            path_y = []
            for node in path:
                x, y = self.layout[node]
                path_x.append(x)
                path_y.append(y)
            
            fig.add_trace(
                go.Scatter(
                    x=path_x,
                    y=path_y,
                    mode='lines',
                    name=f'Path {i+1}',
                    line=dict(
                        color=colors[i % len(colors)],
                        width=3
                    )
                ),
                row=1, col=1
            )
        
        # Path comparison
        path_metrics = []
        for path in paths:
            total_time = 0
            total_dist = 0
            total_cost = 0
            reliability = 1.0
            
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                time = self.network.get_travel_time(u, v)
                dist = self.network.graph[u][v].get('length', 1.0)
                cost = self.network.graph[u][v].get('toll', 0.0)
                util = self.network.graph[u][v]['current_flow'] / self.network.graph[u][v]['capacity']
                
                total_time += time
                total_dist += dist
                total_cost += cost
                reliability *= (1 - util)  # Simple reliability model
            
            path_metrics.append({
                'path': f'Path {len(path_metrics)+1}',
                'time': total_time,
                'distance': total_dist,
                'cost': total_cost,
                'reliability': reliability
            })
        
        # Add comparison bar charts
        for metric in ['time', 'distance', 'cost', 'reliability']:
            fig.add_trace(
                go.Bar(
                    x=[m['path'] for m in path_metrics],
                    y=[m[metric] for m in path_metrics],
                    name=metric.capitalize()
                ),
                row=1, col=2
            )
        
        # Travel time breakdown
        for i, path in enumerate(paths):
            segment_times = []
            segment_labels = []
            
            for j in range(len(path) - 1):
                u, v = path[j], path[j + 1]
                time = self.network.get_travel_time(u, v)
                segment_times.append(time)
                segment_labels.append(f'{u}->{v}')
            
            fig.add_trace(
                go.Bar(
                    x=segment_labels,
                    y=segment_times,
                    name=f'Path {i+1}'
                ),
                row=2, col=1
            )
        
        # Reliability analysis
        time_ranges = []
        for path in paths:
            min_time = 0
            max_time = 0
            mean_time = 0
            
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                free_time = self.network.graph[u][v]['free_flow_time']
                current_time = self.network.get_travel_time(u, v)
                
                min_time += free_time
                max_time += current_time * 1.5  # Assume 50% worse than current
                mean_time += current_time
            
            time_ranges.append({
                'path': f'Path {len(time_ranges)+1}',
                'min': min_time,
                'mean': mean_time,
                'max': max_time
            })
        
        for i, tr in enumerate(time_ranges):
            fig.add_trace(
                go.Box(
                    x=[tr['path']],
                    y=[tr['min'], tr['mean'], tr['max']],
                    name=f'Path {i+1}'
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=1000,
            showlegend=True,
            title_text=f"Path Analysis ({origin}->{destination})",
            hovermode='closest'
        )
        
        return fig 