"""
Advanced visualization module with 3D rendering and interactive analysis.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Tuple, Optional
from ..network.graph import TrafficNetwork

class AdvancedVisualizer:
    """Advanced visualization tools for traffic simulation."""
    
    def __init__(self, network: TrafficNetwork):
        """Initialize visualizer.
        
        Args:
            network: TrafficNetwork instance
        """
        self.network = network
        
    def create_3d_visualization(self,
                              height_metric: str = 'flow',
                              color_metric: str = 'congestion') -> go.Figure:
        """Create 3D visualization of network state.
        
        Args:
            height_metric: Metric to use for edge height
            color_metric: Metric to use for edge color
            
        Returns:
            Plotly figure object
        """
        # Extract node positions
        node_x = []
        node_y = []
        node_z = []
        
        for node in self.network.graph.nodes():
            pos = self.network.graph.nodes[node].get('pos', (0, 0))
            node_x.append(pos[0])
            node_y.append(pos[1])
            node_z.append(0)  # Base height
        
        # Create edges
        edge_x = []
        edge_y = []
        edge_z = []
        edge_colors = []
        
        for u, v, data in self.network.graph.edges(data=True):
            # Get node positions
            pos_u = self.network.graph.nodes[u].get('pos', (0, 0))
            pos_v = self.network.graph.nodes[v].get('pos', (0, 0))
            
            # Get height and color values
            if height_metric == 'flow':
                height = data['current_flow'] / data['capacity']
            else:
                height = data.get(height_metric, 0)
                
            if color_metric == 'congestion':
                color = data['current_flow'] / data['capacity']
            else:
                color = data.get(color_metric, 0)
            
            # Add edge coordinates
            edge_x.extend([pos_u[0], pos_v[0], None])
            edge_y.extend([pos_u[1], pos_v[1], None])
            edge_z.extend([height, height, None])
            edge_colors.extend([color, color, None])
        
        # Create figure
        fig = go.Figure()
        
        # Add edges
        fig.add_trace(go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            mode='lines',
            line=dict(
                color=edge_colors,
                colorscale='RdYlGn_r',
                width=2
            ),
            hoverinfo='text',
            text=[f'{c:.2f}' if c is not None else '' for c in edge_colors]
        ))
        
        # Add nodes
        fig.add_trace(go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode='markers',
            marker=dict(
                size=5,
                color='black'
            ),
            hoverinfo='text',
            text=[f'Node {n}' for n in self.network.graph.nodes()]
        ))
        
        # Update layout
        fig.update_layout(
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title=height_metric.capitalize(),
                camera=dict(
                    up=dict(x=0, y=0, z=1),
                    center=dict(x=0, y=0, z=0),
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            title=f'3D Network Visualization ({height_metric} vs {color_metric})'
        )
        
        return fig
    
    def create_heatmap(self, metric: str = 'flow') -> go.Figure:
        """Create heatmap visualization of network state.
        
        Args:
            metric: Metric to visualize
            
        Returns:
            Plotly figure object
        """
        # Create grid
        x_coords = [self.network.graph.nodes[n].get('pos', (0, 0))[0] 
                   for n in self.network.graph.nodes()]
        y_coords = [self.network.graph.nodes[n].get('pos', (0, 0))[1] 
                   for n in self.network.graph.nodes()]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        resolution = 50
        x_grid = np.linspace(x_min, x_max, resolution)
        y_grid = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x_grid, y_grid)
        Z = np.zeros_like(X)
        
        # Compute values for each grid point
        for i in range(resolution):
            for j in range(resolution):
                x, y = X[i,j], Y[i,j]
                
                # Find nearby edges and compute weighted value
                total_weight = 0
                value = 0
                
                for u, v, data in self.network.graph.edges(data=True):
                    pos_u = self.network.graph.nodes[u].get('pos', (0, 0))
                    pos_v = self.network.graph.nodes[v].get('pos', (0, 0))
                    
                    # Compute distance to edge
                    dist = self._point_to_line_distance(
                        (x, y),
                        pos_u,
                        pos_v
                    )
                    
                    if dist < 1.0:  # Only consider nearby edges
                        weight = 1.0 / (dist + 0.1)
                        if metric == 'flow':
                            val = data['current_flow']
                        elif metric == 'congestion':
                            val = data['current_flow'] / data['capacity']
                        else:
                            val = data.get(metric, 0)
                            
                        value += weight * val
                        total_weight += weight
                
                Z[i,j] = value / total_weight if total_weight > 0 else 0
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            x=x_grid,
            y=y_grid,
            z=Z,
            colorscale='RdYlGn_r'
        ))
        
        # Add edges as lines
        for u, v, data in self.network.graph.edges(data=True):
            pos_u = self.network.graph.nodes[u].get('pos', (0, 0))
            pos_v = self.network.graph.nodes[v].get('pos', (0, 0))
            
            fig.add_trace(go.Scatter(
                x=[pos_u[0], pos_v[0]],
                y=[pos_u[1], pos_v[1]],
                mode='lines',
                line=dict(color='black', width=1),
                showlegend=False
            ))
        
        # Update layout
        fig.update_layout(
            title=f'Network Heatmap ({metric})',
            xaxis_title='X',
            yaxis_title='Y'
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
        fig = go.Figure()
        
        # Time series of key metrics
        for metric in ['total_flow', 'average_speed', 'total_travel_time']:
            fig.add_trace(go.Scatter(
                x=[m['time'] for m in metrics_history],
                y=[m[metric] for m in metrics_history],
                name=metric.replace('_', ' ').title(),
                mode='lines+markers'
            ))
        
        # Add edge-specific analysis
        edge_metrics = {}
        for u, v, data in self.network.graph.edges(data=True):
            edge = (u, v)
            edge_metrics[edge] = {
                'flow': data['current_flow'],
                'capacity': data['capacity'],
                'congestion': data['current_flow'] / data['capacity']
            }
        
        # Add edge analysis as bar chart
        edges = list(edge_metrics.keys())
        fig.add_trace(go.Bar(
            x=[f'{u}->{v}' for u, v in edges],
            y=[edge_metrics[e]['congestion'] for e in edges],
            name='Edge Congestion',
            yaxis='y2'
        ))
        
        # Update layout
        fig.update_layout(
            title='Network Analysis Dashboard',
            xaxis_title='Time',
            yaxis_title='Value',
            yaxis2=dict(
                title='Congestion Ratio',
                overlaying='y',
                side='right'
            ),
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig
    
    def _point_to_line_distance(self,
                              point: Tuple[float, float],
                              line_start: Tuple[float, float],
                              line_end: Tuple[float, float]) -> float:
        """Compute distance from point to line segment.
        
        Args:
            point: Point coordinates
            line_start: Line segment start coordinates
            line_end: Line segment end coordinates
            
        Returns:
            Distance from point to line segment
        """
        x, y = point
        x1, y1 = line_start
        x2, y2 = line_end
        
        A = x - x1
        B = y - y1
        C = x2 - x1
        D = y2 - y1
        
        dot = A * C + B * D
        len_sq = C * C + D * D
        
        if len_sq == 0:
            return np.sqrt(A * A + B * B)
            
        param = dot / len_sq
        
        if param < 0:
            return np.sqrt(A * A + B * B)
        elif param > 1:
            return np.sqrt((x - x2) * (x - x2) + (y - y2) * (y - y2))
        
        return abs(A * D - C * B) / np.sqrt(len_sq) 