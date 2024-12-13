"""
Main React application component for traffic simulation web interface.
"""
import React, { useState, useEffect, useRef } from 'react';
import { Network } from 'vis-network';
import { Line } from 'react-chartjs-2';
import {
    Container,
    Grid,
    Paper,
    Typography,
    Button,
    Slider,
    Select,
    MenuItem,
    FormControl,
    InputLabel,
} from '@material-ui/core';
import io from 'socket.io-client';

const socket = io();

const NetworkVisualization = ({ data, onNodeSelect, onEdgeSelect }) => {
    const networkRef = useRef(null);
    const containerRef = useRef(null);
    
    useEffect(() => {
        if (containerRef.current && data) {
            const options = {
                nodes: {
                    shape: 'dot',
                    size: 10,
                },
                edges: {
                    width: 2,
                    smooth: {
                        type: 'continuous',
                    },
                },
                physics: {
                    stabilization: false,
                    barnesHut: {
                        gravitationalConstant: -2000,
                        springConstant: 0.04,
                    },
                },
            };
            
            networkRef.current = new Network(
                containerRef.current,
                data,
                options
            );
            
            networkRef.current.on('selectNode', (params) => {
                onNodeSelect(params.nodes[0]);
            });
            
            networkRef.current.on('selectEdge', (params) => {
                onEdgeSelect(params.edges[0]);
            });
        }
    }, [data]);
    
    return (
        <div
            ref={containerRef}
            style={{ height: '600px', width: '100%' }}
        />
    );
};

const MetricsChart = ({ data }) => {
    const options = {
        scales: {
            x: {
                type: 'linear',
                position: 'bottom',
                title: {
                    display: true,
                    text: 'Time (minutes)',
                },
            },
            y: {
                beginAtZero: true,
            },
        },
        animation: false,
    };
    
    return <Line data={data} options={options} />;
};

const SimulationControls = ({
    onStep,
    onRun,
    onOptimizeTolls,
    onOptimizeSignals,
    running,
}) => {
    const [duration, setDuration] = useState(60);
    const [objective, setObjective] = useState('system_time');
    
    return (
        <Paper style={{ padding: '1rem' }}>
            <Typography variant="h6">Simulation Controls</Typography>
            <Grid container spacing={2}>
                <Grid item xs={12}>
                    <Button
                        variant="contained"
                        color="primary"
                        onClick={onStep}
                        disabled={running}
                    >
                        Step
                    </Button>
                </Grid>
                <Grid item xs={12}>
                    <Typography>Simulation Duration (minutes)</Typography>
                    <Slider
                        value={duration}
                        onChange={(_, value) => setDuration(value)}
                        min={1}
                        max={240}
                        valueLabelDisplay="auto"
                    />
                    <Button
                        variant="contained"
                        color="primary"
                        onClick={() => onRun(duration)}
                        disabled={running}
                    >
                        Run
                    </Button>
                </Grid>
                <Grid item xs={12}>
                    <FormControl fullWidth>
                        <InputLabel>Optimization Objective</InputLabel>
                        <Select
                            value={objective}
                            onChange={(e) => setObjective(e.target.value)}
                        >
                            <MenuItem value="system_time">System Time</MenuItem>
                            <MenuItem value="revenue">Revenue</MenuItem>
                            <MenuItem value="throughput">Throughput</MenuItem>
                        </Select>
                    </FormControl>
                </Grid>
                <Grid item xs={6}>
                    <Button
                        variant="contained"
                        color="secondary"
                        onClick={() => onOptimizeTolls(objective)}
                        disabled={running}
                    >
                        Optimize Tolls
                    </Button>
                </Grid>
                <Grid item xs={6}>
                    <Button
                        variant="contained"
                        color="secondary"
                        onClick={onOptimizeSignals}
                        disabled={running}
                    >
                        Optimize Signals
                    </Button>
                </Grid>
            </Grid>
        </Paper>
    );
};

const App = () => {
    const [networkData, setNetworkData] = useState(null);
    const [metrics, setMetrics] = useState([]);
    const [running, setRunning] = useState(false);
    const [selectedNode, setSelectedNode] = useState(null);
    const [selectedEdge, setSelectedEdge] = useState(null);
    
    useEffect(() => {
        socket.on('network_update', (data) => {
            setNetworkData({
                nodes: data.nodes.map((node) => ({
                    id: node.id,
                    x: node.x,
                    y: node.y,
                    ...node.attributes,
                })),
                edges: data.edges.map((edge) => ({
                    from: edge.from,
                    to: edge.to,
                    width: Math.max(1, edge.flow / edge.capacity * 5),
                    color: {
                        color: edge.flow > edge.capacity ? '#ff0000' : '#00ff00',
                        opacity: 0.8,
                    },
                    ...edge.attributes,
                })),
            });
        });
        
        return () => {
            socket.off('network_update');
        };
    }, []);
    
    const handleStep = async () => {
        const response = await fetch('/api/simulation/step', {
            method: 'POST',
        });
        const data = await response.json();
        setMetrics([...metrics, data]);
    };
    
    const handleRun = async (duration) => {
        setRunning(true);
        const response = await fetch('/api/simulation/run', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ duration }),
        });
        const data = await response.json();
        setMetrics([...metrics, ...data.metrics]);
        setRunning(false);
    };
    
    const handleOptimizeTolls = async (objective) => {
        const response = await fetch('/api/optimization/tolls', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                target_edges: selectedEdge ? [selectedEdge] : [],
                objective,
            }),
        });
        const data = await response.json();
        console.log('Optimal tolls:', data.tolls);
    };
    
    const handleOptimizeSignals = async () => {
        const response = await fetch('/api/optimization/signals', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                intersections: selectedNode ? [selectedNode] : [],
            }),
        });
        const data = await response.json();
        console.log('Optimal timing plan:', data.timing_plan);
    };
    
    const metricsData = {
        labels: metrics.map((m) => m.time),
        datasets: [
            {
                label: 'Total Flow',
                data: metrics.map((m) => m.total_flow),
                borderColor: '#4caf50',
                fill: false,
            },
            {
                label: 'Average Speed',
                data: metrics.map((m) => m.average_speed),
                borderColor: '#2196f3',
                fill: false,
            },
        ],
    };
    
    return (
        <Container maxWidth="lg">
            <Grid container spacing={3}>
                <Grid item xs={12}>
                    <Typography variant="h4">Traffic Simulation</Typography>
                </Grid>
                <Grid item xs={8}>
                    <Paper style={{ padding: '1rem' }}>
                        <NetworkVisualization
                            data={networkData}
                            onNodeSelect={setSelectedNode}
                            onEdgeSelect={setSelectedEdge}
                        />
                    </Paper>
                </Grid>
                <Grid item xs={4}>
                    <SimulationControls
                        onStep={handleStep}
                        onRun={handleRun}
                        onOptimizeTolls={handleOptimizeTolls}
                        onOptimizeSignals={handleOptimizeSignals}
                        running={running}
                    />
                </Grid>
                <Grid item xs={12}>
                    <Paper style={{ padding: '1rem' }}>
                        <Typography variant="h6">Metrics</Typography>
                        <MetricsChart data={metricsData} />
                    </Paper>
                </Grid>
            </Grid>
        </Container>
    );
};

export default App; 