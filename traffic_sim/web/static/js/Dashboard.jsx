"""
Dashboard component for traffic simulation web interface.
"""
import React, { useState, useEffect } from 'react';
import {
    Container,
    Grid,
    Paper,
    Typography,
    Tabs,
    Tab,
    Box,
    CircularProgress,
    Card,
    CardContent,
    IconButton,
    Tooltip,
} from '@material-ui/core';
import {
    Timeline,
    Assessment,
    CompareArrows,
    Settings,
    Refresh,
    Save,
    GetApp,
} from '@material-ui/icons';
import Plot from 'react-plotly.js';
import { LearningControls, OptimizationControls, VisualizationControls } from './AdvancedControls';

const TabPanel = ({ children, value, index }) => (
    <div hidden={value !== index} style={{ padding: '1rem' }}>
        {value === index && children}
    </div>
);

const MetricsCard = ({ title, value, unit, trend }) => (
    <Card>
        <CardContent>
            <Typography color="textSecondary" gutterBottom>
                {title}
            </Typography>
            <Typography variant="h4">
                {value.toFixed(2)} {unit}
            </Typography>
            <Typography
                color={trend > 0 ? "primary" : trend < 0 ? "error" : "textSecondary"}
                style={{ display: 'flex', alignItems: 'center' }}
            >
                {trend > 0 ? '↑' : trend < 0 ? '↓' : '→'} {Math.abs(trend).toFixed(1)}%
            </Typography>
        </CardContent>
    </Card>
);

const Dashboard = ({ network, simulation, onUpdate }) => {
    const [tabValue, setTabValue] = useState(0);
    const [metrics, setMetrics] = useState(null);
    const [loading, setLoading] = useState(false);
    const [selectedPath, setSelectedPath] = useState(null);
    const [analysisTimeRange, setAnalysisTimeRange] = useState('1h');
    
    useEffect(() => {
        fetchMetrics();
    }, []);
    
    const fetchMetrics = async () => {
        setLoading(true);
        try {
            const response = await fetch('/api/network/state');
            const data = await response.json();
            setMetrics(data);
        } catch (error) {
            console.error('Error fetching metrics:', error);
        }
        setLoading(false);
    };
    
    const handleExport = async (format) => {
        try {
            const response = await fetch(`/api/export/${format}`);
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `simulation_data.${format}`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
        } catch (error) {
            console.error('Error exporting data:', error);
        }
    };
    
    return (
        <Container maxWidth="xl">
            <Grid container spacing={3}>
                {/* Header */}
                <Grid item xs={12}>
                    <Paper style={{ padding: '1rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <Typography variant="h4">Traffic Simulation Dashboard</Typography>
                        <div>
                            <Tooltip title="Refresh">
                                <IconButton onClick={fetchMetrics}>
                                    <Refresh />
                                </IconButton>
                            </Tooltip>
                            <Tooltip title="Export CSV">
                                <IconButton onClick={() => handleExport('csv')}>
                                    <GetApp />
                                </IconButton>
                            </Tooltip>
                            <Tooltip title="Save State">
                                <IconButton onClick={() => handleExport('json')}>
                                    <Save />
                                </IconButton>
                            </Tooltip>
                        </div>
                    </Paper>
                </Grid>
                
                {/* Key Metrics */}
                <Grid item xs={12}>
                    <Grid container spacing={2}>
                        {metrics && (
                            <>
                                <Grid item xs={3}>
                                    <MetricsCard
                                        title="Total Flow"
                                        value={metrics.total_flow}
                                        unit="veh/h"
                                        trend={5.2}
                                    />
                                </Grid>
                                <Grid item xs={3}>
                                    <MetricsCard
                                        title="Average Speed"
                                        value={metrics.average_speed}
                                        unit="km/h"
                                        trend={-2.1}
                                    />
                                </Grid>
                                <Grid item xs={3}>
                                    <MetricsCard
                                        title="Total Travel Time"
                                        value={metrics.total_travel_time}
                                        unit="h"
                                        trend={3.7}
                                    />
                                </Grid>
                                <Grid item xs={3}>
                                    <MetricsCard
                                        title="System Efficiency"
                                        value={metrics.total_flow / metrics.total_travel_time}
                                        unit="%"
                                        trend={1.5}
                                    />
                                </Grid>
                            </>
                        )}
                    </Grid>
                </Grid>
                
                {/* Main Content */}
                <Grid item xs={12}>
                    <Paper>
                        <Tabs
                            value={tabValue}
                            onChange={(_, newValue) => setTabValue(newValue)}
                            centered
                        >
                            <Tab icon={<Timeline />} label="Real-time" />
                            <Tab icon={<Assessment />} label="Analysis" />
                            <Tab icon={<CompareArrows />} label="Path Analysis" />
                            <Tab icon={<Settings />} label="Controls" />
                        </Tabs>
                        
                        {/* Real-time View */}
                        <TabPanel value={tabValue} index={0}>
                            <Grid container spacing={3}>
                                <Grid item xs={8}>
                                    {metrics ? (
                                        <Plot
                                            data={[
                                                {
                                                    type: 'scatter',
                                                    mode: 'lines+markers',
                                                    x: metrics.times,
                                                    y: metrics.flows,
                                                    name: 'Flow'
                                                }
                                            ]}
                                            layout={{
                                                title: 'Real-time Network Flow',
                                                xaxis: { title: 'Time' },
                                                yaxis: { title: 'Flow (veh/h)' }
                                            }}
                                            useResizeHandler
                                            style={{ width: '100%', height: '400px' }}
                                        />
                                    ) : (
                                        <CircularProgress />
                                    )}
                                </Grid>
                                <Grid item xs={4}>
                                    <VisualizationControls
                                        onUpdateView={onUpdate}
                                        metrics={metrics}
                                    />
                                </Grid>
                            </Grid>
                        </TabPanel>
                        
                        {/* Analysis View */}
                        <TabPanel value={tabValue} index={1}>
                            <Grid container spacing={3}>
                                <Grid item xs={12}>
                                    {metrics ? (
                                        <Plot
                                            data={[
                                                {
                                                    type: 'heatmap',
                                                    z: metrics.congestion_matrix,
                                                    colorscale: 'RdYlGn_r'
                                                }
                                            ]}
                                            layout={{
                                                title: 'Network Congestion Heatmap',
                                                width: 1000,
                                                height: 600
                                            }}
                                        />
                                    ) : (
                                        <CircularProgress />
                                    )}
                                </Grid>
                            </Grid>
                        </TabPanel>
                        
                        {/* Path Analysis */}
                        <TabPanel value={tabValue} index={2}>
                            <Grid container spacing={3}>
                                <Grid item xs={12}>
                                    {selectedPath && (
                                        <Plot
                                            data={[
                                                {
                                                    type: 'scatter',
                                                    mode: 'lines',
                                                    x: selectedPath.nodes,
                                                    y: selectedPath.times,
                                                    name: 'Travel Time'
                                                }
                                            ]}
                                            layout={{
                                                title: 'Path Travel Time Analysis',
                                                width: 1000,
                                                height: 400
                                            }}
                                        />
                                    )}
                                </Grid>
                            </Grid>
                        </TabPanel>
                        
                        {/* Controls */}
                        <TabPanel value={tabValue} index={3}>
                            <Grid container spacing={3}>
                                <Grid item xs={6}>
                                    <LearningControls
                                        onTrain={() => {}}
                                        onReset={() => {}}
                                        running={loading}
                                    />
                                </Grid>
                                <Grid item xs={6}>
                                    <OptimizationControls
                                        onOptimize={() => {}}
                                        running={loading}
                                    />
                                </Grid>
                            </Grid>
                        </TabPanel>
                    </Paper>
                </Grid>
            </Grid>
        </Container>
    );
};

export default Dashboard; 