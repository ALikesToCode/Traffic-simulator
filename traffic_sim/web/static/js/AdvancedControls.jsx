"""
Advanced control components for traffic simulation web interface.
"""
import React, { useState } from 'react';
import {
    Paper,
    Grid,
    Typography,
    Button,
    Slider,
    Select,
    MenuItem,
    FormControl,
    InputLabel,
    Tabs,
    Tab,
    Box,
    TextField,
    Switch,
    FormControlLabel,
    Accordion,
    AccordionSummary,
    AccordionDetails,
} from '@material-ui/core';
import ExpandMoreIcon from '@material-ui/icons/ExpandMore';
import { Line, Bar } from 'react-chartjs-2';

const LearningControls = ({ onTrain, onReset, running }) => {
    const [algorithm, setAlgorithm] = useState('dqn');
    const [episodes, setEpisodes] = useState(100);
    const [batchSize, setBatchSize] = useState(32);
    const [learningRate, setLearningRate] = useState(0.001);
    
    return (
        <Accordion>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography>Learning Controls</Typography>
            </AccordionSummary>
            <AccordionDetails>
                <Grid container spacing={2}>
                    <Grid item xs={12}>
                        <FormControl fullWidth>
                            <InputLabel>Learning Algorithm</InputLabel>
                            <Select
                                value={algorithm}
                                onChange={(e) => setAlgorithm(e.target.value)}
                            >
                                <MenuItem value="dqn">DQN</MenuItem>
                                <MenuItem value="a2c">A2C</MenuItem>
                                <MenuItem value="ppo">PPO</MenuItem>
                            </Select>
                        </FormControl>
                    </Grid>
                    <Grid item xs={12}>
                        <Typography>Number of Episodes</Typography>
                        <Slider
                            value={episodes}
                            onChange={(_, value) => setEpisodes(value)}
                            min={10}
                            max={1000}
                            step={10}
                            valueLabelDisplay="auto"
                        />
                    </Grid>
                    <Grid item xs={12}>
                        <Typography>Batch Size</Typography>
                        <Slider
                            value={batchSize}
                            onChange={(_, value) => setBatchSize(value)}
                            min={8}
                            max={128}
                            step={8}
                            valueLabelDisplay="auto"
                        />
                    </Grid>
                    <Grid item xs={12}>
                        <Typography>Learning Rate</Typography>
                        <Slider
                            value={learningRate}
                            onChange={(_, value) => setLearningRate(value)}
                            min={0.0001}
                            max={0.01}
                            step={0.0001}
                            valueLabelDisplay="auto"
                        />
                    </Grid>
                    <Grid item xs={6}>
                        <Button
                            variant="contained"
                            color="primary"
                            onClick={() => onTrain({
                                algorithm,
                                episodes,
                                batchSize,
                                learningRate
                            })}
                            disabled={running}
                            fullWidth
                        >
                            Train
                        </Button>
                    </Grid>
                    <Grid item xs={6}>
                        <Button
                            variant="contained"
                            color="secondary"
                            onClick={onReset}
                            disabled={running}
                            fullWidth
                        >
                            Reset
                        </Button>
                    </Grid>
                </Grid>
            </AccordionDetails>
        </Accordion>
    );
};

const OptimizationControls = ({ onOptimize, running }) => {
    const [objective, setObjective] = useState('system_time');
    const [constraints, setConstraints] = useState({
        max_total_toll: 50,
        min_throughput: 1000
    });
    const [method, setMethod] = useState('toll');
    
    return (
        <Accordion>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography>Optimization Controls</Typography>
            </AccordionSummary>
            <AccordionDetails>
                <Grid container spacing={2}>
                    <Grid item xs={12}>
                        <FormControl fullWidth>
                            <InputLabel>Optimization Method</InputLabel>
                            <Select
                                value={method}
                                onChange={(e) => setMethod(e.target.value)}
                            >
                                <MenuItem value="toll">Toll Optimization</MenuItem>
                                <MenuItem value="signal">Signal Optimization</MenuItem>
                                <MenuItem value="combined">Combined Optimization</MenuItem>
                            </Select>
                        </FormControl>
                    </Grid>
                    <Grid item xs={12}>
                        <FormControl fullWidth>
                            <InputLabel>Objective</InputLabel>
                            <Select
                                value={objective}
                                onChange={(e) => setObjective(e.target.value)}
                            >
                                <MenuItem value="system_time">System Time</MenuItem>
                                <MenuItem value="revenue">Revenue</MenuItem>
                                <MenuItem value="throughput">Throughput</MenuItem>
                                <MenuItem value="emissions">Emissions</MenuItem>
                            </Select>
                        </FormControl>
                    </Grid>
                    <Grid item xs={12}>
                        <Typography>Maximum Total Toll</Typography>
                        <Slider
                            value={constraints.max_total_toll}
                            onChange={(_, value) => setConstraints({
                                ...constraints,
                                max_total_toll: value
                            })}
                            min={0}
                            max={100}
                            valueLabelDisplay="auto"
                        />
                    </Grid>
                    <Grid item xs={12}>
                        <Typography>Minimum Throughput</Typography>
                        <Slider
                            value={constraints.min_throughput}
                            onChange={(_, value) => setConstraints({
                                ...constraints,
                                min_throughput: value
                            })}
                            min={0}
                            max={2000}
                            step={100}
                            valueLabelDisplay="auto"
                        />
                    </Grid>
                    <Grid item xs={12}>
                        <Button
                            variant="contained"
                            color="primary"
                            onClick={() => onOptimize({
                                method,
                                objective,
                                constraints
                            })}
                            disabled={running}
                            fullWidth
                        >
                            Optimize
                        </Button>
                    </Grid>
                </Grid>
            </AccordionDetails>
        </Accordion>
    );
};

const VisualizationControls = ({ onUpdateView, metrics }) => {
    const [viewType, setViewType] = useState('2d');
    const [metric, setMetric] = useState('flow');
    const [showHeatmap, setShowHeatmap] = useState(false);
    
    const handleViewUpdate = () => {
        onUpdateView({
            type: viewType,
            metric,
            showHeatmap
        });
    };
    
    return (
        <Accordion>
            <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography>Visualization Controls</Typography>
            </AccordionSummary>
            <AccordionDetails>
                <Grid container spacing={2}>
                    <Grid item xs={12}>
                        <Tabs
                            value={viewType}
                            onChange={(_, value) => setViewType(value)}
                            centered
                        >
                            <Tab label="2D View" value="2d" />
                            <Tab label="3D View" value="3d" />
                            <Tab label="Analysis" value="analysis" />
                        </Tabs>
                    </Grid>
                    <Grid item xs={12}>
                        <FormControl fullWidth>
                            <InputLabel>Display Metric</InputLabel>
                            <Select
                                value={metric}
                                onChange={(e) => setMetric(e.target.value)}
                            >
                                <MenuItem value="flow">Flow</MenuItem>
                                <MenuItem value="congestion">Congestion</MenuItem>
                                <MenuItem value="speed">Speed</MenuItem>
                                <MenuItem value="density">Density</MenuItem>
                            </Select>
                        </FormControl>
                    </Grid>
                    <Grid item xs={12}>
                        <FormControlLabel
                            control={
                                <Switch
                                    checked={showHeatmap}
                                    onChange={(e) => setShowHeatmap(e.target.checked)}
                                />
                            }
                            label="Show Heatmap"
                        />
                    </Grid>
                    {viewType === 'analysis' && metrics && (
                        <Grid item xs={12}>
                            <Paper style={{ padding: '1rem' }}>
                                <Typography variant="h6">Performance Metrics</Typography>
                                <Line
                                    data={{
                                        labels: metrics.map(m => m.time),
                                        datasets: [
                                            {
                                                label: 'Total Flow',
                                                data: metrics.map(m => m.total_flow),
                                                borderColor: '#4caf50'
                                            },
                                            {
                                                label: 'Average Speed',
                                                data: metrics.map(m => m.average_speed),
                                                borderColor: '#2196f3'
                                            }
                                        ]
                                    }}
                                    options={{
                                        responsive: true,
                                        scales: {
                                            x: {
                                                title: {
                                                    display: true,
                                                    text: 'Time'
                                                }
                                            },
                                            y: {
                                                beginAtZero: true
                                            }
                                        }
                                    }}
                                />
                            </Paper>
                        </Grid>
                    )}
                    <Grid item xs={12}>
                        <Button
                            variant="contained"
                            color="primary"
                            onClick={handleViewUpdate}
                            fullWidth
                        >
                            Update View
                        </Button>
                    </Grid>
                </Grid>
            </AccordionDetails>
        </Accordion>
    );
};

export { LearningControls, OptimizationControls, VisualizationControls }; 