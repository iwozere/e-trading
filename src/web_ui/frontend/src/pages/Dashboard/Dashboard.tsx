import React from 'react';
import {
  Box,
  Grid,
  Card,
  CardContent,
  Typography,
  Chip,
  IconButton,
  Button,
  useTheme,
  Divider,
  Paper,
  Skeleton,
} from '@mui/material';
import {
  PlayArrow,
  Stop,
  Refresh,
  TrendingUp,
  Speed,
  Memory,
  Thermostat,
} from '@mui/icons-material';
import { useQuery } from '@tanstack/react-query';
import { 
  LineChart, 
  Line, 
  Legend, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
} from 'recharts';
import { motion } from 'framer-motion';

// API functions
import { getRealizedPnl, getStrategies, getSystemStatus } from '../../api/tradingApi';

// Types
interface StrategyStatus {
  instance_id: string;
  name: string;
  status: string;
  uptime_seconds: number;
  error_count: number;
  last_error?: string;
  broker_type?: string;
  trading_mode?: string;
  symbol?: string;
  strategy_type?: string;
}

interface SystemStatus {
  service_name: string;
  version: string;
  status: string;
  uptime_seconds: number;
  active_strategies: number;
  total_strategies: number;
  system_metrics: {
    cpu_percent: number;
    memory_percent: number;
    temperature_c: number;
    disk_usage_percent: number;
  };
}

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      staggerChildren: 0.1
    }
  }
};

const itemVariants = {
  hidden: { y: 20, opacity: 0 },
  visible: {
    y: 0,
    opacity: 1,
    transition: {
      type: 'spring' as const,
      stiffness: 100
    }
  }
};

const MetricCard: React.FC<{ 
  title: string; 
  value: string | number; 
  subtitle: string; 
  icon: React.ReactNode; 
  color?: string;
}> = ({ title, value, subtitle, icon, color = 'primary.main' }) => (
  <motion.div variants={itemVariants}>
    <Card sx={{ height: '100%', position: 'relative', overflow: 'hidden' }}>
      <Box sx={{ 
        position: 'absolute', 
        top: -10, 
        right: -10, 
        opacity: 0.1, 
        transform: 'rotate(15deg)',
        fontSize: '5rem',
        color 
      }}>
        {icon}
      </Box>
      <CardContent sx={{ position: 'relative', zIndex: 1 }}>
        <Typography variant="overline" sx={{ color: 'text.secondary', fontWeight: 700, letterSpacing: '0.1em' }}>
          {title}
        </Typography>
        <Box sx={{ display: 'flex', alignItems: 'baseline', gap: 1, mt: 1, mb: 0.5 }}>
          <Typography variant="h3" sx={{ fontWeight: 800, color }}>
            {value}
          </Typography>
        </Box>
        <Typography variant="body2" sx={{ color: 'text.secondary', fontWeight: 500 }}>
          {subtitle}
        </Typography>
      </CardContent>
    </Card>
  </motion.div>
);

// Live and paper results are never added up, so each keeps its own colour
const LIVE_COLOR = '#00a3c7';
const PAPER_COLOR = '#b45cf0';

const formatMoney = (value: number): string => {
  const amount = Math.abs(value).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const sign = value > 0 ? '+' : value < 0 ? '-' : '';
  return `${sign}$${amount}`;
};

const PnlTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <Paper elevation={10} sx={{ p: 2, border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
      <Typography sx={{ color: 'text.secondary' }} variant="caption">{label}</Typography>
      {payload.map((entry: any) => (
        <Box key={entry.name} sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: entry.color }} />
          <Typography variant="body2">{entry.name}: <strong>{formatMoney(entry.value)}</strong></Typography>
        </Box>
      ))}
    </Paper>
  );
};

const Dashboard: React.FC = () => {
  const theme = useTheme();

  // Fetch strategies
  const {
    data: strategies = [],
    isLoading: strategiesLoading,
    isError: strategiesFailed,
    refetch: refetchStrategies,
  } = useQuery<StrategyStatus[]>({
    queryKey: ['strategies'],
    queryFn: getStrategies,
    refetchInterval: 30000,
  });

  // Fetch system status
  const {
    data: systemStatus,
    isLoading: systemLoading,
    isError: systemFailed,
    refetch: refetchSystem,
  } = useQuery<SystemStatus>({
    queryKey: ['system-status'],
    queryFn: getSystemStatus,
    refetchInterval: 10000,
  });

  const runningStrategies = strategies.filter(s => s.status === 'running').length;
  const errorStrategies = strategies.filter(s => s.status === 'error').length;

  const isConnected = !strategiesFailed && !systemFailed;

  // Fetch realized results of closed bot trades
  const { data: pnl, isError: pnlFailed, refetch: refetchPnl } = useQuery({
    queryKey: ['realized-pnl', 30],
    queryFn: () => getRealizedPnl(30),
    refetchInterval: 60000,
  });

  const today = pnl?.daily[pnl.daily.length - 1];
  const hasTrades = pnl?.daily.some((day) => day.live_trades + day.paper_trades > 0) ?? false;
  const performanceData = React.useMemo(() => {
    let live = 0;
    let paper = 0;
    return (pnl?.daily ?? []).map((day) => {
      live += day.live;
      paper += day.paper;
      return { date: day.date.slice(5), live, paper };
    });
  }, [pnl]);

  const formatUptime = (seconds: number): string => {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return `${hours}h ${minutes}m`;
  };

  if (strategiesLoading || systemLoading) {
    return (
      <Box sx={{ p: 4, maxWidth: 1600, mx: 'auto' }}>
        <Box sx={{ mb: 4 }}>
          <Skeleton variant="text" width={300} height={60} />
          <Skeleton variant="text" width={450} height={30} />
        </Box>
        <Grid container spacing={4}>
          {[1, 2, 3, 4].map(i => (
            <Grid size={{ xs: 12, sm: 6, md: 3 }} key={i}>
              <Skeleton variant="rectangular" height={140} sx={{ borderRadius: 2 }} />
            </Grid>
          ))}
          <Grid size={{ xs: 12, md: 8 }}>
            <Skeleton variant="rectangular" height={400} sx={{ borderRadius: 2 }} />
          </Grid>
          <Grid size={{ xs: 12, md: 4 }}>
            <Skeleton variant="rectangular" height={400} sx={{ borderRadius: 2 }} />
          </Grid>
        </Grid>
      </Box>
    );
  }

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'running': return 'success';
      case 'stopped': return 'default';
      case 'error': return 'error';
      default: return 'default';
    }
  };

  return (
    <Box 
      component={motion.div}
      variants={containerVariants}
      initial="hidden"
      animate="visible"
      sx={{ p: 4, maxWidth: 1600, mx: 'auto' }}
    >
      {/* Header */}
      <Box sx={{ mb: 4, display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end' }}>
        <Box>
          <Typography variant="h4" gutterBottom sx={{ fontWeight: 800 }}>
            Trading Dashboard
          </Typography>
          <Typography sx={{ color: 'text.secondary' }} variant="body1">
            System pulse and active strategy performance
          </Typography>
        </Box>
        <Box sx={{ display: 'flex', gap: 2, alignItems: 'center' }}>
          <Chip
            label={isConnected ? 'REAL-TIME ACTIVE' : 'DISCONNECTED'}
            sx={{ 
              bgcolor: isConnected ? 'rgba(0, 229, 255, 0.1)' : 'rgba(255, 0, 0, 0.1)',
              color: isConnected ? 'primary.main' : 'error.main',
              fontWeight: 700,
              fontSize: '0.75rem',
              border: '1px solid currentColor',
              height: 28,
              '& .MuiChip-label': { px: 2 }
            }}
          />
          <IconButton onClick={() => { refetchStrategies(); refetchSystem(); refetchPnl(); }} sx={{ border: '1px solid rgba(255,255,255,0.1)' }}>
            <Refresh />
          </IconButton>
        </Box>
      </Box>

      <Grid container spacing={4}>
        {/* Metric Cards Row */}
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Active Strategies" 
            value={runningStrategies} 
            subtitle={`of ${strategies.length} configured`} 
            icon={<PlayArrow />}
            color="primary.main"
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Live P&L Today" 
            value={today ? formatMoney(today.live) : '—'} 
            subtitle={today ? `Closed trades (UTC) · Paper ${formatMoney(today.paper)}` : 'Not available'} 
            icon={<TrendingUp />}
            color={!today || today.live === 0 ? 'text.primary' : today.live > 0 ? 'success.main' : 'error.main'}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="System Pulse" 
            value={systemStatus?.status?.toUpperCase() || 'UNKNOWN'} 
            subtitle={`Uptime: ${systemStatus ? formatUptime(systemStatus.uptime_seconds) : 'N/A'}`} 
            icon={<Speed />}
            color="secondary.main"
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Critical Alerts" 
            value={errorStrategies} 
            subtitle="Errors requiring attention" 
            icon={<Stop />}
            color={errorStrategies > 0 ? 'error.main' : 'text.disabled'}
          />
        </Grid>

        {/* Charts & Metrics Row */}
        <Grid size={{ xs: 12, md: 8 }}>
          <motion.div variants={itemVariants}>
            <Card sx={{ p: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom sx={{ mb: 3 }}>
                  Realized P&amp;L, Last 30 Days
                </Typography>
                <Box sx={{ height: 350, width: '100%' }}>
                  {hasTrades ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={performanceData} margin={{ top: 10, right: 30, left: 10, bottom: 0 }}>
                        <CartesianGrid vertical={false} stroke="rgba(255,255,255,0.05)" />
                        <XAxis 
                          dataKey="date" 
                          axisLine={false} 
                          tickLine={false} 
                          minTickGap={30}
                          tick={{ fill: theme.palette.text.secondary, fontSize: 12 }} 
                          dy={10}
                        />
                        <YAxis 
                          axisLine={false} 
                          tickLine={false} 
                          tickFormatter={(value) => `$${Number(value).toLocaleString('en-US')}`}
                          tick={{ fill: theme.palette.text.secondary, fontSize: 12 }}
                        />
                        <Tooltip content={<PnlTooltip />} />
                        <Legend formatter={(name) => <span style={{ color: theme.palette.text.secondary }}>{name}</span>} />
                        <Line type="linear" dataKey="live" name="Live" stroke={LIVE_COLOR} strokeWidth={2} dot={false} />
                        <Line type="linear" dataKey="paper" name="Paper" stroke={PAPER_COLOR} strokeWidth={2} strokeDasharray="6 4" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  ) : (
                    <Box sx={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                      <Typography sx={{ color: 'text.secondary' }}>
                        {pnlFailed ? 'The P&L could not be loaded.' : pnl ? 'No bot trades were closed in the last 30 days.' : 'Loading…'}
                      </Typography>
                    </Box>
                  )}
                </Box>
              </CardContent>
            </Card>
          </motion.div>
        </Grid>

        <Grid size={{ xs: 12, md: 4 }}>
          <motion.div variants={itemVariants}>
            <Card sx={{ height: '100%', p: 1 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom sx={{ mb: 3 }}>
                  System Health
                </Typography>
                
                {[
                  { label: 'CPU Cluster', icon: <Speed />, value: systemStatus?.system_metrics.cpu_percent || 0, unit: '%' },
                  { label: 'Memory Bank', icon: <Memory />, value: systemStatus?.system_metrics.memory_percent || 0, unit: '%' },
                  { label: 'Thermal Core', icon: <Thermostat />, value: systemStatus?.system_metrics.temperature_c || 0, unit: '°C', max: 80 }
                ].map((metric, idx) => (
                  <Box key={idx} sx={{ mb: 4 }}>
                    <Box sx={{ display: 'flex', alignItems: 'center', mb: 1.5 }}>
                      <Box sx={{ p: 0.75, borderRadius: 1.5, bgcolor: 'rgba(255,255,255,0.05)', mr: 2, display: 'flex' }}>
                        {metric.icon}
                      </Box>
                      <Typography variant="body2" sx={{ flexGrow: 1, fontWeight: 500 }}>
                        {metric.label}
                      </Typography>
                      <Typography variant="body2" sx={{ fontWeight: 700, color: 'primary.main' }}>
                        {metric.value.toFixed(1)}{metric.unit}
                      </Typography>
                    </Box>
                    <Box sx={{ width: '100%', bgcolor: 'rgba(255,255,255,0.05)', borderRadius: 4, height: 6 }}>
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${(metric.value / (metric.max || 100)) * 100}%` }}
                        transition={{ duration: 1.5, ease: 'easeOut' }}
                        style={{ 
                          height: '100%', 
                          borderRadius: 4, 
                          backgroundColor: metric.value > 75 ? theme.palette.error.main : theme.palette.primary.main,
                          boxShadow: `0 0 10px ${metric.value > 75 ? theme.palette.error.main : theme.palette.primary.main}80`
                        }}
                      />
                    </Box>
                  </Box>
                ))}
              </CardContent>
            </Card>
          </motion.div>
        </Grid>

        {/* Strategy Grid */}
        <Grid size={12}>
          <Box sx={{ mt: 2 }}>
            <Typography variant="h6" gutterBottom sx={{ mb: 3, display: 'flex', alignItems: 'center' }}>
              Execution Engines
              <Chip label={strategies.length} size="small" sx={{ ml: 2, bgcolor: 'rgba(255,255,255,0.05)', fontWeight: 600 }} />
            </Typography>
            <Grid container spacing={3}>
              {strategies.map((strategy) => (
                <Grid size={{ xs: 12, sm: 6, md: 4 }} key={strategy.instance_id}>
                  <motion.div 
                    variants={itemVariants}
                    whileHover={{ y: -5, transition: { duration: 0.2 } }}
                  >
                    <Card variant="outlined" sx={{ 
                      bgcolor: 'rgba(255,255,255,0.02)', 
                      borderColor: 'rgba(255,255,255,0.05)',
                      '&:hover': { borderColor: 'primary.main', bgcolor: 'rgba(0, 229, 255, 0.02)' }
                    }}>
                      <CardContent>
                        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 2 }}>
                          <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
                            {strategy.name}
                          </Typography>
                          <Chip
                            label={strategy.status.toUpperCase()}
                            color={getStatusColor(strategy.status) as any}
                            size="small"
                            sx={{ fontWeight: 800, fontSize: '0.65rem', height: 20 }}
                          />
                        </Box>
                        
                        <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block', mb: 2 }}>
                          {strategy.symbol} • {strategy.broker_type} • {strategy.trading_mode}
                        </Typography>
                        
                        <Grid container spacing={1} sx={{ mb: 2 }}>
                          <Grid size={6}>
                            <Typography sx={{ color: 'text.secondary' }} variant="caption">UPTIME</Typography>
                            <Typography variant="body2" sx={{ fontWeight: 600 }}>{formatUptime(strategy.uptime_seconds)}</Typography>
                          </Grid>
                          <Grid size={6}>
                            <Typography sx={{ color: 'text.secondary' }} variant="caption">ERRORS</Typography>
                            <Typography variant="body2" sx={{ fontWeight: 600, color: strategy.error_count > 0 ? 'error.main' : 'inherit' }}>
                              {strategy.error_count}
                            </Typography>
                          </Grid>
                        </Grid>
                        
                        <Divider sx={{ mb: 2, opacity: 0.5 }} />
                        
                        <Box sx={{ display: 'flex', gap: 1.5 }}>
                          <Button
                            variant="outlined"
                            fullWidth
                            size="small"
                            startIcon={<PlayArrow />}
                            disabled={strategy.status === 'running'}
                            sx={{ borderStyle: 'dashed' }}
                          >
                            RUN
                          </Button>
                          <Button
                            variant="outlined"
                            fullWidth
                            size="small"
                            startIcon={<Stop />}
                            disabled={strategy.status !== 'running'}
                            color="error"
                            sx={{ borderStyle: 'dashed' }}
                          >
                            HALT
                          </Button>
                        </Box>
                      </CardContent>
                    </Card>
                  </motion.div>
                </Grid>
              ))}
            </Grid>
          </Box>
        </Grid>
      </Grid>
    </Box>
  );
};

export default Dashboard;