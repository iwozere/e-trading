import React, { useState } from 'react';
import { 
  Box, 
  Typography, 
  Card, 
  CardContent,
  Grid,
  Alert,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  useTheme,
  Skeleton,
} from '@mui/material';
import { 
  Timeline as TimelineIcon,
  CheckCircleOutlined as CheckIcon,
  NotificationsActive as AlertIcon,
  TrendingUp,
} from '@mui/icons-material';
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  LineChart,
  Line,
  Legend,
} from 'recharts';
import { motion } from 'framer-motion';
import { useAnalyticsDashboard } from '../../hooks/system/useSystemHealth';

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: { staggerChildren: 0.1 }
  }
};

const itemVariants = {
  hidden: { y: 20, opacity: 0 },
  visible: {
    y: 0,
    opacity: 1,
    transition: { type: 'spring' as const, stiffness: 100 }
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
        fontSize: '4rem',
        color 
      }}>
        {icon}
      </Box>
      <CardContent>
        <Typography variant="overline" sx={{ color: 'text.secondary', fontWeight: 700 }}>
          {title}
        </Typography>
        <Typography variant="h3" sx={{ fontWeight: 800, color, mt: 1, mb: 0.5 }}>
          {value}
        </Typography>
        <Typography variant="body2" sx={{ color: 'text.secondary' }}>
          {subtitle}
        </Typography>
      </CardContent>
    </Card>
  </motion.div>
);

const DELIVERED_COLOR = '#00a3c7';
const UNDELIVERED_COLOR = '#e5484d';

const Analytics: React.FC = () => {
  const [days, setDays] = useState<number>(30);
  const theme = useTheme();
  const { data, isLoading, error } = useAnalyticsDashboard(days);

  if (isLoading) {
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

  const notifications = data?.notifications;
  const stats = notifications?.delivery_rates?.overall_statistics;
  const failed = Boolean(error) || (Boolean(data) && !stats);
  const total: number = stats?.total_messages ?? 0;
  const averageMs: number | null = stats?.average_response_time_ms ?? null;

  // The API leaves out days without messages; show them as gaps in the bars, not as missing dates
  const byDay = new Map<string, { message_count: number; success_count: number }>(
    (notifications?.daily?.time_series ?? []).map((point: any) => [String(point.timestamp).slice(0, 10), point])
  );
  const trendData = Array.from({ length: days }, (_, index) => {
    const date = new Date(Date.now() - (days - 1 - index) * 86_400_000).toISOString().slice(0, 10);
    const sent = byDay.get(date)?.message_count ?? 0;
    const delivered = byDay.get(date)?.success_count ?? 0;
    return {
      name: date.slice(5),
      delivered,
      undelivered: sent - delivered,
      rate: sent > 0 ? Math.round((delivered / sent) * 1000) / 10 : null,
    };
  });

  const tooltipStyle = {
    backgroundColor: theme.palette.background.paper,
    border: `1px solid ${theme.palette.divider}`,
    borderRadius: '8px',
  };

  return (
    <Box 
      component={motion.div}
      variants={containerVariants}
      initial="hidden"
      animate="visible"
      sx={{ p: 4, maxWidth: 1600, mx: 'auto' }}
    >
      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', mb: 4 }}>
        <Box>
          <Typography variant="h4" sx={{ fontWeight: 800, mb: 1, fontFamily: 'Outfit' }}>
            Notification Analytics
          </Typography>
          <Typography sx={{ color: 'text.secondary' }} variant="body1">
            How many notifications were sent, and how reliably they arrived
          </Typography>
        </Box>
        <Box sx={{ display: 'flex', gap: 2, alignItems: 'center' }}>
          <FormControl size="small" variant="outlined" sx={{ minWidth: 160 }}>
            <InputLabel>Time Range</InputLabel>
            <Select
              value={days}
              label="Time Range"
              onChange={(e) => setDays(Number(e.target.value))}
              sx={{ borderRadius: 2 }}
            >
              <MenuItem value={7}>Last 7 Days</MenuItem>
              <MenuItem value={30}>Last 30 Days</MenuItem>
              <MenuItem value={90}>Last 90 Days</MenuItem>
            </Select>
          </FormControl>
        </Box>
      </Box>
      
      {failed && (
        <Alert severity="error" sx={{ mb: 4, borderRadius: 2 }}>
          The notification statistics couldn&apos;t be loaded.
        </Alert>
      )}

      <Grid container spacing={4} sx={{ mb: 4 }}>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Total Notifications" 
            value={stats ? total.toLocaleString('en-US') : '—'} 
            icon={<AlertIcon />} 
            subtitle={`Deliveries in ${days} days, all channels`}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Dispatch Success" 
            value={total > 0 ? `${(stats.success_rate * 100).toFixed(1)}%` : '—'} 
            icon={<CheckIcon />} 
            color="success.main"
            subtitle="Share of messages delivered"
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Failed Deliveries" 
            value={stats ? (stats.failed_deliveries ?? 0).toLocaleString('en-US') : '—'} 
            icon={<TimelineIcon />} 
            color="secondary.main"
            subtitle="Gave up after retries"
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 3 }}>
          <MetricCard 
            title="Avg. Delivery Time" 
            value={averageMs === null ? '—' : averageMs < 1000 ? `${Math.round(averageMs)} ms` : `${(averageMs / 1000).toFixed(1)} s`}
            icon={<TrendingUp />} 
            color="primary.light"
            subtitle="Delivered messages only"
          />
        </Grid>

        <Grid size={{ xs: 12, md: 8 }}>
          <motion.div variants={itemVariants}>
            <Card sx={{ p: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom sx={{ mb: 4 }}>
                  Notifications per Day (UTC)
                </Typography>
                <Box sx={{ height: 400 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={trendData}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis 
                        dataKey="name" 
                        axisLine={false} 
                        tickLine={false} 
                        minTickGap={30}
                        tick={{ fill: theme.palette.text.secondary }} 
                        dy={10}
                      />
                      <YAxis 
                        axisLine={false} 
                        tickLine={false} 
                        allowDecimals={false}
                        tick={{ fill: theme.palette.text.secondary }} 
                      />
                      <Tooltip cursor={{ fill: 'rgba(255,255,255,0.05)' }} contentStyle={tooltipStyle} itemStyle={{ color: theme.palette.text.primary }} />
                      <Legend formatter={(name) => <span style={{ color: theme.palette.text.secondary }}>{name}</span>} />
                      <Bar dataKey="delivered" name="Delivered" stackId="day" fill={DELIVERED_COLOR} stroke={theme.palette.background.paper} maxBarSize={24} />
                      <Bar dataKey="undelivered" name="Not delivered" stackId="day" fill={UNDELIVERED_COLOR} stroke={theme.palette.background.paper} maxBarSize={24} />
                    </BarChart>
                  </ResponsiveContainer>
                </Box>
              </CardContent>
            </Card>
          </motion.div>
        </Grid>

        <Grid size={{ xs: 12, md: 4 }}>
          <motion.div variants={itemVariants}>
            <Card sx={{ height: '100%', p: 2 }}>
              <CardContent>
                <Typography variant="h6" gutterBottom sx={{ mb: 4 }}>
                  Delivery Success per Day
                </Typography>
                <Box sx={{ height: 300 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={trendData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                      <CartesianGrid vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="name" axisLine={false} tickLine={false} minTickGap={30} tick={{ fill: theme.palette.text.secondary }} dy={10} />
                      <YAxis domain={[0, 100]} unit="%" width={50} axisLine={false} tickLine={false} tick={{ fill: theme.palette.text.secondary }} />
                      <Tooltip contentStyle={tooltipStyle} itemStyle={{ color: theme.palette.text.primary }} formatter={(value) => [`${value}%`, 'Delivered']} />
                      <Line type="linear" dataKey="rate" stroke={DELIVERED_COLOR} strokeWidth={2} dot={{ r: 4, fill: DELIVERED_COLOR, strokeWidth: 0 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </Box>
                <Typography variant="body2" sx={{ color: 'text.secondary', mt: 2, textAlign: 'center' }}>
                  Days without notifications are left blank.
                </Typography>
              </CardContent>
            </Card>
          </motion.div>
        </Grid>
      </Grid>
    </Box>
  );
};

export default Analytics;