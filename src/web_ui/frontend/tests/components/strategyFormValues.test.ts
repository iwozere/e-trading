import { describe, expect, it } from 'vitest';
import type { StrategyConfig } from '../../src/api/tradingApi';
import type { StrategyFormData } from '../../src/pages/Strategies/StrategyForm';
import { describeErrors, toFormValues, toStrategyConfig } from '../../src/pages/Strategies/strategyFormValues';

const defaults: StrategyFormData = {
  id: '', name: '', symbol: '', enabled: true,
  broker: { type: 'binance', trading_mode: 'paper', name: '', cash: 10000 },
  strategy: {
    type: 'CustomStrategy',
    parameters: {
      entry_logic: { name: 'RSIBBVolumeEntryMixin', params: { e_rsi_period: 14 } },
      exit_logic: { name: 'ATRExitMixin', params: { x_atr_period: 14 } },
      position_size: 0.1,
    },
  },
  risk_management: { max_position_size: 1000, stop_loss_pct: 3, take_profit_pct: 6, max_daily_loss: 200, max_daily_trades: 5 },
  notifications: { position_opened: true, position_closed: true, email_enabled: false, telegram_enabled: true, error_notifications: true },
};

const saved = {
  bot_id: 'live1', id: 'live1', name: 'Live', enabled: false,
  broker: { type: 'binance', trading_mode: 'live', name: 'live1_broker', cash: 1000, extra: 'kept' },
  strategy: {
    type: 'CustomStrategy',
    parameters: {
      entry_logic: { name: 'RSIBBVolumeEntryMixin', params: { e_rsi_oversold: 25 } },
      exit_logic: { name: 'ATRExitMixin', params: { x_sl_multiplier: 2 } },
    },
  },
  risk_management: { max_position_size_usd: 200, stop_loss_pct: 2, take_profit_pct: 4, max_daily_loss: 50, max_daily_trades: 3 },
  notifications: { telegram_enabled: true },
  overrides: { symbol: 'BTCUSDT' },
  trading: { position_size: 0.05, max_positions: 1 },
} as unknown as StrategyConfig;

describe('strategy form values', () => {
  it('names the broker after the strategy when no name is given', () => {
    const config = toStrategyConfig({ ...defaults, id: 'rsi1' });
    expect(config.broker.name).toBe('rsi1_broker');
  });

  it('loads settings of a saved bot instead of form defaults', () => {
    const values = toFormValues(saved, defaults);
    expect(values.symbol).toBe('BTCUSDT');
    expect(values.strategy.parameters.position_size).toBe(0.05);
    expect(values.risk_management.max_position_size).toBe(200);
    expect(values.strategy.parameters.entry_logic.params).toEqual({ e_rsi_oversold: 25 });
    expect(values.notifications.position_opened).toBe(false);
    expect(values.broker.paper_trading_config).toBeUndefined();
  });

  it('keeps hidden settings and keeps duplicated ones in step when saving', () => {
    const values = toFormValues(saved, defaults);
    values.symbol = 'ETHUSDT';
    values.strategy.parameters.position_size = 0.02;
    values.strategy.parameters.exit_logic = { name: 'TimeBasedExitMixin', params: { x_max: 5 } };
    const config: any = toStrategyConfig(values, saved);
    expect(config.broker.extra).toBe('kept');
    expect(config.overrides.symbol).toBe('ETHUSDT');
    expect(config.trading).toEqual({ position_size: 0.02, max_positions: 1 });
    expect(config.risk_management.max_position_size_usd).toBe(200);
    expect(config.strategy.parameters.exit_logic.params).toEqual({ x_max: 5 });
    expect((saved as any).overrides.symbol).toBe('BTCUSDT');
  });

  it('describes nested errors', () => {
    expect(describeErrors({ id: { message: 'Required' }, risk_management: { max_daily_loss: { message: 'Too small' } } }))
      .toEqual(['id: Required', 'risk management max daily loss: Too small']);
  });
});
