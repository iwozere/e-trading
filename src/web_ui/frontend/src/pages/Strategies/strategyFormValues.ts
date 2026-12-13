import type { StrategyConfig } from '../../api/tradingApi';
import type { StrategyFormData } from './StrategyForm';

type Dict = Record<string, any>;

const isDict = (value: unknown): value is Dict =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

/** Merge `over` into a copy of `base`; keys missing from `over` keep the value of `base`. */
const merge = (base: Dict, over: Dict): Dict => {
  const result: Dict = { ...base };
  Object.entries(over).forEach(([key, value]) => {
    if (value === undefined) return;
    result[key] = isDict(value) && isDict(result[key]) ? merge(result[key], value) : value;
  });
  return result;
};

/**
 * Fill the form from a saved configuration.
 *
 * Saved bots keep some settings under other keys than the form does. Those are read from there,
 * because a form default in their place would change how the bot trades once it is saved.
 */
export const toFormValues = (saved: StrategyConfig, defaults: StrategyFormData): StrategyFormData => {
  const config: Dict = saved;
  const values = merge(defaults, config);
  const logic = config.strategy?.parameters ?? {};

  values.symbol = config.symbol ?? config.overrides?.symbol ?? config.data?.symbol ?? '';
  values.broker.paper_trading_config = config.broker?.paper_trading_config;
  // The bot treats a missing notification switch as off
  Object.keys(defaults.notifications).forEach((key) => {
    values.notifications[key] = config.notifications?.[key] ?? false;
  });
  values.strategy.parameters.position_size =
    logic.position_size ?? config.trading?.position_size ?? defaults.strategy.parameters.position_size;
  values.strategy.parameters.entry_logic = logic.entry_logic ?? defaults.strategy.parameters.entry_logic;
  values.strategy.parameters.exit_logic = logic.exit_logic ?? defaults.strategy.parameters.exit_logic;
  values.risk_management.max_position_size =
    config.risk_management?.max_position_size ??
    config.risk_management?.max_position_size_usd ??
    defaults.risk_management.max_position_size;

  return values as StrategyFormData;
};

/** Build the configuration to send; when editing, settings the form doesn't show are kept. */
export const toStrategyConfig = (data: StrategyFormData, saved?: StrategyConfig): StrategyConfig => {
  const previous: Dict = saved ?? {};
  const config = merge(previous, data);

  config.broker.name = data.broker.name?.trim() || `${data.id}_broker`;
  // Replaced as a whole: merging would leave the parameters of the previous mixin behind
  config.strategy.parameters.entry_logic = data.strategy.parameters.entry_logic;
  config.strategy.parameters.exit_logic = data.strategy.parameters.exit_logic;

  // Keep the other places a saved bot stores the same setting in step
  if (previous.overrides?.symbol !== undefined) config.overrides.symbol = data.symbol;
  if (previous.data?.symbol !== undefined) config.data.symbol = data.symbol;
  if (previous.trading?.position_size !== undefined) {
    config.trading.position_size = data.strategy.parameters.position_size;
  }
  if (previous.risk_management?.max_position_size_usd !== undefined) {
    config.risk_management.max_position_size_usd = data.risk_management.max_position_size;
  }
  return config as StrategyConfig;
};

/** List validation problems as "field: message" lines. */
export const describeErrors = (errors: object, path: string[] = []): string[] =>
  Object.entries(errors).flatMap(([key, value]) => {
    if (!isDict(value) || key === 'ref') return [];
    if (typeof value.message === 'string') {
      const field = [...path, key].join(' ').replace(/_/g, ' ');
      return [`${field}: ${value.message}`];
    }
    return describeErrors(value, [...path, key]);
  });
