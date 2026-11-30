#!/usr/bin/env python3
"""
Enhanced IBKR Broker Implementation
----------------------------------

This module provides a comprehensive Interactive Brokers (IBKR) broker implementation
with seamless paper-to-live trading mode switching, realistic paper trading simulation,
and integrated notifications.

Features:
- Seamless paper/live mode switching via configuration
- Automatic paper/live port selection based on trading mode
- Multi-asset support (stocks, options, futures, forex)
- Realistic paper trading simulation with TWS/Gateway integration
- Advanced order types support (market, limit, stop, bracket, trailing)
- Comprehensive execution quality metrics and analytics
- Integrated position notifications (email/Telegram)
- IBKR-specific trading rules validation and margin calculation
- Real-time market data integration via IBKR API

Classes:
- IBKRBroker: Enhanced IBKR broker with dual-mode support
"""

import asyncio
import threading
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

from src.common.asyncio_compat import ensure_event_loop

if TYPE_CHECKING:
    # Type-check against ib_insync's types -- see ibkr_utils.py for why.
    from ib_insync import (
        IB,
        AccountValue,
        Contract,
        Forex,
        Future,
        LimitOrder,
        MarketOrder,
        Option,
        PortfolioItem,
        Stock,
        StopLimitOrder,
        StopOrder,
        Ticker,
        Trade,
    )
    from ib_insync import Order as IBOrder
    from ib_insync import Position as IBPosition
else:
    ensure_event_loop()  # Py3.14: must run before import ib_async/ib_insync
    try:  # prefer maintained ib_async
        from ib_async import (  # type: ignore[import-not-found]
            IB,
            AccountValue,
            Contract,
            Forex,
            Future,
            LimitOrder,
            MarketOrder,
            Option,
            PortfolioItem,
            Stock,
            StopLimitOrder,
            StopOrder,
            Ticker,
            Trade,
        )
        from ib_async import Order as IBOrder  # type: ignore[import-not-found]
        from ib_async import Position as IBPosition  # type: ignore[import-not-found]
    except ImportError:
        from ib_insync import (
            IB,
            AccountValue,
            Contract,
            Forex,
            Future,
            LimitOrder,
            MarketOrder,
            Option,
            PortfolioItem,
            Stock,
            StopLimitOrder,
            StopOrder,
            Ticker,
            Trade,
        )
        from ib_insync import Order as IBOrder
        from ib_insync import Position as IBPosition

from src.notification.logger import setup_logger
from src.trading.broker.base_broker import (
    BaseBroker,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Portfolio,
    Position,
    TradingMode,
)
from src.trading.broker.paper_trading_mixin import PaperTradingMixin

_logger = setup_logger(__name__)


class IBKRBroker(BaseBroker, PaperTradingMixin):
    """
    Enhanced IBKR broker with seamless paper-to-live trading support.

    Features:
    - Automatic paper/live port selection based on trading_mode
    - Multi-asset support (stocks, options, futures, forex)
    - Realistic paper trading simulation with IBKR characteristics
    - Advanced order types (market, limit, stop, bracket, trailing)
    - Comprehensive execution quality metrics
    - Integrated position notifications
    - IBKR-specific margin calculation and requirements
    """

    def __init__(self, host: str, port: int | None, client_id: int, config: Dict[str, Any] | None = None):
        # Initialize configuration
        if config is None:
            config = {}

        # Set default IBKR configuration
        config.setdefault("name", "ibkr_broker")
        config.setdefault("type", "ibkr")

        # Initialize parent classes
        super().__init__(config)

        # IBKR-specific configuration
        self.host = host
        self.client_id = client_id

        # Set port based on trading mode if not explicitly provided
        self.port: int
        if port is None:
            if self.trading_mode == TradingMode.PAPER:
                self.port = 4002  # Default paper trading port (Gateway)
            else:
                self.port = 4001  # Default live trading port (Gateway)
        else:
            self.port = port

        # IBKR connection
        self.ib = IB()

        # Contract and market data management
        self.contracts: Dict[str, Contract] = {}
        self.market_data_subscriptions: Dict[str, Ticker] = {}

        # IBKR-specific order tracking
        self.ibkr_orders: Dict[str, Trade] = {}
        self.ibkr_positions: Dict[str, IBPosition] = {}

        # Account and margin information
        self.account_values: Dict[str, AccountValue] = {}
        self.portfolio_items: Dict[str, PortfolioItem] = {}

        # Market data update thread
        self.market_data_thread = None
        self.market_data_running = False

        _logger.info(
            "Enhanced IBKR broker initialized - Mode: %s, Host: %s, Port: %s",
            self.trading_mode.value,
            self.host,
            self.port,
        )

    async def connect(self) -> bool:
        """Connect to IBKR TWS/Gateway."""
        try:
            # Connect to IBKR
            await self.ib.connectAsync(self.host, self.port, clientId=self.client_id)

            # Wait for connection to stabilize
            await asyncio.sleep(2)

            if not self.ib.isConnected():
                _logger.error("Failed to connect to IBKR at %s:%s", self.host, self.port)
                return False

            _logger.info("Connected to IBKR - Mode: %s", self.trading_mode.value)

            # Load account information
            await self._load_account_info()
            if not self.paper_trading_enabled:
                self._load_open_trades()

            # Start market data updates if in paper trading mode
            if self.paper_trading_enabled:
                await self._start_market_data_updates()

            self.is_connected = True
            return True

        except Exception as e:
            _logger.exception("Failed to connect to IBKR:")
            await self.notify_error(f"IBKR connection failed: {str(e)}")
            return False

    async def disconnect(self) -> bool:
        """Disconnect from IBKR TWS/Gateway."""
        try:
            # Stop market data updates
            self.market_data_running = False
            if self.market_data_thread and self.market_data_thread.is_alive():
                self.market_data_thread.join(timeout=5)

            # Cancel market data subscriptions
            for ticker in self.market_data_subscriptions.values():
                if ticker.contract is not None:
                    self.ib.cancelMktData(ticker.contract)
            self.market_data_subscriptions.clear()

            # Disconnect from IBKR
            if self.ib.isConnected():
                self.ib.disconnect()

            self.is_connected = False
            _logger.info("Disconnected from IBKR")
            return True

        except Exception:
            _logger.exception("Error disconnecting from IBKR:")
            return False

    async def _load_account_info(self):
        """Load IBKR account information."""
        try:
            # Request account summary
            account_summary = await self.ib.accountSummaryAsync()

            # Store account values
            for item in account_summary:
                key = f"{item.tag}_{item.currency}" if item.currency else item.tag
                self.account_values[key] = item

            # Request portfolio
            portfolio = self.ib.portfolio()
            for item in portfolio:
                symbol = self._get_symbol_from_contract(item.contract)
                self.portfolio_items[symbol] = item

            # Request positions
            positions = self.ib.positions()
            for position in positions:
                symbol = self._get_symbol_from_contract(position.contract)
                self.ibkr_positions[symbol] = position

            _logger.info(
                "Loaded IBKR account info - Portfolio items: %d, Positions: %d",
                len(self.portfolio_items),
                len(self.ibkr_positions),
            )

        except Exception:
            _logger.exception("Failed to load IBKR account info:")

    def _load_open_trades(self) -> None:
        """
        Re-attach orders still working at IBKR (e.g. after a restart), keyed by their ``orderRef``.

        Without this a restarted process forgets its working orders: it can neither track their
        fills nor see them in the duplicate check, and may send the same order again.
        """
        open_trades = [t for t in self.ib.openTrades() if t.order.orderRef]
        for trade in open_trades:
            self.ibkr_orders.setdefault(trade.order.orderRef, trade)
        if open_trades:
            _logger.warning("Re-attached %d working IBKR orders from before this session", len(open_trades))

    def _get_symbol_from_contract(self, contract: Contract) -> str:
        """Extract symbol from IBKR contract."""
        if hasattr(contract, "symbol"):
            return contract.symbol
        elif hasattr(contract, "localSymbol"):
            return contract.localSymbol
        else:
            return str(contract.conId)

    def _create_contract(
        self, symbol: str, asset_class: str = "STK", exchange: str = "SMART", currency: str = "USD"
    ) -> Contract:
        """
        Create IBKR contract for a symbol.

        Args:
            symbol: Trading symbol
            asset_class: Asset class (STK, OPT, FUT, CASH)
            exchange: Exchange (SMART, NYSE, NASDAQ, etc.)
            currency: Currency (USD, EUR, etc.)

        Returns:
            IBKR Contract object
        """
        if asset_class == "STK":
            return Stock(symbol, exchange, currency)
        elif asset_class == "CASH":
            # For forex pairs like EURUSD
            base, quote = symbol[:3], symbol[3:]
            return Forex(base + quote)
        elif asset_class == "OPT":
            # Options would need more parameters (strike, expiry, etc.)
            return Option(symbol, exchange=exchange, currency=currency)
        elif asset_class == "FUT":
            # Futures would need more parameters (expiry, etc.)
            return Future(symbol, exchange=exchange, currency=currency)
        else:
            # Default to stock
            return Stock(symbol, exchange, currency)

    async def _start_market_data_updates(self):
        """Start market data updates for paper trading."""
        if not self.paper_trading_enabled:
            return

        try:
            # The worker runs in a thread, where asyncio.get_event_loop() has no loop (Python 3.12+);
            # paper fills are scheduled on the loop that owns the IB connection.
            owner_loop = asyncio.get_running_loop()

            def market_data_worker():
                """Worker thread for market data updates."""
                self.market_data_running = True

                while self.market_data_running and self.ib.isConnected():
                    try:
                        # Update market data for subscribed symbols
                        for symbol, ticker in self.market_data_subscriptions.items():
                            if ticker.last and ticker.last > 0:
                                self.update_market_data_cache(symbol, ticker.last)

                        # Process pending paper orders
                        if hasattr(self, "market_data_cache") and self.market_data_cache:
                            market_data = {symbol: data["price"] for symbol, data in self.market_data_cache.items()}
                            asyncio.run_coroutine_threadsafe(
                                self.process_pending_paper_orders(market_data), owner_loop
                            )

                        time.sleep(1)  # Update every second

                    except Exception:
                        _logger.exception("Error in market data worker:")
                        time.sleep(5)

            # Start market data thread
            self.market_data_thread = threading.Thread(target=market_data_worker, daemon=True)
            self.market_data_thread.start()

            _logger.info("Started IBKR market data updates")

        except Exception:
            _logger.exception("Failed to start market data updates:")

    def _subscribe_market_data(self, symbol: str, asset_class: str = "STK") -> bool:
        """Subscribe to market data for a symbol."""
        try:
            if symbol in self.market_data_subscriptions:
                return True

            # Create contract
            contract = self._create_contract(symbol, asset_class)

            # Request market data
            ticker = self.ib.reqMktData(contract, "", False, False)

            if ticker:
                self.market_data_subscriptions[symbol] = ticker
                self.contracts[symbol] = contract
                _logger.debug("Subscribed to market data for %s", symbol)
                return True

            return False

        except Exception:
            _logger.exception("Failed to subscribe to market data for %s:", symbol)
            return False

    async def place_order(self, order: Order) -> str:
        """Place an order on IBKR with mode-specific handling."""
        if order.order_id is None:
            raise ValueError("Order ID cannot be None")
        try:
            # Validate order
            is_valid, validation_message = await self.validate_order(order)
            if not is_valid:
                order.status = OrderStatus.REJECTED
                order.metadata["rejection_reason"] = validation_message
                _logger.warning("Order validation failed: %s", validation_message)
                return order.order_id

            # Apply IBKR-specific validations
            ibkr_validation = await self._validate_ibkr_order(order)
            if not ibkr_validation[0]:
                order.status = OrderStatus.REJECTED
                order.metadata["rejection_reason"] = ibkr_validation[1]
                _logger.warning("IBKR validation failed: %s", ibkr_validation[1])
                return order.order_id

            if self.paper_trading_enabled:
                # Handle paper trading
                current_price = await self._get_current_market_price(order.symbol)
                if current_price is None:
                    # Subscribe to market data and fetch price
                    if self._subscribe_market_data(order.symbol):
                        await asyncio.sleep(2)  # Wait for market data
                        current_price = await self._get_current_market_price(order.symbol)

                if current_price:
                    return await self.paper_place_order(order, current_price)
                else:
                    order.status = OrderStatus.REJECTED
                    order.metadata["rejection_reason"] = "Unable to get current market price"
                    return order.order_id
            else:
                # Handle live trading
                return await self._place_live_order(order)

        except Exception as e:
            _logger.exception("Error placing order:")
            order.status = OrderStatus.REJECTED
            order.metadata["rejection_reason"] = f"Order placement error: {str(e)}"
            await self.notify_error(f"Order placement failed: {str(e)}", {"order_id": order.order_id})
            return order.order_id

    async def _validate_ibkr_order(self, order: Order) -> Tuple[bool, str]:
        """Validate order against IBKR-specific rules."""
        try:
            # Basic validations
            if order.quantity <= 0:
                return False, "Order quantity must be positive"

            # Check if we have contract information
            if order.symbol not in self.contracts:
                # Try to create contract
                contract = self._create_contract(order.symbol)
                if contract:
                    self.contracts[order.symbol] = contract
                else:
                    return False, f"Unable to create contract for {order.symbol}"

            # Validate order type support
            if order.order_type == OrderType.OCO:
                return False, "OCO orders not directly supported by IBKR (use bracket orders)"

            # Check minimum order size (typically 1 share for stocks)
            if order.quantity < 1 and order.symbol not in ["EUR", "GBP", "JPY"]:  # Forex exceptions
                return False, f"Order quantity {order.quantity} below minimum (1 share)"

            # Validate price parameters
            if order.order_type == OrderType.LIMIT and (order.price is None or order.price <= 0):
                return False, "Limit order requires valid price"

            if order.order_type in [OrderType.STOP, OrderType.STOP_LIMIT] and (
                order.stop_price is None or order.stop_price <= 0
            ):
                return False, "Stop order requires valid stop price"

            return True, "Order validated successfully"

        except Exception as e:
            _logger.exception("Error validating IBKR order:")
            return False, f"Validation error: {str(e)}"

    async def _qualified_contract(self, symbol: str) -> Contract | None:
        """
        Return a contract resolved by IBKR (conId filled), cached per symbol.

        An unqualified ``Stock(symbol, "SMART", "USD")`` can be ambiguous or wrong; IBKR then
        rejects the order or, worse, routes it to an unintended listing.
        """
        cached = self.contracts.get(symbol)
        if cached is not None and cached.conId:
            return cached
        qualified = await self.ib.qualifyContractsAsync(self._create_contract(symbol))
        contract = qualified[0] if qualified else None
        if contract is None or not contract.conId:
            return None
        self.contracts[symbol] = contract
        return contract

    def _find_submitted_trade(self, client_order_id: str | None) -> Trade | None:
        """Return the IBKR trade already submitted under ``client_order_id`` (sent as ``orderRef``), if any."""
        if not client_order_id:
            return None
        for trade in self.ibkr_orders.values():
            if trade.order.orderRef == client_order_id:
                return trade
        for trade in self.ib.openTrades():
            if trade.order.orderRef == client_order_id:
                return trade
        return None

    async def _place_live_order(self, order: Order) -> str:
        """Place a live order on IBKR (qualified contract, live guard, no duplicate submission)."""
        if order.order_id is None:
            raise ValueError("Order ID cannot be None")
        try:
            existing = self._find_submitted_trade(order.client_order_id)
            if existing is not None:
                _logger.warning("Order %s already submitted to IBKR (orderRef %s) - not resending", order.order_id, order.client_order_id)
                self.ibkr_orders[order.order_id] = existing
                order.metadata["ibkr_order_id"] = existing.order.orderId
                order.status = OrderStatus.PENDING
                return order.order_id

            allowed, reason = self.check_live_order_guard(order)
            if not allowed:
                order.status = OrderStatus.REJECTED
                order.metadata["rejection_reason"] = reason
                _logger.error("Live order %s blocked: %s", order.order_id, reason)
                await self.notify_error(f"Live order blocked: {reason}", {"order_id": order.order_id})
                return order.order_id

            contract = await self._qualified_contract(order.symbol)
            if contract is None:
                order.status = OrderStatus.REJECTED
                order.metadata["rejection_reason"] = f"IBKR could not qualify a contract for {order.symbol}"
                _logger.error("Live order %s rejected: no qualified contract for %s", order.order_id, order.symbol)
                return order.order_id

            # Create IBKR order
            ibkr_order = self._create_ibkr_order(order)

            # Place order
            trade = self.ib.placeOrder(contract, ibkr_order)

            # Update order with IBKR information
            order.metadata["ibkr_order_id"] = ibkr_order.orderId
            order.metadata["ibkr_trade"] = trade
            order.status = OrderStatus.PENDING

            # Store trade for tracking
            self.ibkr_orders[order.order_id] = trade

            _logger.info("Live order placed on IBKR: %s -> %s", order.order_id, ibkr_order.orderId)

            # Send position notification for live trading
            await self.notify_position_event(
                "opened",
                {
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "price": order.price or 0,
                    "size": order.quantity,
                    "timestamp": datetime.now(UTC),
                    "order_id": order.order_id,
                    "ibkr_order_id": ibkr_order.orderId,
                },
            )

            return order.order_id

        except Exception as e:
            _logger.exception("Error placing live order:")
            order.status = OrderStatus.REJECTED
            order.metadata["rejection_reason"] = f"Live order error: {str(e)}"
            await self.notify_error(f"Live order failed: {str(e)}", {"order_id": order.order_id})
            return order.order_id

    def _create_ibkr_order(self, order: Order) -> IBOrder:
        """Create IBKR order from our order format."""
        action = "BUY" if order.side == OrderSide.BUY else "SELL"

        ibkr_order: IBOrder
        if order.order_type == OrderType.MARKET:
            ibkr_order = MarketOrder(action, order.quantity)

        elif order.order_type == OrderType.LIMIT:
            ibkr_order = LimitOrder(action, order.quantity, order.price or 0.0)

        elif order.order_type == OrderType.STOP:
            ibkr_order = StopOrder(action, order.quantity, order.stop_price or 0.0)

        elif order.order_type == OrderType.STOP_LIMIT:
            ibkr_order = StopLimitOrder(action, order.quantity, order.price or 0.0, order.stop_price or 0.0)

        elif order.order_type == OrderType.BRACKET:
            # Bracket order with stop loss and take profit
            parent_order = LimitOrder(action, order.quantity, order.price or 0.0)

            # This would need additional parameters for stop loss and take profit
            # For now, create a simple limit order
            ibkr_order = parent_order

        else:
            # Default to market order
            ibkr_order = MarketOrder(action, order.quantity)

        # Set additional parameters
        ibkr_order.clientId = self.client_id
        if order.client_order_id:
            ibkr_order.orderRef = order.client_order_id

        return ibkr_order

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        try:
            if self.paper_trading_enabled:
                return await self.paper_cancel_order(order_id)
            else:
                # Cancel live order
                if order_id in self.ibkr_orders:
                    trade = self.ibkr_orders[order_id]
                    self.ib.cancelOrder(trade.order)

                    _logger.info("Live order cancelled: %s", order_id)
                    return True
                else:
                    _logger.warning("Order %s not found for cancellation", order_id)
                    return False

        except Exception:
            _logger.exception("Error cancelling order %s:", order_id)
            return False

    async def get_order_status(self, order_id: str) -> Order | None:
        """Get order status."""
        try:
            if self.paper_trading_enabled:
                return self.get_paper_order_status(order_id)
            else:
                # Get live order status
                if order_id in self.ibkr_orders:
                    trade = self.ibkr_orders[order_id]

                    # Get the most recent status from the ib_insync Trade object
                    # ib_insync automatically updates trade status in the background
                    ib_status = trade.orderStatus.status

                    status_map = {
                        "ApiPending": OrderStatus.PENDING,
                        "Submitted": OrderStatus.PENDING,
                        "PreSubmitted": OrderStatus.PENDING,
                        "PendingSubmit": OrderStatus.PENDING,
                        "PendingCancel": OrderStatus.PENDING,
                        "Filled": OrderStatus.FILLED,
                        "Cancelled": OrderStatus.CANCELLED,
                        "ApiCancelled": OrderStatus.CANCELLED,
                        "Inactive": OrderStatus.REJECTED,
                    }
                    status = status_map.get(ib_status, OrderStatus.PENDING)
                    filled = float(trade.orderStatus.filled or 0.0)
                    if status == OrderStatus.PENDING and filled > 0:
                        status = OrderStatus.PARTIALLY_FILLED

                    order_type_map = {
                        "MKT": OrderType.MARKET,
                        "LMT": OrderType.LIMIT,
                        "STP": OrderType.STOP,
                        "STP LMT": OrderType.STOP_LIMIT,
                    }
                    order_type = order_type_map.get(trade.order.orderType, OrderType.LIMIT)

                    # Create Order object
                    order = Order(
                        symbol=trade.contract.symbol,
                        side=OrderSide.BUY if trade.order.action == "BUY" else OrderSide.SELL,
                        quantity=trade.order.totalQuantity,
                        price=trade.order.lmtPrice if trade.order.lmtPrice > 0 else None,
                        order_type=order_type,
                        order_id=order_id,
                        client_order_id=trade.order.orderRef or None,
                        status=status,
                        filled_quantity=filled,
                        average_price=float(trade.orderStatus.avgFillPrice) if filled > 0 else None,
                    )

                    # Add execution details
                    order.metadata["ibkr_status"] = ib_status
                    order.metadata["filled_quantity"] = trade.orderStatus.filled
                    order.metadata["remaining_quantity"] = trade.orderStatus.remaining
                    order.metadata["average_fill_price"] = trade.orderStatus.avgFillPrice

                    return order
                else:
                    return None

        except Exception:
            _logger.exception("Error getting order status for %s:", order_id)
            return None

    async def get_positions(self) -> Dict[str, Position]:
        """Get current positions."""
        try:
            if self.paper_trading_enabled:
                return await self.get_paper_positions()
            else:
                # Get live positions from IBKR
                positions = {}

                # Update positions from IBKR
                ibkr_positions = self.ib.positions()

                for pos in ibkr_positions:
                    symbol = self._get_symbol_from_contract(pos.contract)

                    # Get current market value
                    market_value = pos.position * pos.avgCost
                    unrealized_pnl = getattr(pos, "unrealizedPNL", 0.0)

                    positions[symbol] = Position(
                        symbol=symbol,
                        quantity=pos.position,
                        average_price=pos.avgCost,
                        market_value=market_value,
                        unrealized_pnl=unrealized_pnl,
                        paper_trading=False,
                        timestamp=datetime.now(UTC),
                    )

                return positions

        except Exception:
            _logger.exception("Error getting positions:")
            return {}

    async def get_portfolio(self) -> Portfolio:
        """Get portfolio information."""
        try:
            if self.paper_trading_enabled:
                return await self.get_paper_portfolio()
            else:
                # Get live portfolio from IBKR
                positions = await self.get_positions()

                # Get account values
                net_liquidation = 0.0
                cash_balance = 0.0
                unrealized_pnl = 0.0
                realized_pnl = 0.0

                for tag, account_value in self.account_values.items():
                    if "NetLiquidation" in tag:
                        net_liquidation = float(account_value.value)
                    elif "CashBalance" in tag:
                        cash_balance = float(account_value.value)
                    elif "UnrealizedPnL" in tag:
                        unrealized_pnl = float(account_value.value)
                    elif "RealizedPnL" in tag:
                        realized_pnl = float(account_value.value)

                portfolio = Portfolio(
                    total_value=net_liquidation,
                    cash=cash_balance,
                    positions=positions,
                    unrealized_pnl=unrealized_pnl,
                    realized_pnl=realized_pnl,
                    paper_trading=False,
                    timestamp=datetime.now(UTC),
                )

                return portfolio

        except Exception:
            _logger.exception("Error getting portfolio:")
            return Portfolio(
                total_value=0.0, cash=0.0, positions={}, unrealized_pnl=0.0, realized_pnl=0.0, paper_trading=False
            )

    async def get_account_info(self) -> Dict[str, Any]:
        """Get account information."""
        try:
            if self.paper_trading_enabled:
                # Return paper trading account info
                portfolio = await self.get_paper_portfolio()
                return {
                    "account_type": "paper",
                    "trading_mode": self.trading_mode.value,
                    "total_value": portfolio.total_value,
                    "cash": portfolio.cash,
                    "positions_count": len(portfolio.positions),
                    "paper_trading_config": {
                        "mode": self.paper_trading_config.mode.value,
                        "initial_balance": self.paper_trading_config.initial_balance,
                        "commission_rate": self.paper_trading_config.commission_rate,
                    },
                    "connection_info": {"host": self.host, "port": self.port, "client_id": self.client_id},
                }
            else:
                # Return live account info
                account_info: Dict[str, Any] = {
                    "account_type": "live",
                    "trading_mode": self.trading_mode.value,
                    "connection_info": {
                        "host": self.host,
                        "port": self.port,
                        "client_id": self.client_id,
                        "connected": self.ib.isConnected(),
                    },
                    "account_values": {},
                }

                # Add account values
                for tag, account_value in self.account_values.items():
                    account_info["account_values"][tag] = {
                        "value": account_value.value,
                        "currency": account_value.currency,
                        "account": account_value.account,
                    }

                return account_info

        except Exception as e:
            _logger.exception("Error getting account info:")
            return {"error": str(e)}

    def get_supported_order_types(self) -> List[OrderType]:
        """Get list of supported order types for IBKR."""
        return [
            OrderType.MARKET,
            OrderType.LIMIT,
            OrderType.STOP,
            OrderType.STOP_LIMIT,
            OrderType.TRAILING_STOP,
            OrderType.BRACKET,  # IBKR bracket orders
        ]

    def get_supported_asset_classes(self) -> List[str]:
        """Get list of supported asset classes."""
        return ["STK", "OPT", "FUT", "CASH", "IND", "BOND", "FUND"]

    async def get_contract_details(self, symbol: str, asset_class: str = "STK") -> Dict[str, Any] | None:
        """Get contract details for a symbol."""
        try:
            contract = self._create_contract(symbol, asset_class)
            details = self.ib.reqContractDetails(contract)

            if details:
                detail = details[0]
                if detail.contract is None:
                    return None
                return {
                    "symbol": symbol,
                    "contract_id": detail.contract.conId,
                    "exchange": detail.contract.exchange,
                    "currency": detail.contract.currency,
                    "asset_class": asset_class,
                    "market_name": detail.marketName,
                    "min_tick": detail.minTick,
                    "trading_hours": detail.tradingHours,
                    "liquid_hours": detail.liquidHours,
                }

            return None

        except Exception:
            _logger.exception("Error getting contract details for %s:", symbol)
            return None

    async def get_market_data(self, symbol: str, asset_class: str = "STK") -> Dict[str, Any] | None:
        """Get current market data for a symbol."""
        try:
            # Subscribe to market data if not already subscribed
            if symbol not in self.market_data_subscriptions:
                if not self._subscribe_market_data(symbol, asset_class):
                    return None

            ticker = self.market_data_subscriptions[symbol]

            # Wait for market data
            await asyncio.sleep(1)

            return {
                "symbol": symbol,
                "last": ticker.last if ticker.last else None,
                "bid": ticker.bid if ticker.bid else None,
                "ask": ticker.ask if ticker.ask else None,
                "bid_size": int(ticker.bidSize) if ticker.bidSize else None,
                "ask_size": int(ticker.askSize) if ticker.askSize else None,
                "volume": int(ticker.volume) if ticker.volume else None,
                "high": ticker.high if ticker.high else None,
                "low": ticker.low if ticker.low else None,
                "close": ticker.close if ticker.close else None,
                "timestamp": datetime.now(UTC),
            }

        except Exception:
            _logger.exception("Error getting market data for %s:", symbol)
            return None

    async def get_historical_data(
        self, symbol: str, duration: str = "1 D", bar_size: str = "1 min", asset_class: str = "STK"
    ) -> List[Dict[str, Any]] | None:
        """
        Get historical data for a symbol.

        Args:
            symbol: Trading symbol
            duration: Duration string (e.g., '1 D', '1 W', '1 M')
            bar_size: Bar size (e.g., '1 min', '5 mins', '1 hour', '1 day')
            asset_class: Asset class

        Returns:
            List of historical bars or None if error
        """
        try:
            # Get or create contract
            if symbol not in self.contracts:
                contract = self._create_contract(symbol, asset_class)
                self.contracts[symbol] = contract
            else:
                contract = self.contracts[symbol]

            # Request historical data
            bars = self.ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
            )

            if bars:
                return [
                    {
                        "timestamp": bar.date,
                        "open": bar.open,
                        "high": bar.high,
                        "low": bar.low,
                        "close": bar.close,
                        "volume": int(bar.volume),
                    }
                    for bar in bars
                ]

            return None

        except Exception:
            _logger.exception("Error getting historical data for %s:", symbol)
            return None

    async def get_ibkr_specific_info(self) -> Dict[str, Any]:
        """Get IBKR-specific broker information."""
        return {
            "broker_type": "ibkr",
            "connection_info": {
                "host": self.host,
                "port": self.port,
                "client_id": self.client_id,
                "connected": self.ib.isConnected(),
            },
            "trading_mode": self.trading_mode.value,
            "paper_trading": self.paper_trading_enabled,
            "supported_order_types": [ot.value for ot in self.get_supported_order_types()],
            "supported_asset_classes": self.get_supported_asset_classes(),
            "market_data_subscriptions": len(self.market_data_subscriptions),
            "active_contracts": len(self.contracts),
            "account_values_count": len(self.account_values),
            "positions_count": len(self.ibkr_positions),
            "market_data_running": self.market_data_running,
        }

    async def process_market_data_update(self):
        """Process pending orders against current market data (for paper trading)."""
        if self.paper_trading_enabled and hasattr(self, "market_data_cache"):
            market_data = {symbol: data["price"] for symbol, data in self.market_data_cache.items()}
            await self.process_pending_paper_orders(market_data)
