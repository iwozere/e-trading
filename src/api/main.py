#!/usr/bin/env python3
"""
Trading Web UI Backend - FastAPI Application
-------------------------------------------

This is the main FastAPI application for the trading web UI backend.
It provides REST API endpoints and WebSocket communication for managing
the enhanced multi-strategy trading system.

Features:
- Strategy management API (CRUD operations)
- Real-time monitoring with WebSocket
- System administration endpoints
- Authentication and authorization
- Integration with enhanced trading system
"""

import asyncio
import logging
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

if TYPE_CHECKING:
    from src.trading.strategy_manager import StrategyManager as _StrategyManagerT

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer
from fastapi.staticfiles import StaticFiles

# Add project root to path

# -----------------------------------------------------------------------------
# CRITICAL: Path Setup must be at the very top before any src.* imports
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = str(PROJECT_ROOT / "src")

# 1. Ensure PROJECT_ROOT is at the absolute top of the path to prevent
#    shadowing of 'config' by 'src/config'
if sys.path[0] != str(PROJECT_ROOT):
    if str(PROJECT_ROOT) in sys.path:
        sys.path.remove(str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT))

# 2. Aggressively remove SRC_ROOT from path if it was added by uvicorn reload
#    This forces all imports to use 'src.config' etc. via the project root.
if SRC_ROOT in sys.path:
    sys.path.remove(SRC_ROOT)

# -----------------------------------------------------------------------------

# Now we can safely import logger and others
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Sensitive-data log filter — redacts JWT bearer tokens from all log records
# so they never appear in log files even if an exception message carries them.
# ---------------------------------------------------------------------------
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_PASSWORD_RE = re.compile(r'("password"\s*:\s*")[^"]*"', re.IGNORECASE)


class _SensitiveDataFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _JWT_RE.sub("[JWT]", record.msg)
            record.msg = _PASSWORD_RE.sub(r'\1[REDACTED]"', record.msg)
        if record.args:
            try:
                sanitized = tuple(
                    _JWT_RE.sub("[JWT]", a) if isinstance(a, str) else a
                    for a in (record.args if isinstance(record.args, tuple) else (record.args,))
                )
                record.args = sanitized
            except Exception:
                pass
        return True


logging.getLogger().addFilter(_SensitiveDataFilter())

# Make trading system import optional for testing
try:
    from src.trading.strategy_manager import StrategyManager

    TRADING_SYSTEM_AVAILABLE = True
except ImportError as e:
    _logger.warning("Trading system not available: %s", e)
    StrategyManager = None  # type: ignore[assignment,misc]
    TRADING_SYSTEM_AVAILABLE = False
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from src.api.auth import get_current_user, require_trader_or_admin
from src.api.auth_routes import router as auth_router
from src.api.config import settings
from src.api.exceptions import AppError, app_error_handler
from src.api.health_routes import router as health_router
from src.api.internal_routes import router as internal_router
from src.api.jobs_routes import router as jobs_router
from src.api.monitoring_routes import router as monitoring_router
from src.api.notification_routes import router as notification_router
from src.api.rate_limiter import limiter
from src.api.services import (
    StrategyManagementService,
    StrategyOperationError,
    StrategyValidationError,
    SystemMonitoringService,
)
from src.api.services.webui_app_service import webui_app_service
from src.api.signal_ledger_routes import router as signal_ledger_router
from src.api.telegram_routes import router as telegram_router
from src.data.db.models.model_users import User
from src.data.db.services.trading_service import trading_service

# Global strategy manager and service instances
strategy_manager: "_StrategyManagerT | None" = None
strategy_service: StrategyManagementService | None = None
monitoring_service: SystemMonitoringService | None = None
api_heartbeat_manager: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global strategy_manager, strategy_service, monitoring_service, api_heartbeat_manager

    # Startup
    _logger.info("Starting Trading Web UI Backend...")

    # Initialize database
    webui_app_service.init_database()
    _logger.info("Database initialized")

    # Initialize strategy manager if available
    if TRADING_SYSTEM_AVAILABLE and StrategyManager is not None:
        strategy_manager = StrategyManager()

        # Load existing strategies if config exists
        config_file = "config/enhanced_trading/raspberry_pi_multi_strategy.json"
        if Path(config_file).exists():
            await strategy_manager.load_strategies_from_config(config_file)
            _logger.info("Loaded existing strategy configurations")
    else:
        strategy_manager = None
        _logger.warning("Trading system not available - running in API-only mode")

    # Expose manager via app.state so route handlers can access it without
    # importing from main (which would create circular imports).
    app.state.strategy_manager = strategy_manager

    # Initialize strategy service
    strategy_service = StrategyManagementService(strategy_manager)
    _logger.info("Strategy management service initialized")

    # Initialize monitoring service
    monitoring_service = SystemMonitoringService()
    _logger.info("System monitoring service initialized")

    # Initialize heartbeat manager
    _logger.info("Initializing heartbeat manager...")
    try:
        from src.common.heartbeat_manager import HeartbeatManager

        def api_service_health_check():
            """Health check function for API service."""
            try:
                # Check if services are initialized
                strategy_service_healthy = strategy_service is not None
                monitoring_service_healthy = monitoring_service is not None
                trading_system_healthy = TRADING_SYSTEM_AVAILABLE and strategy_manager is not None

                if strategy_service_healthy and monitoring_service_healthy:
                    status = "HEALTHY" if trading_system_healthy else "DEGRADED"
                    error_msg = None if trading_system_healthy else "Trading system not available"

                    return {
                        "status": status,
                        "error_message": error_msg,
                        "metadata": {
                            "strategy_service_initialized": strategy_service_healthy,
                            "monitoring_service_initialized": monitoring_service_healthy,
                            "trading_system_available": TRADING_SYSTEM_AVAILABLE,
                            "strategy_manager_initialized": strategy_manager is not None,
                            "api_port": settings.trading_api_port,
                            "webgui_port": settings.trading_webgui_port,
                        },
                    }
                else:
                    return {
                        "status": "DOWN",
                        "error_message": "Core services not initialized",
                        "metadata": {
                            "strategy_service_initialized": strategy_service_healthy,
                            "monitoring_service_initialized": monitoring_service_healthy,
                            "trading_system_available": TRADING_SYSTEM_AVAILABLE,
                        },
                    }
            except Exception as e:
                return {"status": "DOWN", "error_message": f"Health check failed: {str(e)}"}

        # Create and start heartbeat manager
        api_heartbeat_manager = HeartbeatManager(system="api_service", interval_seconds=30)
        api_heartbeat_manager.set_health_check_function(api_service_health_check)
        api_heartbeat_manager.start_heartbeat()

        _logger.info("Heartbeat manager started for API service")

    except Exception:
        _logger.exception("Failed to initialize heartbeat manager:")

    yield

    # Shutdown
    _logger.info("Shutting down Trading Web UI Backend...")

    # Stop heartbeat
    try:
        if api_heartbeat_manager is not None:
            api_heartbeat_manager.stop_heartbeat()
            _logger.info("Stopped API service heartbeat")
    except Exception:
        _logger.debug("Heartbeat manager was not running at shutdown")

    if strategy_manager:
        await strategy_manager.shutdown()


# Create FastAPI application
app = FastAPI(
    title="Trading Web UI API",
    description="REST API for managing multi-strategy trading system",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore
app.add_exception_handler(AppError, app_error_handler)  # type: ignore

# Configure CORS - origins loaded from CORS_ORIGINS env var (comma-separated)
_cors_origins = settings.cors_origins_list
if "*" in _cors_origins:
    # SECURITY: allow_credentials=True with allow_origins=["*"] lets any origin
    # send credentialed cross-site requests — a browser security violation and a
    # real attack surface.  Fail hard so misconfiguration is caught at startup.
    raise RuntimeError(
        "CORS_ORIGINS must not contain '*' when allow_credentials=True. "
        "Set CORS_ORIGINS to a comma-separated list of explicit allowed origins."
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include authentication routes
app.include_router(auth_router)

# Include health check routes (unified system health monitoring)
app.include_router(health_router)

# Include Telegram bot management routes
app.include_router(telegram_router)

# Include jobs and scheduling routes
app.include_router(jobs_router)

# Include notification management routes
app.include_router(notification_router)

# Include internal routes (system-to-system, localhost only, no auth)
app.include_router(internal_router)

# Include monitoring routes (services health, pipeline execution status)
app.include_router(monitoring_router)

# Include signal ledger routes (pipeline signal scorecard and paper books)
app.include_router(signal_ledger_router)

# Include trading bot management routes
from src.api.trading_bot_routes import router as trading_bot_router

app.include_router(trading_bot_router)


# Add unified analytics endpoints
from src.api.services.unified_analytics_service import unified_analytics_service


@app.get("/api/analytics")
async def get_available_analytics(current_user: User = Depends(get_current_user)):
    """Get information about available analytics methods."""
    try:
        return unified_analytics_service.get_available_analytics()
    except Exception:
        _logger.exception("Error getting available analytics:")
        raise HTTPException(status_code=500, detail="Failed to get available analytics")


@app.get("/api/analytics/dashboard")
async def get_unified_dashboard_data(days: int = 30, current_user: User = Depends(get_current_user)):
    """Get unified dashboard data combining notifications and trading analytics."""
    try:
        if days < 1 or days > 365:
            raise HTTPException(status_code=400, detail="Days must be between 1 and 365")

        dashboard_data = await unified_analytics_service.get_unified_dashboard_data(days=days)
        return dashboard_data
    except HTTPException:
        raise
    except Exception:
        _logger.exception("Error getting unified dashboard data:")
        raise HTTPException(status_code=500, detail="Failed to get unified dashboard data")


@app.get("/api/analytics/pnl")
def get_realized_pnl(days: int = Query(30, ge=1, le=365), current_user: User = Depends(get_current_user)):
    """Get realized bot PnL per UTC day. Admins see every bot, other users only their own."""
    try:
        user_id = None if current_user.role == "admin" else current_user.id
        return {"days": days, "daily": trading_service.get_daily_realized_pnl(days=days, user_id=user_id)}
    except Exception:
        _logger.exception("Error getting realized PnL:")
        raise HTTPException(status_code=500, detail="Failed to get realized PnL")


@app.get("/api/analytics/correlation")
async def get_correlation_analysis(
    notification_metric: str = "success_rate",
    trading_metric: str = "win_rate",
    days: int = 30,
    current_user: User = Depends(get_current_user),
):
    """Analyze correlations between notification and trading metrics."""
    try:
        if days < 1 or days > 365:
            raise HTTPException(status_code=400, detail="Days must be between 1 and 365")

        correlation_data = await unified_analytics_service.get_correlation_analysis(
            notification_metric=notification_metric, trading_metric=trading_metric, days=days
        )
        return correlation_data
    except HTTPException:
        raise
    except Exception:
        _logger.exception("Error getting correlation analysis:")
        raise HTTPException(status_code=500, detail="Failed to get correlation analysis")


# Security
security = HTTPBearer()

# Pydantic models for API
from pydantic import BaseModel, ConfigDict, Field


class StrategyConfig(BaseModel):
    """Strategy configuration model."""

    id: str = Field(..., description="Unique strategy identifier")
    name: str = Field(..., description="Human-readable strategy name")
    enabled: bool = Field(True, description="Whether strategy is enabled")
    symbol: str = Field(..., description="Trading symbol (e.g., BTCUSDT)")
    broker: Dict[str, Any] = Field(..., description="Broker configuration")
    strategy: Dict[str, Any] = Field(..., description="Strategy parameters")
    data: Dict[str, Any] = Field(default_factory=dict, description="Data configuration")
    trading: Dict[str, Any] = Field(default_factory=dict, description="Trading settings")
    risk_management: Dict[str, Any] = Field(default_factory=dict, description="Risk management settings")
    notifications: Dict[str, Any] = Field(default_factory=dict, description="Notification settings")


class StrategyStatus(BaseModel):
    """Strategy status model."""

    instance_id: str
    name: str
    status: str
    uptime_seconds: float
    error_count: int
    last_error: str | None
    broker_type: str | None
    trading_mode: str | None
    symbol: str | None
    strategy_type: str | None


class SystemStatus(BaseModel):
    """System status model."""

    service_name: str
    version: str
    status: str
    uptime_seconds: float
    active_strategies: int
    total_strategies: int
    system_metrics: Dict[str, Any]


class StrategyAction(BaseModel):
    """Strategy action model."""

    action: str = Field(..., description="Action to perform (start, stop, restart)")
    confirm_live_trading: bool = Field(False, description="Confirmation for live trading")


class StrategyParametersBody(BaseModel):
    """Body for strategy parameter update — arbitrary key/value pairs."""

    model_config = ConfigDict(extra="allow")


class ValidateConfigBody(BaseModel):
    """Body for strategy config validation — passes through to strategy service."""

    model_config = ConfigDict(extra="allow")


# Remove old authentication dependency - now using proper JWT auth from auth.py

# API Routes


@app.get("/api/health/legacy")
async def health_check_legacy():
    """
    Legacy health check endpoint (deprecated).

    Use /api/health instead for unified health monitoring.
    """
    return {
        "status": "healthy",
        "timestamp": asyncio.get_event_loop().time(),
        "trading_system_available": TRADING_SYSTEM_AVAILABLE,
        "note": "This endpoint is deprecated. Use /api/health for unified health monitoring.",
    }


@app.get("/api/test-auth")
async def test_auth(current_user: User = Depends(get_current_user)):
    """Test authentication endpoint."""
    return {"message": "Authentication successful", "user": current_user.to_dict()}


# Strategy Management Endpoints


@app.get("/api/strategies", response_model=List[StrategyStatus])
def list_strategies(current_user: User = Depends(get_current_user)):
    """List all configured strategies."""
    try:
        strategies = strategy_service.get_all_strategies_status()  # type: ignore
        return [StrategyStatus(**strategy) for strategy in strategies]
    except Exception:
        _logger.exception("Error listing strategies:")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/strategies", response_model=Dict[str, str])
async def create_strategy(strategy_config: StrategyConfig, current_user: User = Depends(require_trader_or_admin)):
    """Create a new strategy."""
    try:
        # Convert Pydantic model to dict
        config_dict = strategy_config.model_dump()

        # Create strategy using service
        result = await strategy_service.create_strategy(config_dict)  # type: ignore
        return {"message": result["message"], "strategy_id": result["strategy_id"]}

    except StrategyValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except StrategyOperationError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        _logger.exception("Error creating strategy:")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/strategies/{strategy_id}", response_model=StrategyStatus)
def get_strategy(strategy_id: str, current_user: User = Depends(get_current_user)):
    """Get details of a specific strategy."""
    try:
        status = strategy_service.get_strategy_status(strategy_id)  # type: ignore
        if not status:
            raise HTTPException(status_code=404, detail="Strategy not found")

        return StrategyStatus(**status)

    except HTTPException:
        raise
    except Exception:
        _logger.exception("Error getting strategy %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/strategies/{strategy_id}/config", response_model=Dict[str, Any])
def get_strategy_config(strategy_id: str, current_user: User = Depends(require_trader_or_admin)):
    """Get the full configuration of a strategy, for editing."""
    try:
        config = strategy_service.get_strategy_config(strategy_id)  # type: ignore
    except StrategyOperationError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        _logger.exception("Error getting strategy configuration %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")

    if config is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    return config


@app.put("/api/strategies/{strategy_id}", response_model=Dict[str, str])
async def update_strategy(
    strategy_id: str, strategy_config: StrategyConfig, current_user: User = Depends(require_trader_or_admin)
):
    """Update an existing strategy."""
    try:
        # Convert Pydantic model to dict
        config_dict = strategy_config.model_dump()

        # Update strategy using service
        result = await strategy_service.update_strategy(strategy_id, config_dict)  # type: ignore
        return {"message": result["message"], "strategy_id": result["strategy_id"]}

    except StrategyValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except StrategyOperationError as e:
        raise HTTPException(status_code=404 if "not found" in str(e).lower() else 503, detail=str(e))
    except Exception:
        _logger.exception("Error updating strategy %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.delete("/api/strategies/{strategy_id}", response_model=Dict[str, str])
async def delete_strategy(strategy_id: str, current_user: User = Depends(require_trader_or_admin)):
    """Delete a strategy."""
    try:
        # Delete strategy using service
        result = await strategy_service.delete_strategy(strategy_id)  # type: ignore
        return {"message": result["message"], "strategy_id": result["strategy_id"]}

    except StrategyOperationError as e:
        raise HTTPException(status_code=404 if "not found" in str(e).lower() else 400, detail=str(e))
    except Exception:
        _logger.exception("Error deleting strategy %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


# Strategy Lifecycle Endpoints


@app.post("/api/strategies/{strategy_id}/start", response_model=Dict[str, str])
async def start_strategy(
    strategy_id: str, action: StrategyAction, current_user: User = Depends(require_trader_or_admin)
):
    """Start a strategy."""
    try:
        # Start strategy using service
        result = await strategy_service.start_strategy(strategy_id, confirm_live_trading=action.confirm_live_trading)  # type: ignore
        return {"message": result["message"], "strategy_id": result["strategy_id"]}

    except StrategyOperationError as e:
        if "confirmation" in str(e).lower():
            raise HTTPException(status_code=400, detail=str(e))
        elif "not found" in str(e).lower():
            raise HTTPException(status_code=404, detail=str(e))
        else:
            raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        _logger.exception("Error starting strategy %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/strategies/{strategy_id}/stop", response_model=Dict[str, str])
async def stop_strategy(strategy_id: str, current_user: User = Depends(require_trader_or_admin)):
    """Stop a strategy."""
    try:
        # Stop strategy using service
        result = await strategy_service.stop_strategy(strategy_id)  # type: ignore
        return {"message": result["message"], "strategy_id": result["strategy_id"]}

    except StrategyOperationError as e:
        raise HTTPException(status_code=404 if "not found" in str(e).lower() else 503, detail=str(e))
    except Exception:
        _logger.exception("Error stopping strategy %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/strategies/{strategy_id}/restart", response_model=Dict[str, str])
async def restart_strategy(
    strategy_id: str, action: StrategyAction, current_user: User = Depends(require_trader_or_admin)
):
    """Restart a strategy."""
    try:
        # Restart strategy using service
        result = await strategy_service.restart_strategy(strategy_id, confirm_live_trading=action.confirm_live_trading)  # type: ignore
        return {"message": result["message"], "strategy_id": result["strategy_id"]}

    except StrategyOperationError as e:
        if "confirmation" in str(e).lower():
            raise HTTPException(status_code=400, detail=str(e))
        elif "not found" in str(e).lower():
            raise HTTPException(status_code=404, detail=str(e))
        else:
            raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        _logger.exception("Error restarting strategy %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


# System Monitoring Endpoints


@app.get("/api/system/status", response_model=SystemStatus)
def get_system_status(current_user: User = Depends(get_current_user)):
    """Get overall system status."""
    try:
        # Get service status
        service_status_info = strategy_service.get_service_status()  # type: ignore

        # Get real system metrics
        metrics = monitoring_service.get_comprehensive_metrics()  # type: ignore
        system_metrics = {
            "cpu_percent": metrics["cpu"]["usage_percent"],
            "memory_percent": metrics["memory"]["usage_percent"],
            "temperature_c": metrics["temperature"]["average_celsius"] or 0.0,
            "disk_usage_percent": max(
                [disk["usage_percent"] for disk in metrics["disk"]["partitions"].values()], default=0.0
            ),
        }

        return SystemStatus(
            service_name="Enhanced Multi-Strategy Trading System",
            version="2.0.0",
            status="running" if service_status_info["available"] else "unavailable",
            uptime_seconds=metrics.get("uptime_seconds", 0.0),
            active_strategies=service_status_info["active_strategies"],
            total_strategies=service_status_info["total_strategies"],
            system_metrics=system_metrics,
        )

    except Exception:
        _logger.exception("Error getting system status:")
        raise HTTPException(status_code=500, detail="Internal server error")


# Configuration Management Endpoints


# Strategy parameter update endpoint
@app.put("/api/strategies/{strategy_id}/parameters", response_model=Dict[str, Any])
async def update_strategy_parameters(
    strategy_id: str, body: StrategyParametersBody, current_user: User = Depends(require_trader_or_admin)
):
    """Update strategy parameters while running."""
    try:
        parameters = body.model_dump()
        result = await strategy_service.update_strategy_parameters(strategy_id, parameters)  # type: ignore
        return result

    except StrategyOperationError as e:
        raise HTTPException(status_code=404 if "not found" in str(e).lower() else 503, detail=str(e))
    except Exception:
        _logger.exception("Error updating strategy parameters %s:", strategy_id)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/config/templates")
def get_strategy_templates(current_user: User = Depends(get_current_user)):
    """Get available strategy templates."""
    try:
        templates = strategy_service.get_strategy_templates()  # type: ignore
        return {"templates": templates}

    except Exception:
        _logger.exception("Error loading templates:")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/config/validate")
def validate_configuration(body: ValidateConfigBody, current_user: User = Depends(get_current_user)):
    """Validate a strategy configuration."""
    try:
        config = body.model_dump()
        strategy_service.validate_strategy_config(config)  # type: ignore
        return {"valid": True, "errors": []}

    except StrategyValidationError as e:
        return {"valid": False, "errors": [str(e)]}
    except Exception:
        _logger.exception("Error validating configuration:")
        raise HTTPException(status_code=500, detail="Internal server error")


# System monitoring endpoints
@app.get("/api/monitoring/metrics")
def get_system_metrics(current_user: User = Depends(get_current_user)):
    """Get comprehensive system metrics."""
    try:
        metrics = monitoring_service.get_comprehensive_metrics()  # type: ignore
        return metrics
    except Exception:
        _logger.exception("Error getting system metrics:")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/monitoring/alerts")
def get_system_alerts(unacknowledged_only: bool = False, current_user: User = Depends(get_current_user)):
    """Get system alerts."""
    try:
        alerts = monitoring_service.get_alerts(unacknowledged_only)  # type: ignore
        return {"alerts": alerts}
    except Exception:
        _logger.exception("Error getting system alerts:")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/monitoring/alerts/{alert_index}/acknowledge")
def acknowledge_alert(alert_index: int, current_user: User = Depends(require_trader_or_admin)):
    """Acknowledge a system alert."""
    try:
        success = monitoring_service.acknowledge_alert(alert_index)  # type: ignore
        if success:
            return {"message": "Alert acknowledged successfully"}
        else:
            raise HTTPException(status_code=404, detail="Alert not found")
    except HTTPException:
        raise
    except Exception:
        _logger.exception("Error acknowledging alert:")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/monitoring/history")
def get_performance_history(hours: int = 1, current_user: User = Depends(get_current_user)):
    """Get performance history."""
    try:
        if hours < 1 or hours > 24:
            raise HTTPException(status_code=400, detail="Hours must be between 1 and 24")

        history = monitoring_service.get_performance_history(hours)  # type: ignore
        return {"history": history}
    except HTTPException:
        raise
    except Exception:
        _logger.exception("Error getting performance history:")
        raise HTTPException(status_code=500, detail="Internal server error")


# SPA Catch-all: Route all non-API paths to index.html
# CRITICAL: This serves index.html for reloads/direct links to /dashboard, /monitoring etc.
@app.get("/{full_path:path}")
async def catch_all(full_path: str):
    # Skip if it is an API call
    if full_path.startswith("api/"):
        return JSONResponse(status_code=404, content={"detail": "API endpoint not found"})

    # Check if a static file exists (e.g. for assets/...)
    dist_path = (PROJECT_ROOT / "src/web_ui/frontend/dist").resolve()
    local_path = (dist_path / full_path).resolve()
    # Path-aware containment: a string prefix check would accept a sibling such as "dist-old/...".
    if not local_path.is_relative_to(dist_path):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    if local_path.is_file() and local_path.name != "index.html":
        # Vite emits content-hashed asset filenames, so they are immutable and
        # safe to cache aggressively. Everything else (e.g. favicon) is served
        # with default caching.
        if local_path.parent.name == "assets":
            return FileResponse(
                local_path,
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )
        return FileResponse(local_path)

    # Standard SPA behavior: serve index.html for all other paths.
    # index.html must NOT be cached: it references the current hashed bundle, so
    # a stale copy would keep loading an old build (and hide new pages/links)
    # until a hard refresh.
    index_file = dist_path / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    return JSONResponse(status_code=404, content={"detail": "Frontend not found"})


# Mount static files for the React frontend (fallback for root / and static assets)
dist_path = PROJECT_ROOT / "src/web_ui/frontend/dist"
if dist_path.exists():
    _logger.info("Mounting static files from %s", dist_path)
    app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="static")
else:
    _logger.warning("Static files directory not found at %s", dist_path)

if __name__ == "__main__":
    import uvicorn

    # Get port from config, default to 5003 if not set
    port = settings.trading_api_port

    # Run the server
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=settings.api_reload, log_level="info")
