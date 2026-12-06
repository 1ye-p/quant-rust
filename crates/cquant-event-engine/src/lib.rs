//! cquant-event-engine — event-driven backtest primitives.
//!
//! R1: [`fill_kernel`] is the bit-exact Rust port of the vectorized engine's
//! A-share fill day loop (parity-gated by python/tests/unit/test_rust_fill_parity.py);
//! the bar/order types below are the (still placeholder) event-engine surface.

pub mod engine_loop;
pub mod fill_kernel;

use cquant_core::{OrderSide, OrderType, Price, Timestamp};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

/// One OHLCV bar event from the market data replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BarEvent {
    pub asset_id:  String,
    pub timestamp: Timestamp,
    pub open:      Price,
    pub high:      Price,
    pub low:       Price,
    pub close:     Price,
    pub volume:    Decimal,
    pub amount:    Decimal,
}

/// A strategy's intent to place an order (before risk checks).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderIntent {
    pub asset_id:    String,
    pub side:        OrderSide,
    pub qty:         Decimal,
    pub order_type:  OrderType,
    pub limit_price: Option<Price>,
}

/// Confirmed fill event from the matching / simulation layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FillEvent {
    pub fill_id:    String,
    pub order_id:   String,
    pub asset_id:   String,
    pub side:       OrderSide,
    pub qty:        Decimal,
    pub price:      Price,
    pub commission: Decimal,
    pub stamp_duty: Decimal,
    pub slippage:   Decimal,
}

/// Strategy callbacks invoked by the event engine.
pub trait EventEngine {
    /// Called on every bar; returns desired order intents.
    fn on_bar(&mut self, bar: &BarEvent) -> Vec<OrderIntent>;
    /// Called after each fill is confirmed.
    fn on_fill(&mut self, fill: &FillEvent);
}

/// Drives a sequence of BarEvents through an EventEngine (placeholder).
#[derive(Debug, Clone, Default)]
pub struct MarketReplay;

impl MarketReplay {
    pub fn replay<E: EventEngine>(&self, engine: &mut E, bars: &[BarEvent]) -> Vec<FillEvent> {
        for bar in bars {
            let _ = engine.on_bar(bar);
        }
        // TODO: Route OrderIntents through risk checks and fill simulation.
        Vec::new()
    }
}
