//! Portfolio risk state machine.

use std::collections::HashMap;

use cquant_core::OrderSide;
use cquant_event_engine::{FillEvent, OrderIntent};
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;

/// Result of a pre-trade risk check.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskDecision {
    pub approved:     bool,
    pub approved_qty: Decimal,
    pub reasons:      Vec<String>,
}

/// Point-in-time portfolio risk metrics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RiskSnapshot {
    pub gross_leverage: f64,
    pub net_leverage:   f64,
    pub drawdown:       f64,
    pub var_95:         Option<f64>,
}

/// Abstract risk state machine contract.
pub trait RiskStateMachine {
    fn pre_trade_check(&mut self, intent: &OrderIntent, ts: i64) -> RiskDecision;
    fn apply_fill(&mut self, fill: &FillEvent) -> RiskSnapshot;
    fn snapshot(&self, ts: i64) -> RiskSnapshot;
}

/// Simple position-limit + leverage risk state machine.
#[derive(Debug, Clone)]
pub struct SimpleRiskStateMachine {
    pub max_position_pct:   f64,
    pub max_gross_leverage: f64,
    positions:              HashMap<String, Decimal>,
    nav:                    Decimal,
    peak_nav:               Decimal,
}

impl SimpleRiskStateMachine {
    pub fn new(max_position_pct: f64, max_gross_leverage: f64, initial_nav: Decimal) -> Self {
        Self {
            max_position_pct,
            max_gross_leverage,
            positions: HashMap::new(),
            nav: initial_nav,
            peak_nav: initial_nav,
        }
    }

    fn current_drawdown(&self) -> f64 {
        if self.peak_nav <= Decimal::ZERO {
            return 0.0;
        }
        ((self.nav - self.peak_nav) / self.peak_nav)
            .to_f64()
            .unwrap_or(0.0)
            .min(0.0)
    }
}

impl RiskStateMachine for SimpleRiskStateMachine {
    fn pre_trade_check(&mut self, intent: &OrderIntent, _ts: i64) -> RiskDecision {
        let mut reasons = Vec::new();

        if intent.qty <= Decimal::ZERO {
            reasons.push("qty must be positive".to_string());
            return RiskDecision { approved: false, approved_qty: Decimal::ZERO, reasons };
        }

        let current_qty = self.positions.get(&intent.asset_id).copied().unwrap_or(Decimal::ZERO);
        let signed_delta = match intent.side {
            OrderSide::Buy  =>  intent.qty,
            OrderSide::Sell => -intent.qty,
        };
        let projected_qty = current_qty + signed_delta;
        let nav = self.nav.to_f64().unwrap_or(0.0).abs();

        if nav > f64::EPSILON {
            let proj_pct = projected_qty.abs().to_f64().unwrap_or(0.0) / nav;
            if proj_pct > self.max_position_pct {
                reasons.push(format!(
                    "projected position {proj_pct:.4} exceeds limit {:.4}",
                    self.max_position_pct
                ));
            }

            let gross_units: Decimal =
                self.positions.values().map(|q| q.abs()).sum::<Decimal>()
                - current_qty.abs()
                + projected_qty.abs();
            let proj_leverage = gross_units.to_f64().unwrap_or(0.0) / nav;
            if proj_leverage > self.max_gross_leverage {
                reasons.push(format!(
                    "projected gross leverage {proj_leverage:.4} exceeds limit {:.4}",
                    self.max_gross_leverage
                ));
            }
        }

        RiskDecision {
            approved:     reasons.is_empty(),
            approved_qty: if reasons.is_empty() { intent.qty } else { Decimal::ZERO },
            reasons,
        }
    }

    fn apply_fill(&mut self, fill: &FillEvent) -> RiskSnapshot {
        let signed = match fill.side {
            OrderSide::Buy  =>  fill.qty,
            OrderSide::Sell => -fill.qty,
        };

        {
            let pos = self.positions.entry(fill.asset_id.clone()).or_default();
            *pos += signed;
            if *pos == Decimal::ZERO {
                self.positions.remove(&fill.asset_id);
            }
        }

        self.nav -= fill.commission + fill.stamp_duty + fill.slippage;
        if self.nav > self.peak_nav {
            self.peak_nav = self.nav;
        }

        self.snapshot(0)
    }

    fn snapshot(&self, _ts: i64) -> RiskSnapshot {
        let gross: Decimal = self.positions.values().map(|q| q.abs()).sum();
        let net:   Decimal = self.positions.values().copied().sum();
        let nav = self.nav.to_f64().unwrap_or(0.0).abs();
        let denom = if nav > f64::EPSILON { nav } else { 1.0 };

        RiskSnapshot {
            gross_leverage: gross.to_f64().unwrap_or(0.0) / denom,
            net_leverage:   net.to_f64().unwrap_or(0.0) / denom,
            drawdown:       self.current_drawdown(),
            var_95:         None,
        }
    }
}
