pub mod costs;
pub mod risk;

pub use costs::{CostModel, StampDutySide};
pub use risk::{RiskDecision, RiskSnapshot, RiskStateMachine, SimpleRiskStateMachine};

use std::collections::HashMap;

use cquant_core::OrderSide;
use cquant_event_engine::FillEvent;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

/// Single asset position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub asset_id:  String,
    pub qty:       Decimal,
    pub avg_price: Decimal,
}

/// Full portfolio state snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioSnapshot {
    pub cash:      Decimal,
    pub positions: HashMap<String, Position>,
}

/// Portfolio state machine: tracks cash and positions after fills.
#[derive(Debug, Clone)]
pub struct PortfolioStateMachine {
    pub cash:      Decimal,
    pub positions: HashMap<String, Position>,
}

impl PortfolioStateMachine {
    pub fn new(initial_cash: Decimal) -> Self {
        Self { cash: initial_cash, positions: HashMap::new() }
    }

    pub fn apply_fill(&mut self, fill: &FillEvent) -> PortfolioSnapshot {
        let notional   = fill.qty * fill.price;
        let total_cost = fill.commission + fill.stamp_duty + fill.slippage;

        let mut remove = false;
        {
            let entry = self.positions.entry(fill.asset_id.clone()).or_insert_with(|| Position {
                asset_id:  fill.asset_id.clone(),
                qty:       Decimal::ZERO,
                avg_price: fill.price,
            });

            match fill.side {
                OrderSide::Buy => {
                    let new_qty = entry.qty + fill.qty;
                    entry.avg_price = if new_qty > Decimal::ZERO {
                        (entry.avg_price * entry.qty + fill.price * fill.qty) / new_qty
                    } else {
                        fill.price
                    };
                    entry.qty = new_qty;
                    self.cash -= notional + total_cost;
                }
                OrderSide::Sell => {
                    entry.qty -= fill.qty;
                    self.cash += notional - total_cost;
                    remove = entry.qty == Decimal::ZERO;
                }
            }
        }
        if remove {
            self.positions.remove(&fill.asset_id);
        }
        self.snapshot()
    }

    pub fn snapshot(&self) -> PortfolioSnapshot {
        PortfolioSnapshot { cash: self.cash, positions: self.positions.clone() }
    }
}
