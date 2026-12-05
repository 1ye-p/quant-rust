//! Transaction cost model — must stay in numerical parity with
//! ``python/cquant/backtest_vector/costs.py``.
//!
//! Parity is enforced by ``python/tests/parity/test_cost_parity.py``.

use std::str::FromStr;

use cquant_core::Market;
use rust_decimal::{Decimal, RoundingStrategy};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StampDutySide {
    SellOnly,
    Both,
    None,
}

/// Transaction cost model shared between Python and Rust engines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostModel {
    /// Bilateral commission rate (fraction of notional), e.g. 0.0003.
    pub commission_rate:   Decimal,
    /// Minimum commission per order in local currency.
    pub min_commission:    Decimal,
    /// Stamp duty rate (fraction of notional), e.g. 0.001 for A-share.
    pub stamp_duty_rate:   Decimal,
    pub stamp_duty_side:   StampDutySide,
    /// Slippage rate (fraction of notional).
    pub slippage_rate:     Decimal,
    pub market:            Market,
}

impl Default for CostModel {
    fn default() -> Self { Self::for_cn() }
}

impl CostModel {
    pub fn for_cn() -> Self {
        Self {
            commission_rate:  d("0.0003"),
            min_commission:   d("5.0"),
            stamp_duty_rate:  d("0.0005"),
            stamp_duty_side:  StampDutySide::SellOnly,
            slippage_rate:    d("0.0001"),
            market:           Market::CN,
        }
    }

    pub fn for_us() -> Self {
        Self {
            commission_rate:  d("0.0001"),
            min_commission:   d("1.0"),
            stamp_duty_rate:  Decimal::ZERO,
            stamp_duty_side:  StampDutySide::None,
            slippage_rate:    d("0.0001"),
            market:           Market::US,
        }
    }

    pub fn for_hk() -> Self {
        Self {
            commission_rate:  d("0.0003"),
            min_commission:   d("50.0"),
            stamp_duty_rate:  d("0.0013"),
            stamp_duty_side:  StampDutySide::Both,
            slippage_rate:    d("0.0001"),
            market:           Market::HK,
        }
    }

    /// Bilateral commission for a single order.
    pub fn commission(&self, notional: Decimal) -> Decimal {
        let calculated = notional * self.commission_rate;
        round2(if calculated < self.min_commission { self.min_commission } else { calculated })
    }

    /// Stamp duty for a single order (market-specific side logic).
    pub fn stamp_duty(&self, notional: Decimal, is_sell: bool) -> Decimal {
        match self.stamp_duty_side {
            StampDutySide::None => Decimal::ZERO,
            StampDutySide::SellOnly if !is_sell => Decimal::ZERO,
            _ => round2(notional * self.stamp_duty_rate),
        }
    }

    /// Percentage slippage for a single order.
    pub fn slippage(&self, notional: Decimal) -> Decimal {
        round2(notional * self.slippage_rate)
    }

    /// Total transaction cost = commission + stamp_duty + slippage.
    pub fn total_cost(&self, notional: Decimal, is_sell: bool) -> Decimal {
        self.commission(notional) + self.stamp_duty(notional, is_sell) + self.slippage(notional)
    }
}

fn d(s: &str) -> Decimal {
    Decimal::from_str(s).expect("valid decimal literal")
}

fn round2(v: Decimal) -> Decimal {
    v.round_dp_with_strategy(2, RoundingStrategy::MidpointAwayFromZero)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cn_commission_standard() {
        let m = CostModel::for_cn();
        assert_eq!(m.commission(d("100000")), d("30.00"));
    }

    #[test]
    fn cn_commission_minimum() {
        let m = CostModel::for_cn();
        assert_eq!(m.commission(d("10000")), d("5.00"));
    }

    #[test]
    fn cn_stamp_duty_sell() {
        let m = CostModel::for_cn();
        // 2023-08-28 halving: 0.05% sell-side (parity with python costs.py)
        assert_eq!(m.stamp_duty(d("100000"), true), d("50.00"));
    }

    #[test]
    fn cn_no_stamp_duty_buy() {
        let m = CostModel::for_cn();
        assert_eq!(m.stamp_duty(d("100000"), false), Decimal::ZERO);
    }

    #[test]
    fn cn_total_cost_sell() {
        let m = CostModel::for_cn();
        assert_eq!(m.total_cost(d("100000"), true), d("90.00"));
    }

    #[test]
    fn cn_total_cost_buy() {
        let m = CostModel::for_cn();
        assert_eq!(m.total_cost(d("100000"), false), d("40.00"));
    }

    #[test]
    fn us_no_stamp_duty() {
        let m = CostModel::for_us();
        assert_eq!(m.stamp_duty(d("100000"), true), Decimal::ZERO);
    }

    #[test]
    fn hk_both_sides_stamp_duty() {
        let m = CostModel::for_hk();
        assert!(m.stamp_duty(d("100000"), true) > Decimal::ZERO);
        assert!(m.stamp_duty(d("100000"), false) > Decimal::ZERO);
    }
}
