//! PyO3 Python bindings for cquant_py.
//!
//! Python interface:
//!   from cquant_py import CostModel, RiskSnapshot, cost_model_cn, cost_model_us

use std::str::FromStr;

use cquant_portfolio::costs::CostModel;
use cquant_portfolio::risk::RiskSnapshot;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rust_decimal::Decimal;

fn to_dec(value: f64) -> PyResult<Decimal> {
    Decimal::from_str(&value.to_string())
        .map_err(|e| PyValueError::new_err(format!("invalid decimal {value}: {e}")))
}

/// Python-exposed transaction cost model.
#[pyclass(name = "CostModel")]
#[derive(Clone)]
pub struct PyCostModel {
    inner: CostModel,
}

#[pymethods]
impl PyCostModel {
    #[new]
    fn new() -> Self {
        Self { inner: CostModel::for_cn() }
    }

    /// Bilateral commission (float notional in local currency → float result).
    fn commission(&self, notional: f64) -> PyResult<f64> {
        let result = self.inner.commission(to_dec(notional)?);
        Ok(result.to_string().parse::<f64>().unwrap_or(0.0))
    }

    /// Stamp duty (may be 0 for buy on SellOnly markets).
    fn stamp_duty(&self, notional: f64, is_sell: bool) -> PyResult<f64> {
        let result = self.inner.stamp_duty(to_dec(notional)?, is_sell);
        Ok(result.to_string().parse::<f64>().unwrap_or(0.0))
    }

    /// Total cost = commission + stamp_duty + slippage.
    fn total_cost(&self, notional: f64, is_sell: bool) -> PyResult<f64> {
        let result = self.inner.total_cost(to_dec(notional)?, is_sell);
        Ok(result.to_string().parse::<f64>().unwrap_or(0.0))
    }

    fn __repr__(&self) -> String {
        format!(
            "CostModel(market={:?}, commission_rate={}, stamp_duty_side={:?})",
            self.inner.market, self.inner.commission_rate, self.inner.stamp_duty_side,
        )
    }
}

/// Python-exposed portfolio risk snapshot.
#[pyclass(name = "RiskSnapshot")]
#[derive(Clone)]
pub struct PyRiskSnapshot {
    #[pyo3(get)]
    pub gross_leverage: f64,
    #[pyo3(get)]
    pub net_leverage: f64,
    #[pyo3(get)]
    pub drawdown: f64,
    #[pyo3(get)]
    pub var_95: Option<f64>,
}

impl From<RiskSnapshot> for PyRiskSnapshot {
    fn from(s: RiskSnapshot) -> Self {
        Self {
            gross_leverage: s.gross_leverage,
            net_leverage:   s.net_leverage,
            drawdown:       s.drawdown,
            var_95:         s.var_95,
        }
    }
}

#[pyfunction]
fn cost_model_cn() -> PyCostModel {
    PyCostModel { inner: CostModel::for_cn() }
}

#[pyfunction]
fn cost_model_us() -> PyCostModel {
    PyCostModel { inner: CostModel::for_us() }
}

#[pyfunction]
fn cost_model_hk() -> PyCostModel {
    PyCostModel { inner: CostModel::for_hk() }
}

#[pymodule]
fn cquant_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCostModel>()?;
    m.add_class::<PyRiskSnapshot>()?;
    m.add_function(wrap_pyfunction!(cost_model_cn, m)?)?;
    m.add_function(wrap_pyfunction!(cost_model_us, m)?)?;
    m.add_function(wrap_pyfunction!(cost_model_hk, m)?)?;
    Ok(())
}
