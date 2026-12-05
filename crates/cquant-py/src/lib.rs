//! PyO3 Python bindings for cquant_py.
//!
//! Python interface:
//!   from cquant_py import CostModel, RiskSnapshot, cost_model_cn, cost_model_us
//!   from cquant_py import fill_simulate  # R1 Rust fill kernel (CQUANT_RUST_FILL=1)

use std::str::FromStr;

use cquant_event_engine::fill_kernel::{fill_simulate as fill_simulate_core, FillKernelConfig, FillSimulateInput};
use cquant_portfolio::costs::CostModel;
use cquant_portfolio::risk::RiskSnapshot;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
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

/// R1 Rust fill kernel — bit-exact port of ``AShareFillSimulator``'s day
/// loop, selected via ``CQUANT_RUST_FILL=1`` (see
/// fill_simulator._simulate_rust for the calling convention and
/// python/tests/unit/test_rust_fill_parity.py for the parity contract).
///
/// Data plane: numpy int32 epoch-day date vectors, a Python list of asset
/// ids, dense C-contiguous float64 matrices [n_dates × n_assets] (built by
/// ``_ArrayPriceLookup``), and a JSON config carrying the serialized
/// CostModel rates and the resolved price-limit board parameters. Returns
/// a dict of parallel lists (``fills_*`` / ``snap_*`` keys).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn fill_simulate<'py>(
    py: Python<'py>,
    w_dates: PyReadonlyArray1<'py, i32>,
    w_assets: Vec<String>,
    w_weights: PyReadonlyArray1<'py, f64>,
    p_dates: PyReadonlyArray1<'py, i32>,
    asset_ids: Vec<String>,
    open: PyReadonlyArray2<'py, f64>,
    high: PyReadonlyArray2<'py, f64>,
    low: PyReadonlyArray2<'py, f64>,
    close: PyReadonlyArray2<'py, f64>,
    volume: PyReadonlyArray2<'py, f64>,
    adj_factor: PyReadonlyArray2<'py, f64>,
    prev_close: PyReadonlyArray2<'py, f64>,
    present: PyReadonlyArray2<'py, bool>,
    initial_cash: f64,
    config_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let config: FillKernelConfig = serde_json::from_str(config_json).map_err(|e| {
        PyValueError::new_err(format!("fill_simulate: bad config JSON: {e}"))
    })?;

    macro_rules! slice1 {
        ($arr:expr) => {
            $arr.as_slice()
                .map_err(|_| PyValueError::new_err("fill_simulate: 1-D input not contiguous"))?
        };
    }
    macro_rules! slice2 {
        ($arr:expr) => {
            $arr.as_slice()
                .map_err(|_| PyValueError::new_err("fill_simulate: matrix not C-contiguous"))?
        };
    }

    let input = FillSimulateInput {
        w_dates: slice1!(w_dates),
        w_assets: &w_assets,
        w_weights: slice1!(w_weights),
        p_dates: slice1!(p_dates),
        asset_ids: &asset_ids,
        open: slice2!(open),
        high: slice2!(high),
        low: slice2!(low),
        close: slice2!(close),
        volume: slice2!(volume),
        adj_factor: slice2!(adj_factor),
        prev_close: slice2!(prev_close),
        present: slice2!(present),
        initial_cash,
    };

    let out = fill_simulate_core(&input, &config)
        .map_err(|e| PyValueError::new_err(format!("fill_simulate: {e}")))?;

    let d = PyDict::new_bound(py);
    d.set_item("fills_trade_date", out.fills_trade_date)?;
    d.set_item("fills_asset_id", out.fills_asset_id)?;
    d.set_item("fills_side", out.fills_side)?;
    d.set_item("fills_qty", out.fills_qty)?;
    d.set_item("fills_price", out.fills_price)?;
    d.set_item("fills_notional", out.fills_notional)?;
    d.set_item("fills_commission", out.fills_commission)?;
    d.set_item("fills_stamp_duty", out.fills_stamp_duty)?;
    d.set_item("fills_slippage", out.fills_slippage)?;
    d.set_item("fills_total_cost", out.fills_total_cost)?;
    d.set_item("fills_raw_close", out.fills_raw_close)?;
    d.set_item("snap_trade_date", out.snap_trade_date)?;
    d.set_item("snap_cash", out.snap_cash)?;
    d.set_item("snap_nav", out.snap_nav)?;
    d.set_item("snap_positions_count", out.snap_positions_count)?;
    d.set_item("snap_gross_exposure", out.snap_gross_exposure)?;
    Ok(d)
}

#[pymodule]
fn cquant_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCostModel>()?;
    m.add_class::<PyRiskSnapshot>()?;
    m.add_function(wrap_pyfunction!(cost_model_cn, m)?)?;
    m.add_function(wrap_pyfunction!(cost_model_us, m)?)?;
    m.add_function(wrap_pyfunction!(cost_model_hk, m)?)?;
    m.add_function(wrap_pyfunction!(fill_simulate, m)?)?;
    Ok(())
}
