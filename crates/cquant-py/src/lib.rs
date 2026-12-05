//! PyO3 Python bindings for cquant_py.
//!
//! Python interface:
//!   from cquant_py import CostModel, RiskSnapshot, cost_model_cn, cost_model_us
//!   from cquant_py import fill_simulate  # R1/R1.5 Rust fill kernel (CQUANT_RUST_FILL=1)

use std::str::FromStr;

use cquant_event_engine::fill_kernel::{
    fill_simulate as fill_simulate_core, FillKernelConfig, PriceMatrices, RawPriceRows,
};
use cquant_portfolio::costs::CostModel;
use cquant_portfolio::risk::RiskSnapshot;
use numpy::PyReadonlyArray1;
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

/// R1/R1.5 Rust fill kernel — bit-exact port of ``AShareFillSimulator``'s
/// day loop (R1) plus the dense-matrix lookup construction (R1.5, the
/// ``_ArrayPriceLookup.build`` port), selected via ``CQUANT_RUST_FILL=1``
/// (see fill_simulator._simulate_rust for the calling convention and
/// python/tests/unit/test_rust_fill_parity.py for the parity contract).
///
/// Data plane (R1.5, raw rows — zero-copy numpy views): weight vectors
/// (int32 epoch-day dates, asset-id strings, float64 weights), the price
/// calendar (sorted-unique int32 epoch days), per-row int32 dates and
/// uint32 Categorical asset codes + the category list, per-field float64
/// value arrays (nulls pre-encoded as NaN) with optional bool null masks,
/// and a JSON config carrying the serialized CostModel rates and the
/// resolved price-limit board parameters. Returns a dict of parallel lists
/// (``fills_*`` / ``snap_*`` keys).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    w_dates, w_assets, w_weights, uniq_dates, row_dates, row_codes, categories,
    open, open_nulls, high, high_nulls, low, low_nulls,
    close, close_nulls, volume, volume_nulls, adj_factor, adj_factor_nulls,
    initial_cash, config_json,
))]
fn fill_simulate<'py>(
    py: Python<'py>,
    w_dates: PyReadonlyArray1<'py, i32>,
    w_assets: Vec<String>,
    w_weights: PyReadonlyArray1<'py, f64>,
    uniq_dates: PyReadonlyArray1<'py, i32>,
    row_dates: PyReadonlyArray1<'py, i32>,
    row_codes: PyReadonlyArray1<'py, u32>,
    categories: Vec<String>,
    open: PyReadonlyArray1<'py, f64>,
    open_nulls: Option<PyReadonlyArray1<'py, bool>>,
    high: PyReadonlyArray1<'py, f64>,
    high_nulls: Option<PyReadonlyArray1<'py, bool>>,
    low: PyReadonlyArray1<'py, f64>,
    low_nulls: Option<PyReadonlyArray1<'py, bool>>,
    close: PyReadonlyArray1<'py, f64>,
    close_nulls: Option<PyReadonlyArray1<'py, bool>>,
    volume: PyReadonlyArray1<'py, f64>,
    volume_nulls: Option<PyReadonlyArray1<'py, bool>>,
    adj_factor: PyReadonlyArray1<'py, f64>,
    adj_factor_nulls: Option<PyReadonlyArray1<'py, bool>>,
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
    macro_rules! mask1 {
        ($arr:expr) => {
            $arr.as_ref().and_then(|a| a.as_slice().ok())
        };
    }

    let raw = RawPriceRows {
        uniq_dates: slice1!(uniq_dates),
        row_dates: slice1!(row_dates),
        row_codes: slice1!(row_codes),
        categories: &categories,
        open: slice1!(open),
        open_nulls: mask1!(open_nulls),
        high: slice1!(high),
        high_nulls: mask1!(high_nulls),
        low: slice1!(low),
        low_nulls: mask1!(low_nulls),
        close: slice1!(close),
        close_nulls: mask1!(close_nulls),
        volume: slice1!(volume),
        volume_nulls: mask1!(volume_nulls),
        adj_factor: slice1!(adj_factor),
        adj_factor_nulls: mask1!(adj_factor_nulls),
    };
    let matrices = PriceMatrices::build(&raw)
        .map_err(|e| PyValueError::new_err(format!("fill_simulate: {e}")))?;

    let input = matrices.input(
        slice1!(w_dates),
        &w_assets,
        slice1!(w_weights),
        initial_cash,
    );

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
