//! R1 fill kernel — bit-exact Rust port of the A-share fill day loop.
//!
//! Normative oracle: ``python/cquant/backtest_vector/fill_simulator.py``
//! (``AShareFillSimulator._simulate_impl``). Parity is enforced bit-for-bit
//! by ``python/tests/unit/test_rust_fill_parity.py`` plus the rust-path gates
//! in test_perf_equivalence_baseline.py (GA), test_fill_equivalence.py (GB),
//! test_breakout_perf_equivalence.py (GC) and test_participation_gate.py
//! (GAP1). Do not "fix" any quirk documented here without updating the
//! semantic inventory (docs/research/2026-12-02-r0-semantic-inventory.md
//! §1.B) and re-recording the frozen fixtures.
//!
//! Semantics replicated (R0 inventory IDs in brackets):
//!
//! - [S08] sells before buys; sell iterates positions in insertion order,
//!   buy iterates the day's target dict in first-occurrence order
//! - [S09] trigger band ±0.001 (strict compares)
//! - [S10] sizing NAV = pre-sell NAV of the day (do-not-fix quirk)
//! - [S11] buy cash buffer: buy_value = min(target−current, cash×0.98)
//! - [S12] T+1: sellable only when last buy date strictly < today
//! - [S13] lot rounding: int(qty // 100) * 100 (CPython float floordiv)
//! - [S14] participation clip to round_lot(volume × max_volume_pct) and
//!   sqrt slippage 0.001 × sqrt(part/max_pct) above 1% participation,
//!   capped at 1% — computed with a libm ``pow`` call in the same
//!   expression order as CPython's ``**`` (never let LLVM fold to sqrt)
//! - [S15] tradability = market_calendar rules layer semantics as
//!   constructed by AShareFillSimulator: fresh StatusTracker (no ST /
//!   delist data → is_st always False, delist forced-exit unreachable)
//!   and no suspension lookup (suspension is NOT enforced at this layer)
//! - [S16] limit band via detect_limit: change_pct = (close − pre_close) /
//!   pre_close vs ±limit_pct × tolerance (0.99); one-word bar (open ==
//!   close == high == low) ⇒ yizi; any UP/DOWN/YIZI blocks both sides;
//!   board from asset_id code prefix (688 → star, 300/301 → chinext,
//!   else main_board)
//! - [S17] price validity band 0.5 ≤ close/prev_close ≤ 2.0
//! - [S18] prev_close = previous *available* row's close per asset
//!   (computed Python-side by _ArrayPriceLookup, consumed from matrices)
//! - [S20] delisted/absent rows → price 0.0 → NAV contribution zero,
//!   sell unreachable (price ≤ 0 reject)
//! - [S21] volume ≤ 0 rows → participation exemption (no clip, no slip)
//! - [S22] raw_close = price / adj_factor (adj 0 → treated as 1.0)
//! - [S23] costs in Decimal: commission = max(notional × rate, min) and
//!   stamp/slippage quantized 0.01 ROUND_HALF_UP; rates serialized from
//!   the Python CostModel instance
//! - [S25] volume slippage added in float domain on top of Decimal base
//! - [S26] cash: sell cash += notional − total_cost; buy cash −=
//!   notional + total_cost
//! - [S31] duplicated weight rows: last value wins, first position wins
//!
//! Float determinism notes (the parity-critical details):
//!
//! - NAV / gross_exposure aggregate with CPython 3.12+ ``sum()``
//!   semantics = Neumaier compensated summation over positions in
//!   insertion order (``sum()`` switched to Neumaier in 3.12; a naive
//!   running sum diverges by 1 ULP on adversarial orders)
//! - Decimal(notional) parses the shortest round-trip decimal string of
//!   the f64 (Python ``str(float)`` ≡ Rust ``format!("{}", f64)`` digits)
//! - ``x ** 0.5`` is a system-libm ``pow`` call in CPython; mirrored with
//!   an never-inlined ``f64::powf`` so LLVM cannot rewrite it to ``sqrt``
//! - absents (date, asset) cells read as 0.0 for every field, matching
//!   the dense zero-initialised matrices built by ``_ArrayPriceLookup``

use std::collections::HashMap;
use std::str::FromStr;

use rust_decimal::{Decimal, RoundingStrategy};
use serde::Deserialize;

// ---------------------------------------------------------------------------
// Config (JSON contract produced by fill_simulator._simulate_rust)
// ---------------------------------------------------------------------------

/// Transaction cost parameters, serialized from the Python ``CostModel``
/// instance (rates as decimal strings → exact Decimal round-trip).
#[derive(Debug, Clone, Deserialize)]
pub struct CostConfig {
    pub commission_rate: Decimal,
    pub min_commission: Decimal,
    pub stamp_duty_rate: Decimal,
    /// "sell_only" | "both" | "none" (str() of the Python Literal)
    pub stamp_duty_side: String,
    pub slippage_rate: Decimal,
}

/// Price-limit board parameters resolved from the market_calendar config
/// (mirrors CNTradingRules._get_limit_pct fallbacks).
#[derive(Debug, Clone, Deserialize)]
pub struct LimitsConfig {
    pub main_board: f64,
    pub chinext: f64,
    pub star: f64,
    /// Present for interface completeness; ST status is unreachable with a
    /// fresh StatusTracker (S15) so this value is never selected.
    #[allow(dead_code)]
    pub st: f64,
    pub limit_tolerance: f64,
}

/// Kernel configuration (JSON produced Python-side).
#[derive(Debug, Clone, Deserialize)]
pub struct FillKernelConfig {
    /// "daily" only for R1; the enum surface (Daily | Minute | Snapshot) is
    /// reserved so R1.5 can add granularity without re-recording parity.
    granularity: String,
    pub max_volume_pct: f64,
    pub cost: CostConfig,
    pub limits: LimitsConfig,
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

/// Borrowed kernel input — dense row-major matrices [n_dates × n_assets]
/// exactly as built by ``_ArrayPriceLookup`` (Python-side, bit-locked vs
/// the dict oracle by test_fill_equivalence.py).
pub struct FillSimulateInput<'a> {
    /// Weight-row trade dates as epoch days (sorted processing is derived).
    pub w_dates: &'a [i32],
    /// Weight-row asset ids (frame order).
    pub w_assets: &'a [String],
    /// Weight-row target weights (frame order).
    pub w_weights: &'a [f64],
    /// Price calendar dates as epoch days (sorted unique of the prices).
    pub p_dates: &'a [i32],
    /// Asset universe of the price matrices (sorted unique).
    pub asset_ids: &'a [String],
    pub open: &'a [f64],
    pub high: &'a [f64],
    pub low: &'a [f64],
    pub close: &'a [f64],
    pub volume: &'a [f64],
    pub adj_factor: &'a [f64],
    pub prev_close: &'a [f64],
    /// Row presence matrix (kept for interface completeness; absent cells
    /// are already 0.0 across every consumed field).
    #[allow(dead_code)]
    pub present: &'a [bool],
    pub initial_cash: f64,
}

/// Columnar kernel output; converted to the Python dict of lists by the
/// pyo3 binding (keys consumed by ``AShareFillSimulator._simulate_rust``).
#[derive(Debug, Default)]
pub struct KernelOutput {
    pub fills_trade_date: Vec<i32>,
    pub fills_asset_id: Vec<String>,
    pub fills_side: Vec<String>,
    pub fills_qty: Vec<i64>,
    pub fills_price: Vec<f64>,
    pub fills_notional: Vec<f64>,
    pub fills_commission: Vec<f64>,
    pub fills_stamp_duty: Vec<f64>,
    pub fills_slippage: Vec<f64>,
    pub fills_total_cost: Vec<f64>,
    pub fills_raw_close: Vec<f64>,
    pub snap_trade_date: Vec<i32>,
    pub snap_cash: Vec<f64>,
    pub snap_nav: Vec<f64>,
    pub snap_positions_count: Vec<i64>,
    pub snap_gross_exposure: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Float determinism helpers
// ---------------------------------------------------------------------------

/// CPython 3.12+ ``sum()`` over floats: improved Kahan–Babuška (Neumaier)
/// compensated summation. The start value 0(int) → 0.0 folds into the first
/// add exactly, so seeding total = c = 0.0 is bit-equivalent.
#[derive(Debug, Clone, Copy)]
struct NeumaierSum {
    total: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn new() -> Self {
        Self { total: 0.0, comp: 0.0 }
    }

    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.total + x;
        if self.total.abs() >= x.abs() {
            self.comp += (self.total - t) + x;
        } else {
            self.comp += (x - t) + self.total;
        }
        self.total = t;
    }

    #[inline]
    fn finish(&self) -> f64 {
        self.total + self.comp
    }
}

/// CPython ``x ** 0.5`` = libm ``pow(x, 0.5)``. The exponent is routed
/// through ``black_box`` because LLVM instcombine rewrites a literal
/// ``pow(x, 0.5)`` into ``sqrt(x)``, which on this platform's libm differs
/// from ``pow`` by 1 ULP for some inputs (caught by the 5000×250 bench,
/// SSE:004158 2025-03-12). Parity requires the identical libm call CPython
/// makes — never a folded sqrt.
#[inline(never)]
fn pow_half(x: f64) -> f64 {
    let half = std::hint::black_box(0.5f64);
    x.powf(half)
}

/// Lot rounding [S13]: CPython ``int(qty // _LOT_SIZE) * _LOT_SIZE`` where
/// float floordiv = floor(a / b). Truncation is safe (value is integral).
#[inline]
fn round_lot(qty: f64) -> i64 {
    ((qty / 100.0).floor() as i64).wrapping_mul(100)
}

// ---------------------------------------------------------------------------
// Decimal cost helpers [S23]
// ---------------------------------------------------------------------------

fn round2(v: Decimal) -> Decimal {
    // Decimal.quantize(Decimal("0.01"), ROUND_HALF_UP): round half-away-from-
    // zero to 2dp *and* rescale to exactly 2 fractional digits ("5.0" → "5.00";
    // round_dp alone does not pad, which only matters for the string form —
    // the f64 round-trip is value-identical either way).
    let mut d = v.round_dp_with_strategy(2, RoundingStrategy::MidpointAwayFromZero);
    d.rescale(2);
    d
}

/// Decimal(str(notional)): parse the shortest round-trip string of the f64.
fn dec_from_f64(v: f64) -> Result<Decimal, String> {
    Decimal::from_str(&format!("{v}")).map_err(|e| format!("decimal parse of {v}: {e}"))
}

/// float(Decimal): correctly-rounded decimal → f64 via string parse.
fn dec_to_f64(d: Decimal) -> f64 {
    d.to_string().parse::<f64>().unwrap_or(0.0)
}

impl CostConfig {
    /// max(notional × commission_rate, min_commission) quantized 0.01 HALF_UP.
    fn commission(&self, notional: Decimal) -> Decimal {
        let calculated = notional * self.commission_rate;
        // CPython max(a, b) = b if b > a else a
        let chosen = if self.min_commission > calculated { self.min_commission } else { calculated };
        round2(chosen)
    }

    /// Side-gated stamp duty quantized 0.01 HALF_UP.
    fn stamp_duty(&self, notional: Decimal, is_sell: bool) -> Decimal {
        if self.stamp_duty_side == "none" {
            return Decimal::ZERO;
        }
        if self.stamp_duty_side == "sell_only" && !is_sell {
            return Decimal::ZERO;
        }
        round2(notional * self.stamp_duty_rate)
    }

    /// Percentage slippage quantized 0.01 HALF_UP (tick mode is handled at
    /// engine level in Python and never reaches the kernel).
    fn slippage_pct(&self, notional: Decimal) -> Decimal {
        round2(notional * self.slippage_rate)
    }
}

// ---------------------------------------------------------------------------
// Price lookup (dense matrices; absent → 0.0, matching _ArrayPriceLookup)
// ---------------------------------------------------------------------------

struct Lookup<'a> {
    n_assets: usize,
    date_row: HashMap<i32, usize>,
    asset_col: HashMap<&'a str, usize>,
    open: &'a [f64],
    high: &'a [f64],
    low: &'a [f64],
    close: &'a [f64],
    volume: &'a [f64],
    adj_factor: &'a [f64],
    prev_close: &'a [f64],
}

impl<'a> Lookup<'a> {
    fn new(input: &FillSimulateInput<'a>) -> Self {
        let n_assets = input.asset_ids.len();
        let date_row = input.p_dates.iter().enumerate().map(|(i, &d)| (d, i)).collect();
        let asset_col = input.asset_ids.iter().enumerate().map(|(i, a)| (a.as_str(), i)).collect();
        Self {
            n_assets,
            date_row,
            asset_col,
            open: input.open,
            high: input.high,
            low: input.low,
            close: input.close,
            volume: input.volume,
            adj_factor: input.adj_factor,
            prev_close: input.prev_close,
        }
    }

    /// Matrix cell; absent date/asset → 0.0 (dense zero fill semantics).
    #[inline]
    fn cell(&self, mat: &[f64], td: i32, asset: &str) -> f64 {
        match (self.date_row.get(&td), self.asset_col.get(asset)) {
            (Some(&r), Some(&c)) => mat[r * self.n_assets + c],
            _ => 0.0,
        }
    }

    /// Matrix cell by pre-resolved (row, col); row comes from the date map.
    #[inline]
    fn cell_rc(&self, mat: &[f64], rc: Option<(usize, usize)>) -> f64 {
        match rc {
            Some((r, c)) => mat[r * self.n_assets + c],
            None => 0.0,
        }
    }

    /// Resolved (row, col) for a present (date, asset) pair, else None —
    /// the ``lookup.row() is None`` contract of _ArrayPriceLookup.
    #[inline]
    fn row_col(&self, td: i32, asset: &str) -> Option<(usize, usize)> {
        match (self.date_row.get(&td), self.asset_col.get(asset)) {
            (Some(&r), Some(&c)) => Some((r, c)),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Positions [S08/S13]: insertion-ordered map with tombstones
// ---------------------------------------------------------------------------

struct Position {
    asset: String,
    qty: i64,
}

/// Insertion-ordered positions dict. Deletes tombstone (never reorder);
/// re-insertion after a delete appends at the end — CPython dict
/// semantics that the sell iteration order (S08) and NAV summation order
/// depend on.
struct Positions {
    slots: Vec<Option<Position>>,
    index: HashMap<String, usize>,
    live: usize,
}

impl Positions {
    fn new() -> Self {
        Self { slots: Vec::new(), index: HashMap::new(), live: 0 }
    }

    fn get(&self, asset: &str) -> Option<i64> {
        self.index.get(asset).and_then(|&i| self.slots[i].as_ref().map(|p| p.qty))
    }

    /// dict[key] = qty on buy: in-place when live, else append at end.
    fn set(&mut self, asset: &str, qty: i64) {
        match self.index.get(asset) {
            Some(&i) if self.slots[i].is_some() => {
                self.slots[i].as_mut().expect("checked live").qty = qty;
            }
            _ => {
                self.index.insert(asset.to_string(), self.slots.len());
                self.slots.push(Some(Position { asset: asset.to_string(), qty }));
                self.live += 1;
            }
        }
    }

    /// Sell update: qty -= fill; delete the key when ≤ 0 (S13).
    fn apply_sell(&mut self, asset: &str, fill_qty: i64) {
        let i = match self.index.get(asset) {
            Some(&i) if self.slots[i].is_some() => i,
            _ => return,
        };
        let new_qty = self.slots[i].as_ref().expect("checked live").qty - fill_qty;
        if new_qty <= 0 {
            self.slots[i] = None;
            self.live -= 1;
        } else {
            self.slots[i].as_mut().expect("checked live").qty = new_qty;
        }
    }

    fn live_assets(&self) -> Vec<String> {
        self.slots.iter().filter_map(|s| s.as_ref().map(|p| p.asset.clone())).collect()
    }

    fn iter_live(&self) -> impl Iterator<Item = &Position> {
        self.slots.iter().filter_map(|s| s.as_ref())
    }
}

// ---------------------------------------------------------------------------
// Tradability / price validity [S15-S17]
// ---------------------------------------------------------------------------

/// Board code per CNTradingRules._get_board:
/// split(":")[-1] when the id carries an exchange prefix, else chars [2..].
fn board_code(asset_id: &str) -> &str {
    if asset_id.contains(':') {
        asset_id.rsplit(':').next().unwrap_or("")
    } else if asset_id.len() >= 2 && asset_id.is_char_boundary(2) {
        &asset_id[2..]
    } else {
        ""
    }
}

fn limit_pct_for(asset_id: &str, limits: &LimitsConfig) -> f64 {
    let code = board_code(asset_id);
    if code.starts_with("688") {
        limits.star
    } else if code.starts_with("300") || code.starts_with("301") {
        limits.chinext
    } else {
        limits.main_board
    }
}

/// Rules-layer tradability as constructed by AShareFillSimulator (S15):
/// fresh StatusTracker (no ST/delist data) + no suspension lookup, so the
/// only effective gate is detect_limit over the bar.
fn check_tradable(lk: &Lookup, rc: Option<(usize, usize)>, asset: &str, limits: &LimitsConfig) -> bool {
    let (r, c) = match rc {
        Some(rc) => rc,
        // Absent row → bar of zeros → pre_close 0 → detect_limit NONE.
        None => return true,
    };
    let idx = r * lk.n_assets + c;
    let pre_close = lk.prev_close[idx];
    let limit_pct = limit_pct_for(asset, limits);
    if pre_close <= 0.0 || limit_pct <= 0.0 {
        return true; // LimitStatus::NONE
    }
    let close = lk.close[idx];
    let open = lk.open[idx];
    let high = lk.high[idx];
    let low = lk.low[idx];
    let change_pct = (close - pre_close) / pre_close;
    let threshold = limit_pct * limits.limit_tolerance;
    // Any of UP / DOWN / YIZI_UP / YIZI_DOWN blocks (check_tradable maps all
    // four onto non-tradable; buy and sell sides are blocked alike).
    if change_pct >= threshold || change_pct <= -threshold {
        return false;
    }
    // (open == close == high == low) yizi distinction does not change the
    // tradable verdict — only the reason code — so it is not computed.
    let _ = (open, high, low);
    true
}

/// Price validity band [S17]: 0.5 ≤ close/prev_close ≤ 2.0, absent row or
/// non-positive prices → invalid.
fn is_price_valid(lk: &Lookup, rc: Option<(usize, usize)>) -> bool {
    let (r, c) = match rc {
        Some(rc) => rc,
        None => return false,
    };
    let idx = r * lk.n_assets + c;
    let close = lk.close[idx];
    let prev_close = lk.prev_close[idx];
    if prev_close <= 0.0 || close <= 0.0 {
        return false;
    }
    let ratio = close / prev_close;
    // Python `0.5 <= ratio <= 2.0` (NaN compares false in both languages).
    (0.5..=2.0).contains(&ratio)
}

// ---------------------------------------------------------------------------
// Volume participation constraint [S14 / S21]
// ---------------------------------------------------------------------------

fn apply_volume_constraint(qty: i64, volume: f64, max_volume_pct: f64) -> (i64, f64) {
    if volume <= 0.0 || qty <= 0 {
        return (qty, 0.0); // S21: volume ≤ 0 rows are exempt
    }
    // int(volume * max_volume_pct): CPython int() truncates toward zero.
    let max_qty = (volume * max_volume_pct) as i64;
    let max_qty = (max_qty / 100) * 100; // round_lot on an int (floor for ≥ 0)
    if max_qty <= 0 {
        return (0, 0.0);
    }
    let clipped = if max_qty < qty { max_qty } else { qty }; // min(qty, max_qty)
    let participation_rate = clipped as f64 / volume;
    let mut volume_slippage_pct = 0.0;
    if participation_rate > 0.01 {
        // 0.001 * (participation_rate / max_volume_pct) ** 0.5, same op order
        // and same libm pow as CPython; then min(·, 0.01).
        volume_slippage_pct = 0.001 * pow_half(participation_rate / max_volume_pct);
        volume_slippage_pct = if 0.01 < volume_slippage_pct { 0.01 } else { volume_slippage_pct };
    }
    (clipped, volume_slippage_pct)
}

// ---------------------------------------------------------------------------
// Execution [S22 / S23 / S25 / S26]
// ---------------------------------------------------------------------------

struct ExecutedFill {
    qty: i64,
    price: f64,
    notional: f64,
    commission: f64,
    stamp_duty: f64,
    slippage: f64,
    total_cost: f64,
    raw_close: f64,
}

/// Shared body of _execute_sell / _execute_buy (they differ only in the
/// stamp-duty side flag and the recorded side label).
fn execute_fill(
    lk: &Lookup,
    rc: Option<(usize, usize)>,
    qty: i64,
    is_sell: bool,
    cost: &CostConfig,
    max_volume_pct: f64,
) -> Result<Option<ExecutedFill>, String> {
    let price = lk.cell_rc(lk.close, rc);
    if price <= 0.0 || qty <= 0 {
        return Ok(None);
    }
    let volume = lk.cell_rc(lk.volume, rc);
    let (clipped_qty, volume_slippage_pct) = apply_volume_constraint(qty, volume, max_volume_pct);
    if clipped_qty <= 0 {
        return Ok(None);
    }

    let notional = clipped_qty as f64 * price;
    let dec_notional = dec_from_f64(notional)?;
    let commission = dec_to_f64(cost.commission(dec_notional));
    let stamp_duty = dec_to_f64(cost.stamp_duty(dec_notional, is_sell));
    let base_slippage = dec_to_f64(cost.slippage_pct(dec_notional));
    // S25: volume-based slippage stacks in the float domain.
    let volume_slippage = notional * volume_slippage_pct;
    let slippage = base_slippage + volume_slippage;
    let total_cost = commission + stamp_duty + slippage;

    // S22: raw_close = price / adj_factor, with `adj or 1.0` truthiness
    // (0.0 → 1.0; NaN is truthy and then fails the > 0 guard → price).
    let adj = lk.cell_rc(lk.adj_factor, rc);
    let adj = if adj == 0.0 { 1.0 } else { adj };
    let raw_close = if adj > 0.0 { price / adj } else { price };

    Ok(Some(ExecutedFill {
        qty: clipped_qty,
        price,
        notional,
        commission,
        stamp_duty,
        slippage,
        total_cost,
        raw_close,
    }))
}

// ---------------------------------------------------------------------------
// Quantity sizing [S09-S13]
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn calculate_sell_qty(
    lk: &Lookup,
    rc: Option<(usize, usize)>,
    current_qty: i64,
    _current_w: f64, // kept for signature parity with the Python oracle
    target_w: f64,
    nav: f64,
    td: i32,
    asset: &str,
    buy_dates: &HashMap<String, i32>,
    limits: &LimitsConfig,
) -> i64 {
    // S12 T+1: sellable only when the last buy date is strictly before today
    // (no recorded buy → pre-backtest position → unrestricted).
    if let Some(&last_buy) = buy_dates.get(asset) {
        if last_buy >= td {
            return 0;
        }
    }
    // S15/S16 tradability. The delist forced-liquidation branch of the
    // Python oracle is unreachable here (fresh StatusTracker never reports
    // DELISTED), so a non-tradable verdict is a plain reject.
    if !check_tradable(lk, rc, asset, limits) {
        return 0;
    }
    // S17 price validity band.
    if !is_price_valid(lk, rc) {
        return 0;
    }
    let price = lk.cell_rc(lk.close, rc);
    if price <= 0.0 {
        return 0;
    }
    let target_value = target_w * nav;
    let current_value = current_qty as f64 * price;
    let sell_value = current_value - target_value;
    let sell_qty = round_lot(sell_value / price);
    // min(sell_qty, current_qty)
    if sell_qty > current_qty { current_qty } else { sell_qty }
}

#[allow(clippy::too_many_arguments)]
fn calculate_buy_qty(
    lk: &Lookup,
    rc: Option<(usize, usize)>,
    cash: f64,
    nav: f64,
    target_w: f64,
    current_w: f64,
    asset: &str,
    limits: &LimitsConfig,
) -> i64 {
    if !check_tradable(lk, rc, asset, limits) {
        return 0;
    }
    if !is_price_valid(lk, rc) {
        return 0;
    }
    let price = lk.cell_rc(lk.close, rc);
    if price <= 0.0 {
        return 0;
    }
    let target_value = target_w * nav;
    let current_value = current_w * nav;
    // S11: leave a 2% cash buffer; min(a, b) = b if b < a else a.
    let a = target_value - current_value;
    let b = cash * 0.98;
    let buy_value = if b < a { b } else { a };
    let buy_qty = round_lot(buy_value / price);
    // max(buy_qty, 0)
    if buy_qty > 0 { buy_qty } else { 0 }
}

// ---------------------------------------------------------------------------
// NAV [S10 / S20] — Neumaier over positions insertion order
// ---------------------------------------------------------------------------

fn calculate_nav(cash: f64, positions: &Positions, td: i32, lk: &Lookup) -> f64 {
    let mut sum = NeumaierSum::new();
    for p in positions.iter_live() {
        sum.add(p.qty as f64 * lk.cell(lk.close, td, &p.asset));
    }
    cash + sum.finish()
}

// ---------------------------------------------------------------------------
// Day loop
// ---------------------------------------------------------------------------

/// Run the fill kernel. Pure function: no Python callbacks, no globals,
/// no RNG. Errors only on malformed inputs (shape mismatch, unparseable
/// decimal, unsupported granularity).
pub fn fill_simulate(input: &FillSimulateInput<'_>, config: &FillKernelConfig) -> Result<KernelOutput, String> {
    if config.granularity != "daily" {
        return Err(format!(
            "fill_kernel: granularity {:?} not supported yet (R1 = daily; \
             minute/snapshot arrive with R1.5 and the L2 dataset)",
            config.granularity
        ));
    }
    let n = input.w_dates.len();
    if input.w_assets.len() != n || input.w_weights.len() != n {
        return Err(format!(
            "fill_kernel: weights columns misaligned (dates {}, assets {}, weights {})",
            n,
            input.w_assets.len(),
            input.w_weights.len()
        ));
    }
    let n_dates = input.p_dates.len();
    let n_assets = input.asset_ids.len();
    for (name, len) in [
        ("open", input.open.len()),
        ("high", input.high.len()),
        ("low", input.low.len()),
        ("close", input.close.len()),
        ("volume", input.volume.len()),
        ("adj_factor", input.adj_factor.len()),
        ("prev_close", input.prev_close.len()),
        ("present", input.present.len()),
    ] {
        if len != n_dates * n_assets {
            return Err(format!(
                "fill_kernel: matrix {name} has {len} cells, expected {n_dates}×{n_assets}"
            ));
        }
    }

    let lk = Lookup::new(input);
    let mut out = KernelOutput::default();

    // trade_dates = sorted(unique(w_dates)); buckets keep frame row order
    // (Polars filter order → dict insertion order, S08/S27/S31).
    let day_dates: Vec<i32> = {
        let mut d = input.w_dates.to_vec();
        d.sort_unstable();
        d.dedup();
        d
    };
    let day_pos: HashMap<i32, usize> = day_dates.iter().enumerate().map(|(i, &d)| (d, i)).collect();
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); day_dates.len()];
    for (row, &d) in input.w_dates.iter().enumerate() {
        if let Some(&b) = day_pos.get(&d) {
            buckets[b].push(row as u32);
        }
    }

    let mut cash = input.initial_cash;
    let mut positions = Positions::new();
    let mut buy_dates: HashMap<String, i32> = HashMap::new();

    for (bi, &td) in day_dates.iter().enumerate() {
        // Day's target dict [S31]: first-occurrence order, last value wins.
        let bucket = &buckets[bi];
        let mut first_seen: HashMap<&str, usize> = HashMap::with_capacity(bucket.len());
        let mut order_rows: Vec<u32> = Vec::with_capacity(bucket.len());
        let mut vals: Vec<f64> = Vec::with_capacity(bucket.len());
        for &row in bucket {
            let asset = &input.w_assets[row as usize];
            let w = input.w_weights[row as usize];
            match first_seen.get(asset.as_str()) {
                Some(&i) => vals[i] = w,
                None => {
                    first_seen.insert(asset.as_str(), order_rows.len());
                    order_rows.push(row);
                    vals.push(w);
                }
            }
        }

        // S10: pre-sell NAV is the sizing base for both directions.
        let mut nav = calculate_nav(cash, &positions, td, &lk);
        let fills_before_day = out.fills_qty.len();

        // ---- Sells (positions insertion order) ----
        let held = positions.live_assets();
        for asset in &held {
            let qty = match positions.get(asset) {
                Some(q) if q > 0 => q,
                _ => continue,
            };
            let target_w = first_seen.get(asset.as_str()).map(|&i| vals[i]).unwrap_or(0.0);
            let rc = lk.row_col(td, asset);
            let price = lk.cell_rc(lk.close, rc);
            let current_w = if nav > 0.0 { (qty as f64 * price) / nav } else { 0.0 };
            // S09 band: sell when current exceeds target by > 0.001.
            if current_w > target_w + 0.001 {
                let sell_qty = calculate_sell_qty(
                    &lk, rc, qty, current_w, target_w, nav, td, asset,
                    &buy_dates, &config.limits,
                );
                if sell_qty > 0 {
                    if let Some(f) = execute_fill(&lk, rc, sell_qty, true, &config.cost, config.max_volume_pct)? {
                        // S26 cash accounting.
                        cash += f.notional - f.total_cost;
                        positions.apply_sell(asset, f.qty);
                        out.fills_trade_date.push(td);
                        out.fills_asset_id.push(asset.clone());
                        out.fills_side.push("sell".to_string());
                        out.fills_qty.push(f.qty);
                        out.fills_price.push(f.price);
                        out.fills_notional.push(f.notional);
                        out.fills_commission.push(f.commission);
                        out.fills_stamp_duty.push(f.stamp_duty);
                        out.fills_slippage.push(f.slippage);
                        out.fills_total_cost.push(f.total_cost);
                        out.fills_raw_close.push(f.raw_close);
                    }
                }
            }
        }

        // ---- Buys (target dict order) ----
        for (i, &row) in order_rows.iter().enumerate() {
            let asset = &input.w_assets[row as usize];
            let target_w = vals[i];
            if target_w <= 0.0 {
                continue;
            }
            let current_qty = positions.get(asset).unwrap_or(0);
            let rc = lk.row_col(td, asset);
            let price = lk.cell_rc(lk.close, rc);
            let current_w = if nav > 0.0 { (current_qty as f64 * price) / nav } else { 0.0 };
            // S09 band: buy when current is below target by > 0.001.
            if current_w < target_w - 0.001 {
                let buy_qty = calculate_buy_qty(
                    &lk, rc, cash, nav, target_w, current_w, asset, &config.limits,
                );
                if buy_qty > 0 {
                    if let Some(f) = execute_fill(&lk, rc, buy_qty, false, &config.cost, config.max_volume_pct)? {
                        cash -= f.notional + f.total_cost;
                        positions.set(asset, current_qty + f.qty);
                        buy_dates.insert(asset.clone(), td);
                        out.fills_trade_date.push(td);
                        out.fills_asset_id.push(asset.clone());
                        out.fills_side.push("buy".to_string());
                        out.fills_qty.push(f.qty);
                        out.fills_price.push(f.price);
                        out.fills_notional.push(f.notional);
                        out.fills_commission.push(f.commission);
                        out.fills_stamp_duty.push(f.stamp_duty);
                        out.fills_slippage.push(f.slippage);
                        out.fills_total_cost.push(f.total_cost);
                        out.fills_raw_close.push(f.raw_close);
                    }
                }
            }
        }

        // ---- Daily snapshot ----
        // NAV dedupe: recompute only on fill days (state-mutated); on no-fill
        // days the pre-sell value is bitwise-identical to a recompute.
        if out.fills_qty.len() > fills_before_day {
            nav = calculate_nav(cash, &positions, td, &lk);
        }
        let mut gross = NeumaierSum::new();
        for p in positions.iter_live() {
            gross.add(p.qty as f64 * lk.cell(lk.close, td, &p.asset));
        }
        out.snap_trade_date.push(td);
        out.snap_cash.push(cash);
        out.snap_nav.push(nav);
        out.snap_positions_count.push(positions.live as i64);
        out.snap_gross_exposure.push(gross.finish());
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests (unit-level semantics; bit-level parity is enforced Python-side)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> FillKernelConfig {
        FillKernelConfig {
            granularity: "daily".to_string(),
            max_volume_pct: 0.1,
            cost: CostConfig {
                commission_rate: Decimal::from_str("0.0003").unwrap(),
                min_commission: Decimal::from_str("5.0").unwrap(),
                stamp_duty_rate: Decimal::from_str("0.0005").unwrap(),
                stamp_duty_side: "sell_only".to_string(),
                slippage_rate: Decimal::from_str("0.0001").unwrap(),
            },
            limits: LimitsConfig {
                main_board: 0.10,
                chinext: 0.20,
                star: 0.20,
                st: 0.05,
                limit_tolerance: 0.99,
            },
        }
    }

    #[test]
    fn neumaier_matches_cpython_sum() {
        // sum([1e16, 1.0, -1e16]) == 1.0 under Neumaier; naive gives 0.0.
        let mut s = NeumaierSum::new();
        for x in [1e16, 1.0, -1e16] {
            s.add(x);
        }
        assert_eq!(s.finish(), 1.0);
    }

    #[test]
    fn round_lot_floors_like_cpython() {
        assert_eq!(round_lot(50_999.9999), 50_900);
        assert_eq!(round_lot(100.0), 100);
        assert_eq!(round_lot(99.9999), 0);
        assert_eq!(round_lot(-50.0), -100); // floor, not trunc
    }

    #[test]
    fn board_resolution() {
        let c = cfg();
        assert_eq!(limit_pct_for("SSE:600100", &c.limits), 0.10);
        assert_eq!(limit_pct_for("SZSE:300100", &c.limits), 0.20);
        assert_eq!(limit_pct_for("SZSE:301100", &c.limits), 0.20);
        assert_eq!(limit_pct_for("SSE:688100", &c.limits), 0.20);
        assert_eq!(limit_pct_for("SSE:ST0001", &c.limits), 0.10); // no ST branch (S16)
    }

    #[test]
    fn volume_constraint_exempts_zero_volume() {
        let (q, s) = apply_volume_constraint(50_000, 0.0, 0.1);
        assert_eq!((q, s), (50_000, 0.0)); // S21
        let (q, s) = apply_volume_constraint(50_000, 900.0, 0.1);
        assert_eq!((q, s), (0, 0.0)); // round_lot(90) = 0 → reject
        let (q, s) = apply_volume_constraint(50_000, 10_000.0, 0.1);
        assert_eq!(q, 1_000); // clip to round_lot(1000)
        assert!(s > 0.0 && s <= 0.01);
        // Exactly 1% participation: strict > gate keeps slippage off.
        let (_, s) = apply_volume_constraint(100_000, 10_000_000.0, 0.1);
        assert_eq!(s, 0.0);
    }

    #[test]
    fn cost_quantization_half_up() {
        let c = cfg();
        // 100000 × 0.0003 = 30.00
        assert_eq!(c.cost.commission(Decimal::from_str("100000").unwrap()).to_string(), "30.00");
        // Below minimum → 5.00
        assert_eq!(c.cost.commission(Decimal::from_str("1000").unwrap()).to_string(), "5.00");
        // Sell stamp: 100000 × 0.0005 = 50.00; buy side → 0 (sell_only)
        let n = Decimal::from_str("100000").unwrap();
        assert_eq!(c.cost.stamp_duty(n, true), Decimal::from_str("50.00").unwrap());
        assert_eq!(c.cost.stamp_duty(n, false), Decimal::ZERO);
        // Slippage: 100000 × 0.0001 = 10.00
        assert_eq!(c.cost.slippage_pct(n), Decimal::from_str("10.00").unwrap());
    }

    #[test]
    fn granularity_guard() {
        let mut c = cfg();
        c.granularity = "minute".to_string();
        let input = FillSimulateInput {
            w_dates: &[], w_assets: &[], w_weights: &[],
            p_dates: &[], asset_ids: &[],
            open: &[], high: &[], low: &[], close: &[], volume: &[],
            adj_factor: &[], prev_close: &[], present: &[],
            initial_cash: 0.0,
        };
        assert!(fill_simulate(&input, &c).is_err());
    }
}
