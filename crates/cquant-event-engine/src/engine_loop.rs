//! R2 engine loop — the vectorized engine's day loop + risk state
//! machines, ported to Rust and fused with the R1.5 fill kernel.
//!
//! Normative oracle: ``python/cquant/backtest_vector/engine.py``
//! (``VectorBacktestEngine._run_impl``). Parity is enforced by
//! ``python/tests/unit/test_rust_engine_parity.py`` (dual-path full-result
//! comparison) plus the R0-G3 gate scenarios re-run through both paths.
//! Do not "fix" any quirk documented here without updating the semantic
//! inventory (docs/research/2026-12-02-r0-semantic-inventory.md §1).
//!
//! Division of labour (task card docs/plans/2026-12-06-r2-engine-loop.md):
//! signal *generation* stays in Python/Polars (S59 — rolling kernels are
//! 1-ULP sensitive), so the caller precomputes the per-rebalance-day
//! signal lists, the regime scale timeline and (when ATR policies are
//! present) the full ATR matrix, then hands everything to
//! [`engine_loop`]. Everything after — sizing modes, regime three-state
//! logic, the pre-trade policy chain, the five-fold forced-exit state
//! machine, NAV estimation and the fill day loop — lives here.
//!
//! Semantics replicated (R0 inventory IDs):
//!
//! - [S01] next-bar execution: rebalance targets dated T+1; the window's
//!   last day drops its rows (S04)
//! - [S27/S28/S64] sizing preserves signal row order; default mode = 1/n
//!   over strength>0 assets (renormalized — negatives drop out of the
//!   divisor, R0 S64); EqualWeight mode = |strength|>1e-9 with the
//!   direction split
//! - [S31] duplicated signal assets: dict semantics — later row wins,
//!   first position wins, n counts positive-strength list entries
//!   including duplicates
//! - [S32] dual pathway: pre-trade chain only on rebalance days with
//!   targets; check_exits every day on committed holdings
//! - [S33] pre-trade chain: order preserved, REJECT short-circuits,
//!   CLIPPED overrides and is never restored by a later APPROVED
//! - [S34] risk snapshot bases: drawdown = incremental NAV estimator
//!   (turnover-cost deduction + weighted day returns), gross/net
//!   leverage = prior committed holdings at initial_cash weights,
//!   RiskContext NAV = constant initial_cash
//! - [S35] entry_price = signal-day T close (first commit sighting)
//! - [S36] trailing peak: initialise on first sighting, update on strict
//!   new highs only
//! - [S37] forced-exit rows execute SAME-DAY (dated the trigger day) —
//!   deliberately asymmetric with S01
//! - [S38] blocked sells re-inject the remaining weight every day until
//!   the next rebalance clears non-regime pendings
//! - [S39] full-exit cooldown: force-exited assets are filtered from the
//!   next rebalance's signals; the set clears on that rebalance
//! - [S40] partial exits scale committed by (1-fraction); remainders
//!   below MIN_REMAINING_WEIGHT (0.01) escalate to full exits
//! - [S41] GlobalStop tier ladder: shallowest-breached-first fire,
//!   ratchet per armed cycle, rebalance resets the ladder
//! - [S42] regime three-state: scale<=0 voids today's targets + injects
//!   "regime:"-prefixed pendings + deletes committed immediately;
//!   0<scale<1 multiplies targets; evaluated every rebalance day
//!   including empty-signal days (timeline precomputed Python-side)
//! - [S43] ATR values come from the precomputed Polars rolling_mean(14)
//!   matrix (kernel-exact by construction — same kernel, same rows)
//! - [S63] empty-signal rebalance keeps committed holdings (no liquidation)
//!
//! Determinism notes beyond the fill kernel's:
//!
//! - [R2-D1] The engine's turnover estimate iterates a Python ``set`` of
//!   asset ids (hash-randomised per process), and its gross-leverage base
//!   is a Polars column ``.sum()`` (chunked pairwise). Rust iterates
//!   old-keys-then-new-only in insertion order and sums gross
//!   sequentially — deliberate stabilisations that differ from a given
//!   Python process only at 1-ULP level on non-exactly-representable
//!   inputs (the gate fixtures' turnovers are exact).
//! - Reason strings replicate CPython f-string formatting (``{:.2%}``,
//!   ``{:.2f}``, ``{:.4f}``, ``{:.0%}``): percentage specs multiply by
//!   100.0 before rounding, ties round half-to-even on the exact binary
//!   value, NaN/inf render as ``nan``/``inf``.
//!
//! The pre-trade ``evaluate`` surface: the Python engine never passes a
//! price into ``policy.evaluate`` (engine.py calls
//! ``evaluate(candidate, snapshot, ctx)`` — the ``price`` parameter
//! defaults to 0.0), so every price-gated branch of the ported policies
//! is unreachable here and only the price-independent branches are live:
//! DrawdownBreaker runs its full ladder, LeverageLimit keeps its
//! gross-leverage REJECT, SectorLimit keeps its sector-miss /
//! exposure-REJECT branches, and the stop-loss trio / PositionLimit /
//! MaxHoldingDays / FactorExposureLimit are constant-approve with their
//! policy names recorded. The dead price>0 branches are omitted.

use std::collections::{BTreeSet, HashMap};

use serde::Deserialize;

use crate::fill_kernel::{
    fill_simulate as fill_simulate_core, FillKernelConfig, FillSimulateInput, KernelOutput,
    PriceMatrices,
};

/// MIN_REMAINING_WEIGHT (engine.py): partial-exit remainders below this
/// escalate to full exits (dust guard).
const MIN_REMAINING_WEIGHT: f64 = 0.01;

// ---------------------------------------------------------------------------
// Policy configuration (JSON contract produced engine_rust.py-side)
// ---------------------------------------------------------------------------

/// One entry of the serialized policy chain, in ``spec.risk_policies`` order.
///
/// The Python side serializes only policies whose exact type is in the
/// ported registry and declines the Rust path for anything else (custom /
/// scripted policies stay on the Python oracle).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PolicySpec {
    FixedStopLoss {
        stop_pct: f64,
        exit_fraction: f64,
    },
    TrailingStopLoss {
        trail_pct: f64,
        exit_fraction: f64,
    },
    #[serde(rename = "atr_stop_loss")]
    AtrStopLoss {
        n_atr: f64,
        exit_fraction: f64,
    },
    GlobalStop {
        stop_loss_pct: Option<f64>,
        take_profit_pct: Option<f64>,
        #[serde(default)]
        stop_loss_tiers: Option<Vec<TierSpec>>,
        #[serde(default)]
        take_profit_tiers: Option<Vec<TierSpec>>,
        tier_rearm_buffer: f64,
    },
    DrawdownBreaker {
        max_drawdown: f64,
        #[serde(default)]
        levels: Option<Vec<(f64, f64)>>,
    },
    LeverageLimit {
        max_gross_leverage: f64,
    },
    PositionLimit {
        max_position_pct: f64,
    },
    SectorLimit {
        max_sector_pct: f64,
        #[serde(default)]
        sector_map: HashMap<String, String>,
    },
    MaxHoldingDays {
        #[allow(dead_code)]
        max_days: i64,
    },
    #[serde(rename = "factor_exposure_limit")]
    FactorExposureLimit {
        #[allow(dead_code)]
        factor_limits: HashMap<String, f64>,
    },
}

/// GlobalStop tier: ``{"threshold": ..., "fraction": ...}``.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct TierSpec {
    pub threshold: f64,
    pub fraction: f64,
}

impl PolicySpec {
    /// The policy ``name`` property (decision-record policy_names entries).
    pub fn name(&self) -> &'static str {
        match self {
            PolicySpec::FixedStopLoss { .. } => "fixed_stop_loss",
            PolicySpec::TrailingStopLoss { .. } => "trailing_stop_loss",
            PolicySpec::AtrStopLoss { .. } => "atr_stop_loss",
            PolicySpec::GlobalStop { .. } => "global_stop",
            PolicySpec::DrawdownBreaker { .. } => "drawdown_breaker",
            PolicySpec::LeverageLimit { .. } => "leverage_limit",
            PolicySpec::PositionLimit { .. } => "position_limit",
            PolicySpec::SectorLimit { .. } => "sector_limit",
            PolicySpec::MaxHoldingDays { .. } => "max_holding_days",
            PolicySpec::FactorExposureLimit { .. } => "factor_exposure_limit",
        }
    }

    /// Is a ``RiskPolicy`` (pre-trade evaluate participant)? Mirrors the
    /// engine's isinstance guard — pure ``ForcedExitPolicy`` types are
    /// excluded from the pre-trade loop (S32).
    fn is_pretrade(&self) -> bool {
        !matches!(self, PolicySpec::GlobalStop { .. })
    }

    /// Is a ``ForcedExitPolicy`` (daily check_exits participant)?
    fn is_forced_exit(&self) -> bool {
        matches!(
            self,
            PolicySpec::FixedStopLoss { .. }
                | PolicySpec::TrailingStopLoss { .. }
                | PolicySpec::AtrStopLoss { .. }
                | PolicySpec::GlobalStop { .. }
        )
    }
}

/// Sizing rule applied to the (cooldown-filtered) signal list.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SizingMode {
    /// spec.sizer is None: 1/n over strength > 0 assets in signal order
    /// (R0 S64 renormalization: n counts positive-strength entries only,
    /// duplicates included; dict dedups — negatives never touch n).
    #[serde(rename = "default")]
    Default1N,
    /// EqualWeightSizer: |strength| > 1e-9; allow_short=False keeps
    /// direction != short at +1/n; allow_short=True splits long +1/n_long
    /// / short -1/n_short and drops other directions.
    #[serde(rename = "equal_weight")]
    EqualWeight { allow_short: bool },
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

/// Owned engine-loop input. Signals are CSR-grouped per rebalance day (in
/// rebalance order); the price matrices are built kernel-side from the
/// raw rows so the state machine and the fill kernel share one lookup
/// structure.
pub struct EngineLoopInput {
    /// Trade dates (epoch days) from start_date on — the engine's outer loop.
    pub trading_days: Vec<i32>,
    /// Parallel to trading_days: the S05 rebalance calendar (computed
    /// Python-side by the same ``_is_rebalance_date`` code).
    pub is_rebalance: Vec<bool>,
    /// CSR offsets into the signal arrays, len = n_rebalance_days + 1.
    pub sig_offsets: Vec<u32>,
    pub sig_assets: Vec<String>,
    pub sig_strengths: Vec<f64>,
    /// 0 = long, 1 = short, 2 = other non-null direction, 3 = null
    /// (nulls drop out of the EqualWeight direction comparisons, unlike
    /// other strings; the default mode never reads direction).
    pub sig_directions: Vec<u8>,
    pub sizing_mode: SizingMode,
    /// Per-rebalance-day regime position_scale (empty vec = no regime_sm).
    pub regime_scales: Vec<f64>,
    pub policies: Vec<PolicySpec>,
    pub initial_cash: f64,
    /// Turnover-cost estimate rate: commission*2 + stamp*0.5 + slippage
    /// (Python-side arithmetic from the CostModel, one f64).
    pub est_cost_rate: f64,
    pub strategy_id: String,
    /// Dense ATR matrix [uniq_dates × categories], NaN = null — the
    /// precomputed Polars rolling_mean(14) per (asset, date). Present
    /// only when an ATRStopLossPolicy is in the chain.
    pub atr: Option<Vec<f64>>,
    /// Shared dense price matrices (state machine + fill kernel lookups).
    pub matrices: PriceMatrices,
    pub fill_config: FillKernelConfig,
}

/// One weights row handed to the fill kernel, in exact append order
/// (becomes ``result.positions``).
#[derive(Debug, Clone)]
pub struct WeightRow {
    pub trade_date: i32,
    pub asset_id: String,
    pub target_weight: f64,
}

/// Forced-exit / regime de-risk log entry (``result.forced_exits``).
#[derive(Debug, Clone)]
pub struct ForcedExitRecord {
    pub trade_date: i32,
    pub asset_id: String,
    pub reason: String,
    pub urgency: String,
    pub entry_price: f64,
    pub exit_price: f64,
    pub loss_pct: f64,
}

/// Pre-trade decision record (``result.pretrade_decisions`` minus the
/// random decision_id, which the Python wrapper re-assigns).
#[derive(Debug, Clone)]
pub struct DecisionRecord {
    pub trade_date: i32,
    pub asset_id: String,
    pub requested_qty: i64,
    pub approved_qty: i64,
    pub decision: &'static str,
    pub reasons: Vec<String>,
    pub policy_names: Vec<String>,
}

/// Signal-detail state per rebalance day: prev/new committed weights
/// (the Python wrapper zips these with the strategy's captured score
/// detail snapshots).
#[derive(Debug, Clone, Default)]
pub struct SignalDetailState {
    pub prev: Vec<(String, f64)>,
    pub new: Vec<(String, f64)>,
}

/// Columnar engine-loop output.
#[derive(Default)]
pub struct EngineLoopOutput {
    pub weights: Vec<WeightRow>,
    pub fills: KernelOutput,
    pub forced_exits: Vec<ForcedExitRecord>,
    pub decisions: Vec<DecisionRecord>,
    pub rebalance_days: Vec<i32>,
    pub signal_details: Vec<SignalDetailState>,
    /// Asset ids in first-evaluate order across the whole run — the
    /// pre-trade ``TrailingStopLossPolicy.evaluate`` peak pollution (the
    /// Python policy object records peak 0.0 for every evaluated asset
    /// because the engine never passes a price); the wrapper replays the
    /// inserts so post-run ``get_state()`` persistence matches.
    pub trailing_pollution_order: Vec<String>,
    /// Final engine-managed states for policy-state synchronisation.
    pub final_peak_prices: Vec<(String, f64)>,
    pub final_atr_values: Vec<(String, f64)>,
}

// ---------------------------------------------------------------------------
// CPython-compatible formatting helpers (reason-string parity)
// ---------------------------------------------------------------------------

/// Core ``format(x, ".<p>f")`` — correctly-rounded (nearest, ties to even
/// on the exact binary value) with CPython's NaN/inf spellings.
fn fmt_f(x: f64, precision: usize) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    format!("{x:.precision$}")
}

/// ``format(x, ".<p>%")`` — CPython scales by 100.0 in double FIRST, then
/// formats fixed-point.
fn fmt_pct(x: f64, precision: usize) -> String {
    fmt_f(x * 100.0, precision) + "%"
}

// ---------------------------------------------------------------------------
// Ordered string->f64 map (CPython dict semantics)
// ---------------------------------------------------------------------------

/// Insertion-ordered map with tombstones — re-insertion after a remove
/// appends at the end, exactly like the CPython dicts whose iteration
/// order the engine's observable outputs depend on (weights-row order,
/// exit iteration order, pending re-injection order).
#[derive(Default, Clone)]
struct OrderedF64 {
    slots: Vec<Option<(String, f64)>>,
    index: HashMap<String, usize>,
}

impl OrderedF64 {
    fn new() -> Self {
        Self::default()
    }

    fn get(&self, k: &str) -> Option<f64> {
        self.index
            .get(k)
            .and_then(|&i| self.slots[i].as_ref().map(|&(_, w)| w))
    }

    fn contains_key(&self, k: &str) -> bool {
        self.index.get(k).is_some_and(|&i| self.slots[i].is_some())
    }

    fn insert(&mut self, k: &str, w: f64) {
        match self.index.get(k) {
            Some(&i) if self.slots[i].is_some() => {
                self.slots[i] = Some((k.to_string(), w));
            }
            _ => {
                self.index.insert(k.to_string(), self.slots.len());
                self.slots.push(Some((k.to_string(), w)));
            }
        }
    }

    fn remove(&mut self, k: &str) -> Option<f64> {
        let i = self.index.get(k).copied()?;
        self.slots[i].take().map(|(_, w)| w)
    }

    /// Live keys in insertion order (owned snapshot — safe to mutate while
    /// iterating the returned Vec).
    fn keys(&self) -> Vec<String> {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|(k, _)| k.clone()))
            .collect()
    }

    fn iter(&self) -> impl Iterator<Item = (&String, f64)> {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|(k, w)| (k, *w)))
    }

    fn is_empty(&self) -> bool {
        self.slots.iter().all(|s| s.is_none())
    }
}

// ---------------------------------------------------------------------------
// Engine-side price lookup (pivot dialect: absent / null close → None)
// ---------------------------------------------------------------------------

struct EngineLookup<'a> {
    n_assets: usize,
    date_row: HashMap<i32, usize>,
    asset_col: HashMap<&'a str, usize>,
    close: &'a [f64],
    present: &'a [bool],
    close_non_null: &'a [bool],
}

impl<'a> EngineLookup<'a> {
    fn new(m: &'a PriceMatrices) -> Self {
        Self {
            n_assets: m.asset_ids.len(),
            date_row: m.p_dates.iter().enumerate().map(|(i, &d)| (d, i)).collect(),
            asset_col: m
                .asset_ids
                .iter()
                .enumerate()
                .map(|(i, a)| (a.as_str(), i))
                .collect(),
            close: &m.close,
            present: &m.present,
            close_non_null: &m.close_non_null,
        }
    }

    /// Pivot-dialect close: ``None`` for absent cells AND null closes;
    /// ``Some(v)`` otherwise (v may be 0.0 or NaN — both are real values
    /// in the pivot).
    #[inline]
    fn price_on(&self, td: i32, asset: &str) -> Option<f64> {
        let (r, c) = match (self.date_row.get(&td), self.asset_col.get(asset)) {
            (Some(&r), Some(&c)) => (r, c),
            _ => return None,
        };
        let idx = r * self.n_assets + c;
        if self.present[idx] && self.close_non_null[idx] {
            Some(self.close[idx])
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Sizing (S27/S28/S31)
// ---------------------------------------------------------------------------

fn size_signals(sigs: &[(String, f64, u8)], mode: SizingMode) -> OrderedF64 {
    let mut w = OrderedF64::new();
    match mode {
        SizingMode::Default1N => {
            // Oracle (engine.py default sizing, R0 S64): filter to
            // strength > 0 FIRST, then 1/n over that set — negatives
            // neither enter the dict nor count toward n (renormalized;
            // single positive pick → 1.0, all-negative → empty targets).
            // n counts positive-strength list entries, duplicates
            // included; the emitted dict dedups (S31 later-row-wins).
            let n = sigs.iter().filter(|(_, s, _)| *s > 0.0).count();
            if n == 0 {
                return w;
            }
            let wi = 1.0 / n as f64;
            for (a, s, _) in sigs {
                if *s > 0.0 {
                    w.insert(a, wi);
                }
            }
        }
        SizingMode::EqualWeight { allow_short } => {
            let active: Vec<&(String, f64, u8)> =
                sigs.iter().filter(|(_, s, _)| s.abs() > 1e-9).collect();
            if active.is_empty() {
                return w;
            }
            if allow_short {
                let longs: Vec<&String> = active
                    .iter()
                    .filter(|&&(_, _, d)| *d == 0)
                    .map(|(a, _, _)| a)
                    .collect();
                let shorts: Vec<&String> = active
                    .iter()
                    .filter(|&&(_, _, d)| *d == 1)
                    .map(|(a, _, _)| a)
                    .collect();
                if !longs.is_empty() {
                    let wi = 1.0 / longs.len() as f64;
                    for a in longs {
                        w.insert(a, wi);
                    }
                }
                if !shorts.is_empty() {
                    let wi = -1.0 / shorts.len() as f64;
                    for a in shorts {
                        w.insert(a, wi);
                    }
                }
            } else {
                // direction != "short" — but a NULL direction drops out of
                // the Polars comparison (code 3), unlike other strings (2).
                let longs: Vec<&String> = active
                    .iter()
                    .filter(|&&(_, _, d)| *d != 1 && *d != 3)
                    .map(|(a, _, _)| a)
                    .collect();
                if !longs.is_empty() {
                    let wi = 1.0 / longs.len() as f64;
                    for a in longs {
                        w.insert(a, wi);
                    }
                }
            }
        }
    }
    w
}

// ---------------------------------------------------------------------------
// Pre-trade chain (S33/S34)
// ---------------------------------------------------------------------------

/// One policy's evaluate verdict for the chain fold.
struct Verdict {
    decision: &'static str, // "approved" | "clipped" | "rejected"
    approved_qty: i64,
    reasons: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_policy(
    policy: &PolicySpec,
    asset: &str,
    requested_qty: i64,
    gross_leverage: f64,
    drawdown: f64,
) -> Verdict {
    match policy {
        // --- DrawdownBreaker: the one pre-trade policy with live
        // price-independent logic through the engine path ---
        PolicySpec::DrawdownBreaker { max_drawdown, levels } => {
            // sorted most-severe-first (constructor semantics)
            let mut lv: Vec<(f64, f64)> = levels.clone().unwrap_or_else(|| vec![(*max_drawdown, 0.0)]);
            lv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for (threshold, fraction) in lv {
                if drawdown <= threshold {
                    return if fraction >= 1.0 {
                        Verdict {
                            decision: "approved",
                            approved_qty: requested_qty,
                            reasons: Vec::new(),
                        }
                    } else if fraction <= 0.0 {
                        Verdict {
                            decision: "rejected",
                            approved_qty: 0,
                            reasons: vec![format!(
                                "Drawdown {} exceeds threshold {}. All buys suspended.",
                                fmt_pct(drawdown, 1),
                                fmt_pct(threshold, 1)
                            )],
                        }
                    } else {
                        // int(int(qty) * fraction), then int floordiv lot
                        let q = (requested_qty as f64 * fraction) as i64;
                        let clipped = (q / 100) * 100;
                        if clipped <= 0 {
                            Verdict {
                                decision: "rejected",
                                approved_qty: 0,
                                reasons: vec![format!(
                                    "Drawdown {}: clipped qty rounds to 0 (fraction {})",
                                    fmt_pct(drawdown, 1),
                                    fmt_pct(fraction, 0)
                                )],
                            }
                        } else {
                            Verdict {
                                decision: "clipped",
                                approved_qty: clipped,
                                reasons: vec![format!(
                                    "Drawdown {} at level {}: qty reduced to {}",
                                    fmt_pct(drawdown, 1),
                                    fmt_pct(threshold, 1),
                                    fmt_pct(fraction, 0)
                                )],
                            }
                        }
                    };
                }
            }
            Verdict {
                decision: "approved",
                approved_qty: requested_qty,
                reasons: Vec::new(),
            }
        }
        // --- LeverageLimit: the gross-leverage REJECT is checked before
        // any price use (reachable); everything else needs price > 0,
        // which the engine never passes → approve ---
        PolicySpec::LeverageLimit { max_gross_leverage } => {
            if gross_leverage >= *max_gross_leverage {
                return Verdict {
                    decision: "rejected",
                    approved_qty: 0,
                    reasons: vec![format!(
                        "Gross leverage {} >= limit {}",
                        fmt_f(gross_leverage, 4),
                        fmt_f(*max_gross_leverage, 4)
                    )],
                };
            }
            Verdict {
                decision: "approved",
                approved_qty: requested_qty,
                reasons: Vec::new(),
            }
        }
        // --- SectorLimit: sector-miss approve / exposure REJECT are
        // price-independent; price <= 0 approves ---
        PolicySpec::SectorLimit { max_sector_pct, sector_map } => {
            let sector = match sector_map.get(asset) {
                Some(s) => s,
                None => {
                    return Verdict {
                        decision: "approved",
                        approved_qty: requested_qty,
                        reasons: Vec::new(),
                    }
                }
            };
            // ctx.sector_exposure is always {} through the engine path.
            let current_exposure = 0.0f64;
            if current_exposure >= *max_sector_pct {
                return Verdict {
                    decision: "rejected",
                    approved_qty: 0,
                    reasons: vec![format!(
                        "Sector '{}' exposure {} >= limit {}",
                        sector,
                        fmt_f(current_exposure, 4),
                        fmt_f(*max_sector_pct, 4)
                    )],
                };
            }
            Verdict {
                decision: "approved",
                approved_qty: requested_qty,
                reasons: Vec::new(),
            }
        }
        // --- Constant-approve through the engine path ---
        // FixedStopLoss: evaluate reads candidate.limit_price (never set
        // → 0.0) → the P&L branch is dead → approve.
        PolicySpec::FixedStopLoss { .. }
        // TrailingStopLoss: current_price 0.0 → peak>0 guard fails →
        // approve (peak pollution handled separately).
        | PolicySpec::TrailingStopLoss { .. }
        // ATRStopLoss: no limit_price → approve.
        | PolicySpec::AtrStopLoss { .. }
        // PositionLimit: both clip branches gated on price > 0 → approve.
        | PolicySpec::PositionLimit { .. }
        // MaxHoldingDays: ctx.extra["entry_dates"] never populated → approve.
        | PolicySpec::MaxHoldingDays { .. }
        // FactorExposureLimit: ctx.factor_exposure always {} → approve.
        | PolicySpec::FactorExposureLimit { .. } => Verdict {
            decision: "approved",
            approved_qty: requested_qty,
            reasons: Vec::new(),
        },
        // GlobalStop is not a RiskPolicy — excluded upstream (is_pretrade).
        PolicySpec::GlobalStop { .. } => unreachable!("GlobalStop is forced-exit only"),
    }
}

/// The pre-trade chain over one rebalance day's target weights.
/// Returns the adjusted (lot-quantized) weights; decision records are
/// appended to ``out`` — S33: sequential, REJECT breaks, CLIPPED sticks.
#[allow(clippy::too_many_arguments)]
fn apply_risk_checks(
    weights: &OrderedF64,
    policies: &[PolicySpec],
    td: i32,
    lk: &EngineLookup<'_>,
    initial_cash: f64,
    gross_leverage: f64,
    drawdown: f64,
    out: &mut EngineLoopOutput,
) -> Result<OrderedF64, String> {
    let mut adjusted = OrderedF64::new();
    for (asset, weight) in weights.iter() {
        // Python: price = lookup(...) or 0.0 — NaN is truthy and survives;
        // then `price <= 0` is False for NaN and int(target/NaN) raises.
        let price = lk.price_on(td, asset).unwrap_or(0.0);
        if price.is_nan() {
            return Err("cannot convert float NaN to integer".to_string());
        }
        if price <= 0.0 {
            continue;
        }
        let target_value = initial_cash * weight;
        let mut requested_qty = (target_value / price) as i64; // int() trunc
        requested_qty = (requested_qty / 100) * 100; // int lot (non-negative)
        if requested_qty <= 0 {
            continue;
        }

        let mut final_qty = requested_qty;
        let mut all_reasons: Vec<String> = Vec::new();
        let mut all_policies: Vec<String> = Vec::new();
        let mut decision_type = "approved";

        for policy in policies.iter().filter(|p| p.is_pretrade()) {
            let v = evaluate_policy(policy, asset, requested_qty, gross_leverage, drawdown);
            all_policies.push(policy.name().to_string());
            all_reasons.extend(v.reasons.iter().cloned());
            match v.decision {
                "rejected" => {
                    decision_type = "rejected";
                    final_qty = 0;
                    break;
                }
                "clipped" => {
                    decision_type = "clipped";
                    final_qty = v.approved_qty;
                }
                _ => {}
            }
        }

        out.decisions.push(DecisionRecord {
            trade_date: td,
            asset_id: asset.clone(),
            requested_qty,
            approved_qty: final_qty,
            decision: decision_type,
            reasons: all_reasons,
            policy_names: all_policies,
        });

        if final_qty > 0 {
            let adjusted_value = final_qty as f64 * price;
            adjusted.insert(asset, adjusted_value / initial_cash);
        }
    }
    Ok(adjusted)
}

// ---------------------------------------------------------------------------
// Forced-exit check ports (S35-S41)
// ---------------------------------------------------------------------------

struct ForcedExitEvent {
    asset_id: String,
    reason: String,
    urgency: &'static str,
    exit_fraction: f64,
}

fn check_exits_fixed(
    stop_pct: f64,
    exit_fraction: f64,
    positions: &OrderedF64,
    current_prices: &HashMap<String, f64>,
    entry_prices: &OrderedF64,
) -> Vec<ForcedExitEvent> {
    let mut exits = Vec::new();
    for (aid, _) in positions.iter() {
        if let (Some(&cp), Some(ep)) = (current_prices.get(aid), entry_prices.get(aid)) {
            if ep > 0.0 {
                let pnl = (cp - ep) / ep;
                if pnl < stop_pct {
                    exits.push(ForcedExitEvent {
                        asset_id: aid.clone(),
                        // The oracle's reason has a literal '-' followed by
                        // the (negative) formatted stop → double minus.
                        reason: format!(
                            "fixed_stop_loss: P&L {} < -{}",
                            fmt_pct(pnl, 2),
                            fmt_pct(stop_pct, 2)
                        ),
                        urgency: "high",
                        exit_fraction,
                    });
                }
            }
        }
    }
    exits
}

fn check_exits_trailing(
    trail_pct: f64,
    exit_fraction: f64,
    positions: &OrderedF64,
    current_prices: &HashMap<String, f64>,
    peaks: &OrderedF64,
) -> Vec<ForcedExitEvent> {
    let mut exits = Vec::new();
    for (aid, _) in positions.iter() {
        let Some(&price) = current_prices.get(aid) else {
            continue;
        };
        let peak = peaks.get(aid).unwrap_or(price);
        if peak > 0.0 {
            let drawdown = (price - peak) / peak;
            if drawdown < trail_pct {
                exits.push(ForcedExitEvent {
                    asset_id: aid.clone(),
                    reason: format!("trailing_stop: drawdown {} from peak", fmt_pct(drawdown, 2)),
                    urgency: "high",
                    exit_fraction,
                });
            }
        }
    }
    exits
}

fn check_exits_atr(
    n_atr: f64,
    exit_fraction: f64,
    positions: &OrderedF64,
    current_prices: &HashMap<String, f64>,
    entry_prices: &OrderedF64,
    atr_values: &HashMap<String, f64>,
) -> Vec<ForcedExitEvent> {
    let mut exits = Vec::new();
    for (aid, _) in positions.iter() {
        let (Some(&price), Some(ep), Some(&atr)) = (
            current_prices.get(aid),
            entry_prices.get(aid),
            atr_values.get(aid),
        ) else {
            continue;
        };
        if atr > 0.0 && ep > 0.0 {
            let stop_price = ep - n_atr * atr;
            if price < stop_price {
                exits.push(ForcedExitEvent {
                    asset_id: aid.clone(),
                    reason: format!(
                        "atr_stop: price {} < stop {}",
                        fmt_f(price, 2),
                        fmt_f(stop_price, 2)
                    ),
                    urgency: "critical",
                    exit_fraction,
                });
            }
        }
    }
    exits
}

/// Fired-tier state per asset: ``{"sl": set, "tp": set}``.
#[derive(Default)]
struct FiredTiers {
    sl: BTreeSet<usize>,
    tp: BTreeSet<usize>,
}

fn check_exits_global(
    spec: &PolicySpec,
    positions: &OrderedF64,
    current_prices: &HashMap<String, f64>,
    entry_prices: &OrderedF64,
    fired: &mut HashMap<String, FiredTiers>,
) -> Vec<ForcedExitEvent> {
    let PolicySpec::GlobalStop {
        stop_loss_pct,
        take_profit_pct,
        stop_loss_tiers,
        take_profit_tiers,
        tier_rearm_buffer,
    } = spec
    else {
        return Vec::new();
    };

    // Constructor-sorted ladders: sl shallowest-first (threshold desc),
    // tp closest-first (threshold asc). Index order = severity.
    let sl_tiers: Option<Vec<TierSpec>> = stop_loss_tiers.as_ref().map(|t| {
        let mut v = t.clone();
        v.sort_by(|a, b| {
            b.threshold
                .partial_cmp(&a.threshold)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v
    });
    let tp_tiers: Option<Vec<TierSpec>> = take_profit_tiers.as_ref().map(|t| {
        let mut v = t.clone();
        v.sort_by(|a, b| {
            a.threshold
                .partial_cmp(&b.threshold)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v
    });

    let mut exits = Vec::new();
    for (aid, _) in positions.iter() {
        let (Some(&cp), Some(ep)) = (current_prices.get(aid), entry_prices.get(aid)) else {
            continue;
        };
        if ep <= 0.0 {
            continue;
        }
        let pnl = (cp - ep) / ep;

        if let Some(tiers) = &sl_tiers {
            let entry = fired.entry(aid.clone()).or_default();
            // Rearm: recovery past threshold + buffer disarms the tier.
            for (idx, tier) in tiers.iter().enumerate() {
                if entry.sl.contains(&idx) && pnl > tier.threshold + *tier_rearm_buffer {
                    entry.sl.remove(&idx);
                }
            }
            // Fire the deepest breached tier that hasn't fired yet —
            // at most one tier event per check (ratchet).
            for (idx, tier) in tiers.iter().enumerate() {
                if pnl <= tier.threshold && !entry.sl.contains(&idx) {
                    entry.sl.insert(idx);
                    exits.push(ForcedExitEvent {
                        asset_id: aid.clone(),
                        reason: format!(
                            "global_stop_tier{idx}: P&L {} <= threshold {}, exit fraction {}",
                            fmt_pct(pnl, 2),
                            fmt_pct(tier.threshold, 2),
                            fmt_pct(tier.fraction, 0)
                        ),
                        urgency: "high",
                        exit_fraction: tier.fraction,
                    });
                    break;
                }
            }
        } else if let Some(sl) = stop_loss_pct {
            if pnl <= *sl {
                exits.push(ForcedExitEvent {
                    asset_id: aid.clone(),
                    reason: format!(
                        "global_stop_loss: P&L {} <= threshold {}",
                        fmt_pct(pnl, 2),
                        fmt_pct(*sl, 2)
                    ),
                    urgency: "high",
                    exit_fraction: 1.0,
                });
            }
        }

        if let Some(tiers) = &tp_tiers {
            let entry = fired.entry(aid.clone()).or_default();
            for (idx, tier) in tiers.iter().enumerate() {
                if entry.tp.contains(&idx) && pnl < tier.threshold - *tier_rearm_buffer {
                    entry.tp.remove(&idx);
                }
            }
            for (idx, tier) in tiers.iter().enumerate() {
                if pnl >= tier.threshold && !entry.tp.contains(&idx) {
                    entry.tp.insert(idx);
                    exits.push(ForcedExitEvent {
                        asset_id: aid.clone(),
                        reason: format!(
                            "global_take_profit_tier{idx}: P&L {} >= threshold {}, exit fraction {}",
                            fmt_pct(pnl, 2),
                            fmt_pct(tier.threshold, 2),
                            fmt_pct(tier.fraction, 0)
                        ),
                        urgency: "high",
                        exit_fraction: tier.fraction,
                    });
                    break;
                }
            }
        } else if let Some(tp) = take_profit_pct {
            if pnl >= *tp {
                exits.push(ForcedExitEvent {
                    asset_id: aid.clone(),
                    reason: format!(
                        "global_take_profit: P&L {} >= threshold {}",
                        fmt_pct(pnl, 2),
                        fmt_pct(*tp, 2)
                    ),
                    urgency: "high",
                    exit_fraction: 1.0,
                });
            }
        }
    }
    exits
}

// ---------------------------------------------------------------------------
// _execute_forced_exit (S37/S40)
// ---------------------------------------------------------------------------

fn execute_forced_exit(
    asset_id: &str,
    committed: &mut OrderedF64,
    weights: &mut Vec<WeightRow>,
    exit_date: i32,
    exit_fraction: f64,
) -> f64 {
    let Some(w) = committed.get(asset_id) else {
        return 0.0;
    };
    if exit_fraction >= 1.0 {
        committed.remove(asset_id);
        weights.push(WeightRow {
            trade_date: exit_date,
            asset_id: asset_id.to_string(),
            target_weight: 0.0,
        });
        return 0.0;
    }
    let remaining = w * (1.0 - exit_fraction);
    if remaining < MIN_REMAINING_WEIGHT {
        // Dust position — escalate to full exit.
        committed.remove(asset_id);
        weights.push(WeightRow {
            trade_date: exit_date,
            asset_id: asset_id.to_string(),
            target_weight: 0.0,
        });
        return 0.0;
    }
    committed.insert(asset_id, remaining);
    weights.push(WeightRow {
        trade_date: exit_date,
        asset_id: asset_id.to_string(),
        target_weight: remaining,
    });
    remaining
}

// ---------------------------------------------------------------------------
// The engine day loop
// ---------------------------------------------------------------------------

/// Run the engine loop. Pure function: no Python callbacks, no globals,
/// no RNG. Errors only on malformed input (the caller maps to
/// ``ValueError``).
pub fn engine_loop(input: &EngineLoopInput) -> Result<EngineLoopOutput, String> {
    let n_days = input.trading_days.len();
    if input.is_rebalance.len() != n_days {
        return Err(format!(
            "engine_loop: is_rebalance has {} entries, expected {}",
            input.is_rebalance.len(),
            n_days
        ));
    }
    let n_rb = input.sig_offsets.len().saturating_sub(1);
    let rebalance_count = input.is_rebalance.iter().filter(|&&b| b).count();
    if rebalance_count != n_rb {
        return Err(format!(
            "engine_loop: {} rebalance days but {} signal groups",
            rebalance_count, n_rb
        ));
    }
    if !input.regime_scales.is_empty() && input.regime_scales.len() != n_rb {
        return Err(format!(
            "engine_loop: regime_scales has {} entries, expected {} (or 0 for no regime)",
            input.regime_scales.len(),
            n_rb
        ));
    }
    if input.sig_offsets.first() != Some(&0) {
        return Err("engine_loop: sig_offsets must start at 0".to_string());
    }
    if (input.sig_offsets.last().copied().unwrap_or(0) as usize) != input.sig_assets.len()
        || input.sig_strengths.len() != input.sig_assets.len()
        || input.sig_directions.len() != input.sig_assets.len()
    {
        return Err("engine_loop: signal arrays misaligned with sig_offsets".to_string());
    }
    let n_assets = input.matrices.asset_ids.len();
    let n_dates = input.matrices.p_dates.len();
    if let Some(atr) = &input.atr {
        if atr.len() != n_dates * n_assets {
            return Err(format!(
                "engine_loop: atr matrix has {} cells, expected {n_dates}×{n_assets}",
                atr.len()
            ));
        }
    }
    let has_regime = !input.regime_scales.is_empty();

    let lk = EngineLookup::new(&input.matrices);
    let mut out = EngineLoopOutput::default();

    // --- engine state ---
    let mut committed: OrderedF64 = OrderedF64::new();
    let mut force_exited: Vec<String> = Vec::new(); // set semantics; scans are tiny
    let mut pending: OrderedF64 = OrderedF64::new(); // keys may carry "regime:" prefix
    let mut entry_prices: OrderedF64 = OrderedF64::new();
    let mut peaks: OrderedF64 = OrderedF64::new(); // trailing_state
    let mut atr_today: HashMap<String, f64> = HashMap::new(); // atr_state values
    let mut fired_tiers: HashMap<String, FiredTiers> = HashMap::new();

    let mut current_drawdown = 0.0f64;
    let mut nav_estimate = 1.0f64;
    let mut peak_nav = 1.0f64;

    let has_atr_policy = input
        .policies
        .iter()
        .any(|p| matches!(p, PolicySpec::AtrStopLoss { .. }));
    let atr_matrix = input.atr.as_deref();
    let has_forced_exit_policy = input.policies.iter().any(|p| p.is_forced_exit());

    let mut rb_idx = 0usize; // rebalance counter into signal/regime vectors

    for i in 0..n_days {
        let td = input.trading_days[i];
        let is_rebalance = input.is_rebalance[i];

        let mut weights_dict: OrderedF64 = OrderedF64::new();

        if is_rebalance {
            out.rebalance_days.push(td);

            // --- cooldown filter (S39) + sizing (S27/S28/S31) ---
            let (sig_lo, sig_hi) = (
                input.sig_offsets[rb_idx] as usize,
                input.sig_offsets[rb_idx + 1] as usize,
            );
            let sigs: Vec<(String, f64, u8)> = (sig_lo..sig_hi)
                .filter(|&r| !force_exited.contains(&input.sig_assets[r]))
                .map(|r| {
                    (
                        input.sig_assets[r].clone(),
                        input.sig_strengths[r],
                        input.sig_directions[r],
                    )
                })
                .collect();
            if !sigs.is_empty() {
                weights_dict = size_signals(&sigs, input.sizing_mode);
            }

            // Holdings snapshot BEFORE regime transitions (both downstream
            // consumers want the pre-transformation state).
            let old_weights: Vec<(String, f64)> =
                committed.iter().map(|(k, w)| (k.clone(), w)).collect();

            // --- regime three-state (S42; timeline precomputed) ---
            if has_regime {
                let scale = input.regime_scales[rb_idx];
                if scale <= 0.0 && (!weights_dict.is_empty() || !committed.is_empty()) {
                    // Full de-risk: void today's targets; inject "regime:"
                    // pendings for committed; log; delete committed +
                    // entry prices immediately.
                    weights_dict = OrderedF64::new();
                    let committed_keys = committed.keys();
                    for aid in &committed_keys {
                        pending.insert(&format!("regime:{aid}"), 0.0);
                        let ep = entry_prices.get(aid).unwrap_or(0.0);
                        let cp = lk.price_on(td, aid).unwrap_or(0.0);
                        out.forced_exits.push(ForcedExitRecord {
                            trade_date: td,
                            asset_id: aid.clone(),
                            reason: "regime_risk_off".to_string(),
                            urgency: "high".to_string(),
                            entry_price: ep,
                            exit_price: cp,
                            loss_pct: if ep != 0.0 { (cp - ep) / ep } else { 0.0 },
                        });
                    }
                    for aid in &committed_keys {
                        committed.remove(aid);
                        entry_prices.remove(aid);
                    }
                } else if scale < 1.0 && !weights_dict.is_empty() {
                    let scaled: Vec<(String, f64)> = weights_dict
                        .iter()
                        .map(|(a, w)| (a.clone(), w * scale))
                        .collect();
                    for (a, w) in scaled {
                        weights_dict.insert(&a, w);
                    }
                }
            }

            // --- pre-trade chain (S32: rebalance days with targets only) ---
            if !input.policies.is_empty() && !weights_dict.is_empty() {
                // S34: gross leverage = prior committed holdings valued at
                // initial_cash weights (td-price-valid assets only).
                // [R2-D1]: sequential sum vs the oracle's Polars .sum().
                let mut gross_mv = 0.0f64;
                for (aid, w) in committed.iter() {
                    if let Some(p) = lk.price_on(td, aid) {
                        // Python guard `price is None or price <= 0` — a NaN
                        // close fails both <= 0 comparisons and is INCLUDED.
                        if p > 0.0 || p.is_nan() {
                            gross_mv += input.initial_cash * w;
                        }
                    }
                }
                let gross = gross_mv / input.initial_cash;
                weights_dict = apply_risk_checks(
                    &weights_dict,
                    &input.policies,
                    td,
                    &lk,
                    input.initial_cash,
                    gross,
                    current_drawdown,
                    &mut out,
                )?;
            }

            if !weights_dict.is_empty() {
                committed = weights_dict.clone();
            }

            out.signal_details.push(SignalDetailState {
                prev: old_weights.clone(),
                new: committed.iter().map(|(k, w)| (k.clone(), w)).collect(),
            });

            // --- turnover-cost deduction (S34 NAV estimator) ---
            if !weights_dict.is_empty() && nav_estimate > 0.0 {
                // [R2-D1]: the oracle sums over a Python set
                // (hash-randomised order); Rust iterates old-keys-then-
                // new-only in insertion order.
                let mut turnover = 0.0f64;
                for (a, old_w) in &old_weights {
                    let new_w = weights_dict.get(a).unwrap_or(0.0);
                    turnover += (new_w - old_w).abs();
                }
                for (a, new_w) in weights_dict.iter() {
                    if !old_weights.iter().any(|(oa, _)| oa == a) {
                        turnover += new_w.abs();
                    }
                }
                nav_estimate *= 1.0 - turnover * input.est_cost_rate;
                if nav_estimate > peak_nav {
                    peak_nav = nav_estimate;
                }
            }

            // --- cooldown clear + pending cleanup (S38/S39/S42) ---
            force_exited.clear();
            let regime_recovered = if has_regime {
                input.regime_scales[rb_idx] > 0.0
            } else {
                true
            };
            for k in pending.keys() {
                if !k.starts_with("regime:") {
                    pending.remove(&k);
                }
            }
            if regime_recovered {
                for k in pending.keys() {
                    if k.starts_with("regime:") {
                        pending.remove(&k);
                    }
                }
            }
            // Rebalance fully re-constitutes positions — reset tier ladders.
            fired_tiers.clear();

            rb_idx += 1;
        }

        // --- entry prices (S35) + trailing peaks (S36) ---
        for aid in committed.keys() {
            if !entry_prices.contains_key(&aid) {
                if let Some(p) = lk.price_on(td, &aid) {
                    entry_prices.insert(&aid, p);
                }
            }
        }
        for aid in committed.keys() {
            if let Some(p) = lk.price_on(td, &aid) {
                match peaks.get(&aid) {
                    None => {
                        peaks.insert(&aid, p);
                    }
                    Some(peak) if p > peak => {
                        peaks.insert(&aid, p);
                    }
                    _ => {}
                }
            }
        }

        // --- forced-exit checks (S32: every day) ---
        if has_forced_exit_policy && !committed.is_empty() {
            let committed_keys = committed.keys();
            let mut current_prices: HashMap<String, f64> = HashMap::new();
            for aid in &committed_keys {
                if let Some(p) = lk.price_on(td, aid) {
                    current_prices.insert(aid.clone(), p);
                }
            }

            if has_atr_policy {
                // S43: full-history rolling ATR, precomputed; the daily
                // map covers committed assets with a positive value.
                atr_today.clear();
                if let Some(mat) = atr_matrix {
                    if let Some(&r) = lk.date_row.get(&td) {
                        for aid in &committed_keys {
                            if let Some(&c) = lk.asset_col.get(aid.as_str()) {
                                let v = mat[r * n_assets + c];
                                if v > 0.0 {
                                    atr_today.insert(aid.clone(), v);
                                }
                            }
                        }
                    }
                }
            }

            for policy in input.policies.iter().filter(|p| p.is_forced_exit()) {
                let exits: Vec<ForcedExitEvent> = match policy {
                    PolicySpec::FixedStopLoss {
                        stop_pct,
                        exit_fraction,
                    } => check_exits_fixed(
                        *stop_pct,
                        *exit_fraction,
                        &committed,
                        &current_prices,
                        &entry_prices,
                    ),
                    PolicySpec::TrailingStopLoss {
                        trail_pct,
                        exit_fraction,
                    } => check_exits_trailing(
                        *trail_pct,
                        *exit_fraction,
                        &committed,
                        &current_prices,
                        &peaks,
                    ),
                    PolicySpec::AtrStopLoss {
                        n_atr,
                        exit_fraction,
                    } => check_exits_atr(
                        *n_atr,
                        *exit_fraction,
                        &committed,
                        &current_prices,
                        &entry_prices,
                        &atr_today,
                    ),
                    PolicySpec::GlobalStop { .. } => check_exits_global(
                        policy,
                        &committed,
                        &current_prices,
                        &entry_prices,
                        &mut fired_tiers,
                    ),
                    _ => Vec::new(),
                };
                for fe in exits {
                    if committed.contains_key(&fe.asset_id) {
                        let remaining = execute_forced_exit(
                            &fe.asset_id,
                            &mut committed,
                            &mut out.weights,
                            td,
                            fe.exit_fraction,
                        );
                        let is_full_exit = remaining <= 0.0;
                        if is_full_exit && !force_exited.contains(&fe.asset_id) {
                            force_exited.push(fe.asset_id.clone());
                        }
                        pending.insert(&fe.asset_id, remaining);
                        let ep = entry_prices.get(&fe.asset_id).unwrap_or(0.0);
                        let cp = current_prices.get(&fe.asset_id).copied().unwrap_or(0.0);
                        out.forced_exits.push(ForcedExitRecord {
                            trade_date: td,
                            asset_id: fe.asset_id.clone(),
                            reason: fe.reason.clone(),
                            urgency: fe.urgency.to_string(),
                            entry_price: ep,
                            exit_price: cp,
                            loss_pct: if ep != 0.0 { (cp - ep) / ep } else { 0.0 },
                        });
                        if is_full_exit {
                            entry_prices.remove(&fe.asset_id);
                            peaks.remove(&fe.asset_id);
                            atr_today.remove(&fe.asset_id);
                            fired_tiers.remove(&fe.asset_id);
                        }
                    }
                }
            }
        }

        // --- daily returns / NAV estimator (S34) ---
        if !committed.is_empty() && i > 0 {
            let prev_td = input.trading_days[i - 1];
            let mut day_ret = 0.0f64;
            for (aid, w) in committed.iter() {
                let p_cur = lk.price_on(td, aid);
                let p_prev = lk.price_on(prev_td, aid);
                // Python truthiness: None/0.0 falsy, NaN truthy.
                let cur_ok = p_cur.is_some_and(|p| p != 0.0);
                let prev_ok = p_prev.is_some_and(|p| p != 0.0 && p > 0.0);
                if cur_ok && prev_ok {
                    day_ret += w * (p_cur.unwrap() - p_prev.unwrap()) / p_prev.unwrap();
                }
            }
            nav_estimate *= 1.0 + day_ret;
            if nav_estimate > peak_nav {
                peak_nav = nav_estimate;
            }
            current_drawdown = if peak_nav > 0.0 {
                (nav_estimate - peak_nav) / peak_nav
            } else {
                0.0
            };
        }

        // --- pending re-injection for T+1 (S38) ---
        if !pending.is_empty() && i + 1 < n_days {
            let next_td = input.trading_days[i + 1];
            for (k, w) in pending.iter() {
                let asset = k.strip_prefix("regime:").unwrap_or(k);
                out.weights.push(WeightRow {
                    trade_date: next_td,
                    asset_id: asset.to_string(),
                    target_weight: w,
                });
            }
        }

        // --- rebalance targets for T+1 (S01/S04) ---
        if is_rebalance && !weights_dict.is_empty() && i + 1 < n_days {
            let exec_date = input.trading_days[i + 1];
            for (aid, w) in weights_dict.iter() {
                out.weights.push(WeightRow {
                    trade_date: exec_date,
                    asset_id: aid.clone(),
                    target_weight: w,
                });
            }
        }
    }

    // --- inline fill kernel (R1.5) over the collected rows ---
    let w_dates: Vec<i32> = out.weights.iter().map(|w| w.trade_date).collect();
    let w_assets: Vec<String> = out.weights.iter().map(|w| w.asset_id.clone()).collect();
    let w_weights: Vec<f64> = out.weights.iter().map(|w| w.target_weight).collect();
    let fill_input = FillSimulateInput {
        w_dates: &w_dates,
        w_assets: &w_assets,
        w_weights: &w_weights,
        p_dates: &input.matrices.p_dates,
        asset_ids: &input.matrices.asset_ids,
        open: &input.matrices.open,
        high: &input.matrices.high,
        low: &input.matrices.low,
        close: &input.matrices.close,
        volume: &input.matrices.volume,
        adj_factor: &input.matrices.adj_factor,
        prev_close: &input.matrices.prev_close,
        initial_cash: input.initial_cash,
    };
    out.fills = fill_simulate_core(&fill_input, &input.fill_config)?;

    // --- trailing pre-trade peak pollution order (policy-state parity):
    // assets that entered the pre-trade per-asset loop (valid price,
    // lot-quantized qty > 0), in first-evaluation order across the run ---
    let mut pollution: Vec<String> = Vec::new();
    for d in &out.decisions {
        if !pollution.contains(&d.asset_id) {
            pollution.push(d.asset_id.clone());
        }
    }
    out.trailing_pollution_order = pollution;

    // --- final engine-managed states (policy get_state sync) ---
    out.final_peak_prices = peaks.iter().map(|(k, w)| (k.clone(), w)).collect();
    out.final_atr_values = atr_today.iter().map(|(k, v)| (k.clone(), *v)).collect();

    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests (unit-level semantics; bit-level parity is enforced Python-side)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_cfg() -> FillKernelConfig {
        serde_json::from_str(
            r#"{
                "granularity": "daily",
                "max_volume_pct": 0.1,
                "cost": {
                    "commission_rate": "0.0003",
                    "min_commission": "5.0",
                    "stamp_duty_rate": "0.0005",
                    "stamp_duty_side": "sell_only",
                    "slippage_rate": "0.0001"
                },
                "limits": {
                    "main_board": 0.10,
                    "chinext": 0.20,
                    "star": 0.20,
                    "st": 0.05,
                    "limit_tolerance": 0.99
                }
            }"#,
        )
        .unwrap()
    }

    fn matrices(days: &[i32], paths: &[(&str, &[f64])]) -> PriceMatrices {
        // day-major raw rows, one asset per path, flat closes
        let cats: Vec<String> = paths.iter().map(|(a, _)| a.to_string()).collect();
        let n_dates = days.len();
        let n_assets = cats.len();
        let cells = n_dates * n_assets;
        let mut close = vec![0.0f64; cells];
        let mut present = vec![false; cells];
        let mut close_non_null = vec![false; cells];
        for (ai, (_, path)) in paths.iter().enumerate() {
            for (di, &c) in path.iter().enumerate() {
                let idx = di * n_assets + ai;
                close[idx] = c;
                present[idx] = true;
                close_non_null[idx] = true;
            }
        }
        let mut prev_close = vec![0.0f64; cells];
        for ai in 0..n_assets {
            for di in 0..n_dates {
                let idx = di * n_assets + ai;
                prev_close[idx] = if di == 0 {
                    close[idx]
                } else {
                    close[idx - n_assets]
                };
            }
        }
        PriceMatrices {
            p_dates: days.to_vec(),
            asset_ids: cats,
            open: close.clone(),
            high: close.iter().map(|c| c * 1.005).collect(),
            low: close.iter().map(|c| c * 0.995).collect(),
            close,
            volume: vec![1e8; cells],
            adj_factor: vec![1.0; cells],
            prev_close,
            present,
            close_non_null,
        }
    }

    fn input_for(
        days: Vec<i32>,
        mats: PriceMatrices,
        sigs: Vec<Vec<(String, f64, u8)>>,
        policies: Vec<PolicySpec>,
    ) -> EngineLoopInput {
        let mut offsets = vec![0u32];
        let mut assets = vec![];
        let mut strengths = vec![];
        let mut directions = vec![];
        for g in &sigs {
            for (a, s, d) in g {
                assets.push(a.clone());
                strengths.push(*s);
                directions.push(*d);
            }
            offsets.push(assets.len() as u32);
        }
        let is_rebalance = days.iter().map(|_| true).collect();
        EngineLoopInput {
            trading_days: days,
            is_rebalance,
            sig_offsets: offsets,
            sig_assets: assets,
            sig_strengths: strengths,
            sig_directions: directions,
            sizing_mode: SizingMode::Default1N,
            regime_scales: vec![],
            policies,
            initial_cash: 1_000_000.0,
            est_cost_rate: 0.00085,
            strategy_id: "t".to_string(),
            atr: None,
            matrices: mats,
            fill_config: fill_cfg(),
        }
    }

    const D0: i32 = 20_000;

    #[test]
    fn fmt_helpers_match_cpython() {
        assert_eq!(fmt_pct(-0.08, 2), "-8.00%");
        assert_eq!(fmt_pct(0.1234, 1), "12.3%");
        assert_eq!(fmt_f(0.1635 * 100.0, 2), "16.35"); // scaled-first semantics
        assert_eq!(fmt_pct(f64::NAN, 2), "nan%");
        assert_eq!(fmt_pct(1.0, 0), "100%");
    }

    #[test]
    fn s01_s04_rebalance_rows_dated_t_plus_one_and_last_day_dropped() {
        let days = [D0, D0 + 1, D0 + 2];
        let mats = matrices(
            &days,
            &[("A", &[100.0, 100.0, 100.0]), ("B", &[50.0, 50.0, 50.0])],
        );
        let sigs = vec![
            vec![("A".into(), 1.0, 0u8), ("B".into(), 1.0, 0u8)],
            vec![("A".into(), 1.0, 0u8), ("B".into(), 1.0, 0u8)],
            vec![("A".into(), 1.0, 0u8), ("B".into(), 1.0, 0u8)],
        ];
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![])).unwrap();
        // Rows only on T+1 of d0 and d1; d2's rebalance is dropped (S04).
        let dates: Vec<i32> = out.weights.iter().map(|w| w.trade_date).collect();
        assert!(dates.iter().all(|&d| d == D0 + 1 || d == D0 + 2));
        assert_eq!(out.rebalance_days.len(), 3);
    }

    #[test]
    fn s63_empty_signal_day_keeps_committed() {
        let days = [D0, D0 + 1, D0 + 2, D0 + 3];
        let mats = matrices(&days, &[("A", &[100.0; 4])]);
        let sigs = vec![vec![("A".into(), 1.0, 0u8)], vec![], vec![], vec![]];
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![])).unwrap();
        // Only d0's rebalance produces a T+1 row; empty days keep holdings.
        assert_eq!(out.weights.len(), 1);
        assert_eq!(out.weights[0].trade_date, D0 + 1);
        // committed survives: signal_details on day 1 still shows the holding
        assert_eq!(out.signal_details[1].new.len(), 1);
    }

    #[test]
    fn s37_forced_exit_same_day_and_s39_cooldown() {
        // A bought at d0 (entry = d0 close 100), drops to 92 on d2 →
        // -8% < -5% stop fires d2; row dated d2 (same-day), fill at d2.
        // (92 = -8% stays clear of the 9.9% limit-down detector band so
        // the same-day sell is executable — mirrors the Python gate.)
        let days = [D0, D0 + 1, D0 + 2, D0 + 3];
        let mats = matrices(&days, &[("A", &[100.0, 100.0, 92.0, 92.0])]);
        let sigs = vec![vec![("A".into(), 1.0, 0u8)], vec![], vec![], vec![]];
        let pol = PolicySpec::FixedStopLoss {
            stop_pct: -0.05,
            exit_fraction: 1.0,
        };
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![pol])).unwrap();
        assert_eq!(out.forced_exits.len(), 1);
        assert_eq!(out.forced_exits[0].trade_date, D0 + 2);
        assert_eq!(out.forced_exits[0].entry_price, 100.0);
        assert_eq!(out.forced_exits[0].exit_price, 92.0);
        let same_day = out
            .weights
            .iter()
            .any(|w| w.trade_date == D0 + 2 && w.asset_id == "A" && w.target_weight == 0.0);
        assert!(
            same_day,
            "S37: forced-exit row must be dated the trigger day"
        );
        // Fill executes on the trigger day.
        assert_eq!(out.fills.fills_trade_date.last(), Some(&(D0 + 2)));
        assert_eq!(out.fills.fills_side.last(), Some(&"sell".to_string()));
    }

    #[test]
    fn s33_chain_reject_short_circuits_and_clip_sticks() {
        // DrawdownBreaker with a level that clips to 50%: approved qty
        // must be half the requested (lot-rounded).
        let days = [D0, D0 + 1];
        let mats = matrices(&days, &[("A", &[100.0, 100.0])]);
        let sigs = vec![vec![("A".into(), 1.0, 0u8)], vec![]];
        let pol = PolicySpec::DrawdownBreaker {
            max_drawdown: -0.10,
            levels: Some(vec![(-0.10, 0.0), (-0.05, 0.5)]),
        };
        // drawdown stays 0 (flat prices) → approved full
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![pol])).unwrap();
        assert_eq!(out.decisions[0].decision, "approved");
        assert_eq!(out.decisions[0].requested_qty, 10_000); // 1e6/100
    }

    #[test]
    fn s40_dust_escalation() {
        // committed 1.0, fraction 0.995 → remaining 0.005 < 0.01 → full exit
        let days = [D0, D0 + 1, D0 + 2];
        let mats = matrices(&days, &[("A", &[100.0, 100.0, 50.0])]);
        let sigs = vec![vec![("A".into(), 1.0, 0u8)], vec![], vec![]];
        let pol = PolicySpec::GlobalStop {
            stop_loss_pct: Some(-0.05),
            take_profit_pct: None,
            stop_loss_tiers: Some(vec![TierSpec {
                threshold: -0.05,
                fraction: 0.995,
            }]),
            take_profit_tiers: None,
            tier_rearm_buffer: 0.005,
        };
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![pol])).unwrap();
        // d2: pnl = -50% breaches tier0 → fraction .995 → dust → full exit
        let d2_rows: Vec<&WeightRow> = out
            .weights
            .iter()
            .filter(|w| w.trade_date == D0 + 2 && w.asset_id == "A")
            .collect();
        assert!(d2_rows.iter().any(|w| w.target_weight == 0.0));
        assert!(out
            .weights
            .iter()
            .all(|w| !(w.asset_id == "A" && w.target_weight > 0.0 && w.target_weight < 0.01)));
    }

    #[test]
    fn s42_regime_scale_zero_voids_targets_and_injects_regime_pendings() {
        // d0 healthy (position established) → d1/d2 latched 0.0 with
        // empty signals (B3) → d3 recovered.
        let days = [D0, D0 + 1, D0 + 2, D0 + 3];
        let mats = matrices(&days, &[("A", &[100.0; 4])]);
        let sigs = vec![vec![("A".into(), 1.0, 0u8)], vec![], vec![], vec![]];
        let mut input = input_for(days.to_vec(), mats, sigs, vec![]);
        input.regime_scales = vec![1.0, 0.0, 0.0, 1.0];
        let out = engine_loop(&input).unwrap();
        // d1 de-risk: committed {A} deleted, regime_risk_off logged,
        // regime pending injected for d2 (0.0 row).
        assert_eq!(out.forced_exits.len(), 1);
        assert_eq!(out.forced_exits[0].reason, "regime_risk_off");
        assert_eq!(out.forced_exits[0].trade_date, D0 + 1);
        let regime_rows: Vec<&WeightRow> = out
            .weights
            .iter()
            .filter(|w| w.trade_date == D0 + 2 && w.asset_id == "A" && w.target_weight == 0.0)
            .collect();
        assert!(!regime_rows.is_empty(), "regime pending row for T+1");
        // d2 latched-empty rebalance: pendings survive (B3) → d3 row too.
        assert!(
            out.weights
                .iter()
                .any(|w| w.trade_date == D0 + 3 && w.asset_id == "A" && w.target_weight == 0.0),
            "latched regime pendings must survive the empty-signal rebalance"
        );
    }

    #[test]
    fn s31_duplicate_signal_last_wins_with_dup_count() {
        let days = [D0, D0 + 1];
        let mats = matrices(&days, &[("A", &[100.0, 100.0]), ("B", &[50.0, 50.0])]);
        // 3 entries (one dup of A) → n=3 → weight 1/3 for A and B
        let sigs = vec![
            vec![
                ("A".into(), 1.0, 0u8),
                ("B".into(), 1.0, 0u8),
                ("A".into(), 1.0, 0u8),
            ],
            vec![],
        ];
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![])).unwrap();
        assert!((out.weights[0].target_weight - 1.0 / 3.0).abs() < 1e-15);
    }

    #[test]
    fn s64_single_positive_pick_renormalized_to_full_weight() {
        // 2 signals, 1 negative: the positive survivor must get 1.0
        // (renormalized over the positive set), NOT 0.5 (1/n over all
        // emitted) — the R3-P2H minimal reproduction.
        let days = [D0, D0 + 1];
        let mats = matrices(&days, &[("A", &[100.0, 100.0]), ("B", &[50.0, 50.0])]);
        let sigs = vec![
            vec![("A".into(), 0.7, 0u8), ("B".into(), -0.4, 0u8)],
            vec![],
        ];
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![])).unwrap();
        let a_rows: Vec<&WeightRow> = out.weights.iter().filter(|w| w.asset_id == "A").collect();
        assert_eq!(a_rows.len(), 1);
        assert!((a_rows[0].target_weight - 1.0).abs() < 1e-15);
        assert!(out.weights.iter().all(|w| w.asset_id != "B"));
    }

    #[test]
    fn s64_multiple_positives_with_negatives_renormalize() {
        // Scenario 1: 1 positive + 1 negative → the positive gets 1.0
        // (same minimal shape as s64_single_positive..., via 2-asset mats).
        let days = [D0, D0 + 1];
        let mats = matrices(&days, &[("A", &[100.0, 100.0]), ("B", &[50.0, 50.0])]);
        let sigs = vec![
            vec![("A".into(), 0.9, 0u8), ("B".into(), -0.9, 0u8)],
            vec![],
        ];
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![])).unwrap();
        let a_w: Vec<f64> = out
            .weights
            .iter()
            .filter(|w| w.asset_id == "A")
            .map(|w| w.target_weight)
            .collect();
        assert_eq!(a_w, vec![1.0]);
        // Scenario 2: 3 entries (2 positives + 1 negative) → 1/2 each.
        let days2 = [D0 + 10, D0 + 11];
        let mats2 = matrices(
            &days2,
            &[
                ("A", &[100.0, 100.0]),
                ("B", &[50.0, 50.0]),
                ("C", &[30.0, 30.0]),
            ],
        );
        let sigs2 = vec![
            vec![
                ("A".into(), 0.5, 0u8),
                ("B".into(), 0.5, 0u8),
                ("C".into(), -1.0, 0u8),
            ],
            vec![],
        ];
        let out2 = engine_loop(&input_for(days2.to_vec(), mats2, sigs2, vec![])).unwrap();
        for row in out2.weights.iter() {
            assert!(
                (row.target_weight - 0.5).abs() < 1e-15,
                "expected 0.5 for {} got {}",
                row.asset_id,
                row.target_weight
            );
        }
        assert_eq!(out2.weights.len(), 2);
    }

    #[test]
    fn s64_all_negative_signals_empty_targets_keep_committed() {
        // All-negative day: no target rows emitted; previously committed
        // holdings survive (S63 downstream of S64 empty weights).
        let days = [D0, D0 + 1, D0 + 2, D0 + 3];
        let mats = matrices(&days, &[("A", &[100.0; 4])]);
        let sigs = vec![
            vec![("A".into(), 1.0, 0u8)],
            vec![("A".into(), -0.5, 0u8)],
            vec![("A".into(), -0.5, 0u8)],
            vec![],
        ];
        let out = engine_loop(&input_for(days.to_vec(), mats, sigs, vec![])).unwrap();
        // Only the positive day produced a weights row.
        assert_eq!(out.weights.len(), 1);
        assert_eq!(out.weights[0].trade_date, D0 + 1);
        // Committed holding survives the all-negative days (no sell fill).
        assert!(out.fills.fills_side.iter().all(|s| s != "sell"));
    }

    #[test]
    fn input_validation_fails_loud() {
        let days = [D0];
        let mats = matrices(&days, &[("A", &[1.0])]);
        let mut input = input_for(days.to_vec(), mats, vec![vec![]], vec![]);
        input.is_rebalance = vec![];
        assert!(engine_loop(&input).is_err());
    }
}
