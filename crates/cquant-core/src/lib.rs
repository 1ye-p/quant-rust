use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

/// Monetary / price value with exact decimal arithmetic.
pub type Price = Decimal;

/// UTC timestamp in microseconds since Unix epoch.
pub type Timestamp = i64;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Instrument {
    pub asset_id:    String,
    pub symbol:      String,
    pub exchange:    Exchange,
    pub asset_class: AssetClass,
    pub currency:    String,
    pub lot_size:    u32,
    pub tick_size:   Price,
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Exchange {
    SSE,
    SZSE,
    NYSE,
    NASDAQ,
    HKEX,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetClass {
    Equity,
    Futures,
    Options,
    Crypto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrderSide {
    Buy,
    Sell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrderType {
    Market,
    Limit,
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Market {
    CN,
    US,
    HK,
}
