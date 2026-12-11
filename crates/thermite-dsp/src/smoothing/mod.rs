//! Smoothing and robust filters: moving statistics, running median, the Hampel outlier
//! filter, Savitzky-Golay polynomial smoothing and differentiation.

mod median;
mod moving;
mod savgol;

pub use median::{MovingMedian, hampel};
pub use moving::MovingStats;
pub use savgol::{SavgolEdge, savgol_coeffs, savgol_filter, savgol_filter_p};
