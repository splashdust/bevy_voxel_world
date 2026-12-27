//! Terrain settings refusals
//!
//! This module describes why a terrain cannot use a set of settings. A live
//! handle reports the problems and keeps its previous settings.

use std::fmt;

#[cfg(feature = "precompute")]
use bvw_terrain_core::precompute::StreamPowerGridTooLarge;
use bvw_terrain_core::{AlgorithmVersion, SettingsProblem};

/// A reason a terrain refuses settings, built in code or handed to live
/// columns' handle. A terrain that refuses settings lists every reason, and
/// a handle that refuses them keeps the settings it had.
#[derive(Clone, Debug, PartialEq)]
pub enum TerrainRefusal {
    /// The settings name an algorithm version this release doesn't make.
    AlgorithmVersion(AlgorithmVersion),
    /// A problem the one checker finds in the settings, against their
    /// material table.
    Problem(SettingsProblem),
    /// An enabled stream power grid exceeds the target's address space.
    #[cfg(feature = "precompute")]
    StreamPowerGrid(StreamPowerGridTooLarge),
    /// A material the settings name, which the binding leaves unbound.
    UnboundMaterial {
        /// The material ID.
        id: u32,
        /// The material's name in the material table.
        name: String,
    },
    /// The hint tables over the terrain rectangle couldn't be allocated:
    /// they need `bytes` bytes, about 44 a chunk column at LOD level 0 and
    /// a third more for the coarser levels.
    HintTables {
        /// How many bytes the tables need.
        bytes: u64,
    },
}

impl fmt::Display for TerrainRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlgorithmVersion(version) => write!(
                f,
                "The settings name algorithm version {}, which this release doesn't make",
                version.0
            ),
            Self::Problem(problem) => write!(f, "{problem}"),
            #[cfg(feature = "precompute")]
            Self::StreamPowerGrid(problem) => write!(f, "{problem}"),
            Self::UnboundMaterial { id, name } => {
                write!(f, "The binding leaves material {name:?}, ID {id}, unbound")
            }
            Self::HintTables { bytes } => write!(
                f,
                "The hint tables over the terrain rectangle need {bytes} bytes, \
                 which couldn't be allocated"
            ),
        }
    }
}

impl std::error::Error for TerrainRefusal {}
