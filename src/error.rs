//! Error types for `Zarr` operations

use std::{array::TryFromSliceError, num::ParseFloatError, path::PathBuf};

use icechunk::{StorageError, repository::RepositoryError};
use zarrs::array::{ElementError, data_type::api::DataTypeFillValueError};

/// Errors that can occur when working with Zarr stores
#[non_exhaustive]
#[derive(thiserror::Error, Debug)]
pub enum ZarrError {
    /// IO error
    #[error("IO error {0}: {1}")]
    IoError(#[source] std::io::Error, PathBuf),
    /// Object store error
    #[error("Object store create error: {0}")]
    ObjectStoreError(#[source] object_store::Error),
    /// Zarr array error
    #[error("Zarr array error: {0}")]
    ArrayError(#[source] zarrs::array::ArrayError),
    /// Zarr array creation error
    #[error("Zarr array create error: {0}")]
    ArrayCreateError(#[source] zarrs::array::ArrayCreateError),
    /// Zarr group create error
    #[error("Zarr group create error: {0}")]
    GroupCreateError(#[source] zarrs::group::GroupCreateError),
    /// Zarr node path error
    #[error("Zarr node path error: {0}")]
    NodePathError(#[source] zarrs::node::NodePathError),
    /// Zarr node create error
    #[error("Zarr node create error: {0}")]
    NodeCreateError(#[source] zarrs::node::NodeCreateError),
    /// Zarr attribute error
    #[error("Zarr attribute error: {0}")]
    AttributeError(String),
    /// Chrono parse error
    #[error("Chrono parsing error: {0}")]
    ChronoError(#[source] chrono::ParseError),
    /// Float parse error
    #[error("Float parsing error: {0}")]
    ParseFloatError(#[source] ParseFloatError),
    /// General projection error
    #[error("Conversion error: {0}")]
    ProjectionError(#[source] proj4rs::errors::Error),
    /// Time metadata error
    #[error("Time metadata error: {0}")]
    TimeError(String),
    /// Dimension error
    #[error("Dimension error: {0}")]
    DimensionError(String),
    /// Encode error
    #[error("Encode error: {0}")]
    EncodeError(#[source] std::io::Error),
    /// Decode error
    #[error("Decode error: {0}")]
    DecodeError(String),
    /// Cast error
    #[error("Cast error: {0}")]
    CastError(String),
    /// Warp error
    #[error("Warp error: {0}")]
    WarpError(String),
    /// Parameter error
    #[error("Parameter error: {0}")]
    ParameterError(String),
    /// Json parsing error
    #[error("Json error: {0}")]
    JsonError(#[source] serde_json::Error),
    /// Fill value conversion error
    #[error("Fill value source slice error: {0}")]
    FillValueError(#[source] TryFromSliceError),
    /// Bounding box error
    #[error("Can not convert source cells to bounding box: {0}")]
    BoundingBoxError(u64),
    /// Coordinate conversion error
    #[error("Can not convert source cell id to coordinates: {0}")]
    ConvertLonLatError(String),
    /// Node path error
    #[error("Can not find node: {0}")]
    NodeError(String),
    /// GeoZarr metadata error
    #[error("Missing GeoZarr metadata element: {0}")]
    GeoZarrMetadataError(String),
    /// Icechunk storage error
    #[error("Icechunk storage error: {0}")]
    IcechunkStorageError(#[source] StorageError),
    /// Icechunk repository error
    #[error("Icechunk repository error: {0}")]
    IcechunkRepositoryError(#[source] RepositoryError),
    /// Icechunk virtual chunk container error
    #[error("Virtual chunk error: {0}")]
    VirtualChunkError(String),
    /// Data type error
    #[error("Data type error: {0}")]
    DataTypeError(String),
    /// Coordinate error
    #[error("Coordinate error: {0}")]
    CoordinateError(String),
    /// Shape error
    #[error("Shape error: {0}")]
    ShapeError(ndarray::ShapeError),
    /// Fill value conversion error
    #[error("Codec error: {0}")]
    CodecError(#[source] DataTypeFillValueError),
    /// Element error
    #[error("Element error: {0}")]
    ElementError(#[source] ElementError),
}
