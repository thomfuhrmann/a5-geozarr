use std::cmp::Ordering;

use dashmap::DashMap;
use zarrs::array::{Array, ArrayBytes, ArrayError, ElementOwned};

use crate::{error::ZarrError, store::ZarrStore};

/// A key for the chunk cache
pub trait CacheKey {
    fn to_cache_key(self) -> u64;
}

impl CacheKey for f32 {
    fn to_cache_key(self) -> u64 {
        (self * 1000.0).round() as u64
    }
}

impl CacheKey for f64 {
    fn to_cache_key(self) -> u64 {
        (self * 1000.0).round() as u64
    }
}

macro_rules! impl_integer_cache_key {
    ($($t:ty),*) => {
        $(
            impl CacheKey for $t {
                fn to_cache_key(self) -> u64 {
                    self as u64
                }
            }
        )*
    };
}

impl_integer_cache_key!(i32, i64, u32, u64);

/// A cache for mappings from coordinate values to offsets
#[derive(Debug, Clone)]
pub struct ChunkIndex {
    cache: DashMap<u64, (Option<u64>, Option<Ordering>)>,
}

impl Default for ChunkIndex {
    fn default() -> Self {
        Self {
            cache: DashMap::new(),
        }
    }
}

impl ChunkIndex {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            cache: DashMap::with_capacity(cap),
        }
    }

    pub async fn get_chunk_index<
        T: CacheKey + ElementOwned + PartialOrd + Clone + std::fmt::Debug,
    >(
        &mut self,
        coords: &Array<ZarrStore>,
        val: T,
        reverse: bool,
        point: bool,
    ) -> Result<(Option<u64>, Option<Ordering>), ZarrError> {
        let key = val.clone().to_cache_key();
        if let Some(loc) = self.cache.get(&key) {
            Ok(*loc)
        } else {
            let (loc, order) = find_absolute_offset(coords, val, reverse, point).await?;
            self.cache.insert(key, (loc, order));
            Ok((loc, order))
        }
    }
}

/// Finds the absolute offset for both ascending and descending coordinate arrays
/// Default for point queries: last at or before
/// Default for slice queries: overlap
async fn find_absolute_offset<T: ElementOwned + PartialOrd + std::fmt::Debug + Clone>(
    coords: &Array<ZarrStore>,
    val: T,
    reverse: bool,
    point: bool,
) -> Result<(Option<u64>, Option<Ordering>), ZarrError> {
    let shape = coords.shape();
    let total_len = shape[0];
    if total_len == 0 {
        return Ok((None, None));
    }

    let bytes = ArrayBytes::new_fill_value(coords.data_type(), 1, coords.fill_value())
        .map_err(ZarrError::CodecError)?;
    let mut elements =
        T::from_array_bytes(coords.data_type(), bytes).map_err(ZarrError::ElementError)?;
    let null_val = elements
        .pop()
        .ok_or_else(|| ZarrError::CoordinateError("Expected one fill value element".into()))?;

    let order = detect_sort_order(coords, &null_val).await?;

    if is_uniform_chunk_grid(coords)? {
        let chunk_shape = coords.chunk_shape(&[0]).map_err(ZarrError::ArrayError)?;
        let chunk_size = u64::from(chunk_shape[0]);
        if chunk_size == 0 {
            return Err(ZarrError::CoordinateError(
                "Chunk size must be greater than zero".into(),
            ));
        }

        let total_chunks = total_len.div_ceil(chunk_size);
        let mut low_chunk: u64 = 0;
        let mut high_chunk: u64 = total_chunks - 1;

        while low_chunk <= high_chunk {
            let mid_chunk = low_chunk + (high_chunk - low_chunk) / 2;

            let chunk = coords
                .async_retrieve_chunk::<Vec<T>>(&[mid_chunk])
                .await
                .map_err(ZarrError::ArrayError)?;

            if chunk.is_empty() {
                return Err(ZarrError::ArrayError(ArrayError::Other(
                    "Retrieved empty chunk".into(),
                )));
            }

            let chunk_start_val = chunk.iter().find(|&v| v != &null_val).ok_or_else(|| {
                ZarrError::CoordinateError("Array only contains null-values".into())
            })?;
            let chunk_end_val = chunk
                .iter()
                .rev()
                .find(|&v| v != &null_val)
                .ok_or_else(|| {
                    ZarrError::CoordinateError("Array only contains null values".into())
                })?;

            if order.is_before_start(&val, chunk_start_val) {
                if mid_chunk == 0 {
                    return Ok((None, Some(Ordering::Less)));
                } else if low_chunk == high_chunk {
                    if point {
                        return Ok((Some(mid_chunk * chunk_size - 1), None));
                    } else {
                        return Ok((Some(mid_chunk * chunk_size), None));
                    }
                }
                high_chunk = mid_chunk - 1;
            } else if order.is_past_end(&val, chunk_end_val) {
                if mid_chunk == total_chunks - 1 {
                    return Ok((None, Some(Ordering::Greater)));
                } else if low_chunk == high_chunk {
                    if point {
                        return Ok((Some((mid_chunk + 1) * chunk_size - 1), None));
                    } else {
                        return Ok((Some((mid_chunk + 1) * chunk_size), None));
                    }
                }
                low_chunk = mid_chunk + 1;
            } else {
                let local_offset = get_local_offset(&chunk, &null_val, &val, order, reverse)
                    .ok_or_else(|| {
                        ZarrError::CoordinateError("Can not find matching value".to_string())
                    })?;

                let absolute_offset = (mid_chunk * chunk_size) + local_offset;
                return Ok((Some(absolute_offset.min(total_len - 1)), None));
            }
        }

        Ok((None, Some(Ordering::Greater)))
    } else {
        let num_chunks = coords.chunk_grid_shape()[0];
        let mut abs_offset: u64 = 0;
        let mut any_non_null = false;

        for i in 0..num_chunks {
            let chunk = coords
                .async_retrieve_chunk::<Vec<T>>(&[i])
                .await
                .map_err(ZarrError::ArrayError)?;

            if chunk.is_empty() {
                continue;
            }

            let chunk_len = chunk.len() as u64;
            let first_non_null = chunk.iter().find(|&v| v != &null_val);
            let last_non_null = chunk.iter().rev().find(|&v| v != &null_val);

            let (Some(chunk_start_val), Some(chunk_end_val)) = (first_non_null, last_non_null)
            else {
                abs_offset += chunk_len;
                continue;
            };

            any_non_null = true;

            if order.is_before_start(&val, chunk_start_val) {
                if i == 0 {
                    return Ok((None, Some(Ordering::Less)));
                } else {
                    if point {
                        return Ok((Some(abs_offset - 1), None));
                    } else {
                        return Ok((Some(abs_offset), None));
                    }
                }
            }

            if !order.is_past_end(&val, chunk_end_val) {
                let local_offset = get_local_offset(&chunk, &null_val, &val, order, reverse)
                    .ok_or_else(|| {
                        ZarrError::CoordinateError("Can not find matching value".to_string())
                    })?;

                return Ok((Some((abs_offset + local_offset).min(total_len - 1)), None));
            }

            abs_offset += chunk_len;
        }

        if !any_non_null {
            return Err(ZarrError::CoordinateError(
                "Array only contains null values".into(),
            ));
        }

        Ok((None, Some(Ordering::Greater)))
    }
}

/// Checks if all chunks have uniform size
fn is_uniform_chunk_grid(coords: &Array<ZarrStore>) -> Result<bool, ZarrError> {
    let chunk_grid_shape = coords.chunk_grid_shape();
    if chunk_grid_shape.len() != 1 {
        return Err(ZarrError::CoordinateError(format!(
            "Expected a chunk grid shape of length 1, got: {}",
            chunk_grid_shape.len()
        )));
    }

    let num_chunks = chunk_grid_shape[0];
    let mut chunk_size = None;
    for i in 0..num_chunks {
        let chunk_shape = coords.chunk_shape(&[i]).map_err(ZarrError::ArrayError)?;
        if chunk_shape.len() != 1 {
            return Err(ZarrError::CoordinateError(format!(
                "Expected a chunk shape of length 1, got: {}",
                chunk_grid_shape.len()
            )));
        }

        let local_chunk_size = u64::from(chunk_shape[0]);
        if let Some(val) = chunk_size {
            if val != local_chunk_size {
                return Ok(false);
            }
        } else {
            chunk_size = Some(local_chunk_size);
        }
    }
    Ok(true)
}

/// Calculates the local chunk offset based on the given order
fn get_local_offset<T: ElementOwned + PartialOrd>(
    chunk: &[T],
    null_val: &T,
    val: &T,
    order: SortOrder,
    reverse: bool,
) -> Option<u64> {
    if order == SortOrder::Ascending {
        if reverse {
            chunk
                .iter()
                .enumerate()
                .rev()
                .find(|(_, x)| *x != null_val && val >= *x)
                .map(|(idx, _)| idx as u64)
        } else {
            chunk
                .iter()
                .enumerate()
                .find(|(_, x)| *x != null_val && val <= *x)
                .map(|(idx, _)| idx as u64)
        }
    } else {
        if reverse {
            chunk
                .iter()
                .enumerate()
                .rev()
                .find(|(_, x)| *x != null_val && val <= *x)
                .map(|(idx, _)| idx as u64)
        } else {
            chunk
                .iter()
                .enumerate()
                .find(|(_, x)| *x != null_val && val >= *x)
                .map(|(idx, _)| idx as u64)
        }
    }
}

/// Possible sort orders of coordinate arrays
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SortOrder {
    Ascending,
    Descending,
}

impl SortOrder {
    #[inline]
    fn is_before_start<T: PartialOrd>(self, val: &T, start: &T) -> bool {
        match self {
            Self::Ascending => val < start,
            Self::Descending => val > start,
        }
    }

    #[inline]
    fn is_past_end<T: PartialOrd>(self, val: &T, end: &T) -> bool {
        match self {
            Self::Ascending => val > end,
            Self::Descending => val < end,
        }
    }
}

/// Detects the sort order of the coordinate array
async fn detect_sort_order<T: ElementOwned + PartialOrd>(
    coords: &Array<ZarrStore>,
    null_val: &T,
) -> Result<SortOrder, ZarrError> {
    let num_chunks = coords.chunk_grid_shape()[0];

    let mut first_val: Option<T> = None;
    for i in 0..num_chunks {
        let chunk = coords
            .async_retrieve_chunk::<Vec<T>>(&[i])
            .await
            .map_err(ZarrError::ArrayError)?;
        if let Some(v) = chunk.iter().find(|&v| v != null_val) {
            first_val = Some(v.clone());
            break;
        }
    }
    let first = first_val
        .ok_or_else(|| ZarrError::CoordinateError("Array only contains null values".into()))?;

    let mut last_val: Option<T> = None;
    for i in (0..num_chunks).rev() {
        let chunk = coords
            .async_retrieve_chunk::<Vec<T>>(&[i])
            .await
            .map_err(ZarrError::ArrayError)?;
        if let Some(v) = chunk.iter().rev().find(|&v| v != null_val) {
            last_val = Some(v.clone());
            break;
        }
    }
    let last = last_val
        .ok_or_else(|| ZarrError::CoordinateError("Array only contains null values".into()))?;

    if first > last {
        Ok(SortOrder::Descending)
    } else {
        Ok(SortOrder::Ascending)
    }
}
