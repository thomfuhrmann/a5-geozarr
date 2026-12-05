use std::{
    cmp::Ordering,
    collections::HashMap,
    fmt::Debug,
    hash::Hasher,
    ops::{Range, RangeFull},
    sync::Arc,
    vec,
};

use dashmap::DashMap;

#[cfg(not(target_arch = "wasm32"))]
use icechunk::new_local_filesystem_storage;
use icechunk::storage::new_http_storage;
use icechunk::{
    Repository, RepositoryConfig, repository::VersionInfo, virtual_chunks::VirtualChunkContainer,
};
#[cfg(not(target_arch = "wasm32"))]
use icechunk::{
    Storage,
    config::{S3Credentials, S3Options, S3StaticCredentials},
};
use ndarray::{ArrayD, IxDyn, Slice, SliceInfo, SliceInfoElem};
#[cfg(not(target_arch = "wasm32"))]
use object_store::local::LocalFileSystem;
use object_store::{Error, ObjectStore, http::HttpBuilder};

use url::Url;
use zarrs::{
    array::{
        Array, ElementOwned,
        data_type::{
            Float32DataType, Float64DataType, Int16DataType, Int32DataType, Int64DataType,
            UInt8DataType, UInt16DataType, UInt32DataType, UInt64DataType,
        },
    },
    node::{Node, NodePath},
};
use zarrs_object_store::AsyncObjectStore;

use crate::{
    chunk_index::ChunkIndex,
    dimension::{DimMeta, get_coord_values},
    error::ZarrError,
    geozarr::{
        GeozarrMetadata, calculate_resolution_levels, get_proj, get_spatial_dims,
        get_spatial_dims_indices, native_cell_res, select_best_level, zarr_nodes,
    },
    icechunk_store::AsyncIcechunkStore,
    query::{CoordValue, CoordValues, DataQuery, QuerySelection, StoreTarget},
    store::ZarrStore,
    warp_grid::{TARGET_CRS, WarpGrid},
};

use crate::sample;

#[derive(Debug, Clone)]
pub enum StoreType {
    Zarr,
    Icechunk,
}

/// Key on spatial:crs and spatial:transform
#[derive(Debug, Clone)]
pub struct WarpCacheKey(pub String, pub [f64; 6]);

impl PartialEq for WarpCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
            && self
                .1
                .iter()
                .zip(other.1.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for WarpCacheKey {}

impl std::hash::Hash for WarpCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
        for val in &self.1 {
            val.to_bits().hash(state);
        }
    }
}

/// Key for chunk index relative to source `Url` and `NodePath`
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct ChunkIndexKey(Url, Option<String>, NodePath);

impl ChunkIndexKey {
    pub fn new(url: Url, prefix: Option<String>, node_path: NodePath) -> Self {
        Self(url, prefix, node_path)
    }
}

#[derive(Debug, Clone)]
pub struct ObjectStoreConfig {
    pub region: String,
    pub endpoint_url: Url,
    pub force_path_style: bool,
    pub anonymous: bool,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
}

impl ObjectStoreConfig {
    pub fn new(endpoint_url: Url) -> Self {
        ObjectStoreConfig {
            region: "eu-central-1".into(),
            endpoint_url,
            force_path_style: true,
            anonymous: false,
            access_key_id: None,
            secret_access_key: None,
        }
    }
}

/// Client for GeoZarr data retrieval
#[derive(Default, Clone)]
pub struct GeoZarrClient {
    /// One warp grid per spatial crs and spatial transform
    pub warp_grids: Arc<DashMap<WarpCacheKey, WarpGrid>>,
    /// Registry for zarr stores
    pub store_registry: Arc<DashMap<String, Arc<ZarrStore>>>,
    /// Cache for mappings from coordinate values to chunk indices
    pub chunk_indices: Arc<DashMap<ChunkIndexKey, ChunkIndex>>,
    /// Options for object stores
    pub object_store_configs: Arc<DashMap<Url, Option<ObjectStoreConfig>>>,
}

impl Debug for GeoZarrClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeoZarrClient")
            .field("warp_grids", &self.warp_grids)
            .field("chunk_indices", &self.chunk_indices)
            .field("object_store_configs", &self.object_store_configs)
            .finish()
    }
}

impl GeoZarrClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_object_store_config(self, bucket: Url, config: ObjectStoreConfig) -> Self {
        self.object_store_configs.insert(bucket, Some(config));
        self
    }

    pub fn build_object_store(
        url: &Url,
        _prefix: Option<&'_ str>,
    ) -> Result<Arc<dyn ObjectStore>, ZarrError> {
        match url.scheme() {
            #[cfg(not(target_arch = "wasm32"))]
            "file" => {
                let path = url
                    .to_file_path()
                    .map_err(|_| object_store::Error::Generic {
                        store: "LocalFileSystem",
                        source: "Invalid file URL path".into(),
                    })
                    .map_err(ZarrError::ObjectStoreError)?;
                let store =
                    LocalFileSystem::new_with_prefix(path).map_err(ZarrError::ObjectStoreError)?;
                Ok(Arc::new(store))
            }
            "http" | "https" => {
                let store = HttpBuilder::new()
                    .with_url(url.as_str())
                    .build()
                    .map_err(ZarrError::ObjectStoreError)?;
                Ok(Arc::new(store))
            }
            scheme => Err(ZarrError::ObjectStoreError(Error::Generic {
                store: "ObjectStoreRegistry",
                source: format!("Unsupported object store scheme: {scheme}").into(),
            })),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn build_icechunk_s3_storage(
        &self,
        url: &Url,
        prefix: Option<&str>,
    ) -> Result<Arc<dyn Storage>, ZarrError> {
        use icechunk::ObjectStorage;

        let settings = self
            .object_store_configs
            .get(url)
            .and_then(|entry| entry.clone());

        let (options, credentials) = match settings {
            Some(cfg) => {
                let credentials = match (cfg.access_key_id, cfg.secret_access_key) {
                    (Some(access_key_id), Some(secret_access_key)) => {
                        Some(S3Credentials::Static(S3StaticCredentials {
                            access_key_id,
                            secret_access_key,
                            session_token: None,
                            expires_after: None,
                        }))
                    }
                    _ => None,
                };
                let options = S3Options::default()
                    .with_region(cfg.region)
                    .with_endpoint_url(cfg.endpoint_url)
                    .with_anonymous(cfg.anonymous)
                    .with_force_path_style(cfg.force_path_style);
                (options, credentials)
            }
            None => (S3Options::default(), None),
        };

        let bucket = normalize_s3_prefix(url.as_str());
        let storage = ObjectStorage::new_s3(
            bucket,
            prefix.map(|val| val.to_string()),
            credentials,
            Some(options),
            vec![],
            vec![],
        )
        .await
        .map_err(ZarrError::IcechunkStorageError)?;

        Ok(Arc::new(storage))
    }

    // Icechunk only allows async creation of `ObjectStorage`
    pub async fn build_icechunk_store(
        &self,
        url: &Url,
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] prefix: Option<&'_ str>,
        virtual_chunks_url: Option<&Url>,
    ) -> Result<AsyncIcechunkStore, ZarrError> {
        let storage = match url.scheme() {
            #[cfg(not(target_arch = "wasm32"))]
            "file" => {
                let path = url.to_file_path().map_err(|_| {
                    ZarrError::ObjectStoreError(Error::Generic {
                        store: "LocalFileSystem",
                        source: "Invalid file URL path".into(),
                    })
                })?;
                new_local_filesystem_storage(&path)
                    .await
                    .map_err(ZarrError::IcechunkStorageError)?
            }
            "http" | "https" => new_http_storage(url.as_str(), None, None)
                .map_err(ZarrError::IcechunkStorageError)?,
            #[cfg(not(target_arch = "wasm32"))]
            "s3" => self.build_icechunk_s3_storage(url, prefix).await?,
            scheme => {
                return Err(ZarrError::ObjectStoreError(Error::Generic {
                    store: "ObjectStoreRegistry",
                    source: format!("Unsupported object store scheme: {scheme}").into(),
                }));
            }
        };

        let mut config = RepositoryConfig::default();
        if let Some(virtual_chunks_url) = virtual_chunks_url {
            let container = VirtualChunkContainer::new(
                virtual_chunks_url.to_string(),
                icechunk::ObjectStoreConfig::Http(Default::default()),
            )
            .map_err(ZarrError::VirtualChunkError)?;

            config
                .set_virtual_chunk_container(container)
                .map_err(ZarrError::VirtualChunkError)?;
        }

        let builder = Repository::open(storage).config(config);
        let builder = if let Some(virtual_chunks_url) = virtual_chunks_url {
            builder.authorize_virtual_chunk_access(HashMap::from([(
                virtual_chunks_url.to_string(),
                None,
            )]))
        } else {
            builder
        };

        let repo = builder
            .execute()
            .await
            .map_err(ZarrError::IcechunkRepositoryError)?;

        let session = repo
            .readonly_session(&VersionInfo::BranchTipRef("main".to_string()))
            .await
            .map_err(ZarrError::IcechunkRepositoryError)?;

        let store = AsyncIcechunkStore::new(session);
        Ok(store)
    }

    pub async fn get_or_build_store(
        &self,
        store_params: StoreTarget,
    ) -> Result<Arc<ZarrStore>, ZarrError> {
        let StoreTarget {
            store_type,
            url,
            prefix,
            virtual_chunks_url,
        } = store_params;

        let key = format!("{url}/{}", prefix.clone().unwrap_or("".to_string()));

        if let Some(store) = self.store_registry.get(&key) {
            return Ok(Arc::clone(&store));
        }

        let new_store = match store_type {
            StoreType::Zarr => {
                let obj_store = Self::build_object_store(&url, prefix.as_deref())?;
                Arc::new(ZarrStore::Zarr(AsyncObjectStore::new(obj_store)))
            }
            StoreType::Icechunk => Arc::new(ZarrStore::Icechunk(
                self.build_icechunk_store(&url, prefix.as_deref(), virtual_chunks_url.as_ref())
                    .await?,
            )),
        };

        let entry = self.store_registry.entry(key);
        let stored_store = entry.or_insert(new_store);

        Ok(Arc::clone(&stored_store))
    }

    // Find array indices for non-spatial coordinates
    pub async fn load_dim_indices(
        &self,
        zarr_store: Arc<ZarrStore>,
        url: &Url,
        prefix: Option<&'_ str>,
        asset_path: &NodePath,
        query_coords: HashMap<String, QuerySelection>,
    ) -> Result<HashMap<String, (Range<u64>, CoordValues)>, ZarrError> {
        let mut dims_index = HashMap::new();

        // process dimensions
        for (dim_name, sel) in query_coords {
            let dim_path = asset_path
                .join(&dim_name)
                .map_err(ZarrError::NodePathError)?;
            let key = ChunkIndexKey::new(
                url.clone(),
                prefix.map(|val| val.to_string()),
                dim_path.clone(),
            );
            let (range, subset) =
                match Array::async_open(Arc::clone(&zarr_store), dim_path.as_str()).await {
                    Ok(array) => {
                        let meta = DimMeta::get_metadata(&dim_name, &array)?;
                        let total_len = array.shape()[0];

                        let range = match sel {
                            QuerySelection::Point(coord) => {
                                let (offset, _) = self
                                    .get_offset(&array, key, coord, &meta, true, true)
                                    .await?;
                                offset.map(|offset| offset..(offset + 1))
                            }
                            QuerySelection::Range { start, end } => match (start, end) {
                                (Some(start), Some(end)) => {
                                    let (start, start_ordering) = self
                                        .get_offset(&array, key.clone(), start, &meta, false, false)
                                        .await?;
                                    let (end, end_ordering) = self
                                        .get_offset(&array, key, end, &meta, true, false)
                                        .await?;
                                    match (start, end) {
                                        (Some(start), Some(end)) => Some(start..end + 1),
                                        (Some(start), None) => Some(start..total_len),
                                        (None, Some(end)) => Some(0..end + 1),
                                        (None, None) => {
                                            if start_ordering == Some(Ordering::Less)
                                                && end_ordering == Some(Ordering::Greater)
                                            {
                                                Some(0..total_len)
                                            } else {
                                                None
                                            }
                                        }
                                    }
                                }
                                (Some(start), None) => {
                                    let (start, ordering) = self
                                        .get_offset(&array, key, start, &meta, false, false)
                                        .await?;
                                    if let Some(start) = start {
                                        Some(start..total_len)
                                    } else {
                                        if ordering == Some(Ordering::Less) {
                                            Some(0..total_len)
                                        } else {
                                            None
                                        }
                                    }
                                }
                                (None, Some(end)) => {
                                    let (end, ordering) = self
                                        .get_offset(&array, key, end, &meta, true, false)
                                        .await?;
                                    if let Some(end) = end {
                                        Some(0..end + 1)
                                    } else {
                                        if ordering == Some(Ordering::Greater) {
                                            Some(0..total_len)
                                        } else {
                                            None
                                        }
                                    }
                                }
                                (None, None) => Some(0..total_len),
                            },
                        };

                        if let Some(range) = range {
                            let coords = get_coord_values(&array, range.clone(), &meta).await?;
                            (range, coords)
                        } else {
                            (0..0, CoordValues::None)
                        }
                    }
                    // if dimension is present in data variable but no physical array is present
                    Err(_) => (0..1, CoordValues::None),
                };

            dims_index.insert(dim_name.clone(), (range, subset));
        }

        Ok(dims_index)
    }

    pub async fn get_offset(
        &self,
        array: &Array<ZarrStore>,
        key: ChunkIndexKey,
        val: CoordValue,
        meta: &DimMeta,
        reverse: bool,
        point: bool,
    ) -> Result<(Option<u64>, Option<Ordering>), ZarrError> {
        let mut index = self.chunk_indices.entry(key).or_default();
        let data_type = array.data_type();
        let coerced = val.coerce_to(data_type)?;
        match coerced {
            CoordValue::DateTime(val) => {
                let DimMeta::Time(meta) = meta else {
                    return Err(ZarrError::AttributeError(
                        "Missing metadata for time array".into(),
                    ));
                };
                let raw = meta.datetime_to_raw(&val);
                if data_type.is::<Float32DataType>() {
                    index
                        .get_chunk_index(array, raw as f32, reverse, point)
                        .await
                } else if data_type.is::<Float64DataType>() {
                    index.get_chunk_index(array, raw, reverse, point).await
                } else if data_type.is::<Int32DataType>() {
                    index
                        .get_chunk_index(array, raw as i32, reverse, point)
                        .await
                } else if data_type.is::<Int64DataType>() {
                    index
                        .get_chunk_index(array, raw as i64, reverse, point)
                        .await
                } else if data_type.is::<UInt32DataType>() {
                    index
                        .get_chunk_index(array, raw as u32, reverse, point)
                        .await
                } else if data_type.is::<UInt64DataType>() {
                    index
                        .get_chunk_index(array, raw as u64, reverse, point)
                        .await
                } else {
                    Err(ZarrError::DataTypeError(format!(
                        "Unsupported data type: {data_type}"
                    )))
                }
            }
            CoordValue::F32(val) => index.get_chunk_index(array, val, reverse, point).await,
            CoordValue::F64(val) => index.get_chunk_index(array, val, reverse, point).await,
            CoordValue::I32(val) => index.get_chunk_index(array, val, reverse, point).await,
            CoordValue::I64(val) => index.get_chunk_index(array, val, reverse, point).await,
            CoordValue::U32(val) => index.get_chunk_index(array, val, reverse, point).await,
            CoordValue::U64(val) => index.get_chunk_index(array, val, reverse, point).await,
        }
    }

    /// Retrieve data for given cells
    pub async fn fetch_data(
        &self,
        store_target: StoreTarget,
        data_query: DataQuery,
    ) -> Result<(SampledData, Option<HashMap<String, CoordValues>>), ZarrError> {
        let DataQuery {
            cell_ids,
            data_var_name,
            query_coords,
        } = data_query;

        if cell_ids.is_empty() {
            return Err(ZarrError::ParameterError(
                "Must provide at least one cell id".into(),
            ));
        }

        // Build Zarr store
        let zarr_store = self.get_or_build_store(store_target.clone()).await?;

        // Retrieve Zarr nodes
        let root_node = Node::async_open(Arc::clone(&zarr_store), "/")
            .await
            .map_err(ZarrError::NodeCreateError)?;
        let nodes = zarr_nodes(Arc::clone(&zarr_store)).await?;

        // Get spatial metadata
        let mut geozarr_metadata = GeozarrMetadata::from_node(&root_node)?;

        // Calculate absolute scales and corresponding layout items for multiscales
        let resolutions = calculate_resolution_levels(
            &root_node,
            &nodes,
            data_var_name.as_str(),
            &geozarr_metadata,
        )?;

        // Take projection metadata from first resolution level
        let spatial_crs = if let Some(res) = resolutions
            .as_ref()
            .filter(|r| !r.is_empty())
            .map(|r| &r[0])
        {
            let path = root_node
                .path()
                .join(&res.item.asset)
                .map_err(ZarrError::NodePathError)?;
            nodes
                .iter()
                .find(|node| node.path() == &path)
                .and_then(get_proj)
                .map(|scrs| scrs.into_string())
        } else {
            geozarr_metadata.proj.clone().map(|proj| proj.into_string())
        };

        let crs_str =
            spatial_crs.ok_or_else(|| ZarrError::AttributeError("Missing projection".into()))?;

        // calculate cell resolution in source crs
        let cell_res = native_cell_res(cell_ids[0], TARGET_CRS, &crs_str)?;

        // find best matching resolution and update GeoZarr metadata
        let layout_item = resolutions
            .as_ref()
            .and_then(|res_list| select_best_level(cell_res, res_list).transpose())
            .transpose()?;
        if layout_item
            .is_some_and(|item| item.spatial_shape.is_some() && item.spatial_transform.is_some())
        {
            geozarr_metadata = geozarr_metadata
                .with_spatial_shape(layout_item.and_then(|item| item.spatial_shape))
                .with_spatial_transform(layout_item.and_then(|item| item.spatial_transform));
        }

        // need spatial transform for warp cache key
        let spatial_transform = geozarr_metadata
            .spatial_transform
            .ok_or_else(|| ZarrError::AttributeError("Missing spatial:transform".into()))?;

        // retrieve relative path to asset and open array
        let asset_suffix = layout_item
            .map(|item| item.asset.trim_matches('/'))
            .unwrap_or_else(|| "");
        let asset_path = root_node
            .path()
            .join(asset_suffix)
            .map_err(ZarrError::NodePathError)?;
        let array_path = asset_path
            .join(data_var_name.as_str())
            .map_err(ZarrError::NodePathError)?;

        let array = Array::async_open(Arc::clone(&zarr_store), array_path.as_str())
            .await
            .map_err(ZarrError::ArrayCreateError)?;

        let dimension_names = array
            .dimension_names()
            .as_ref()
            .ok_or_else(|| ZarrError::DimensionError("Missing dimension_names".into()))?;

        // find indices of queried coordinates along non-spatial dimensions
        let StoreTarget {
            url,
            prefix,
            store_type: _,
            virtual_chunks_url: _,
        } = store_target;
        let dim_indices = self
            .load_dim_indices(
                Arc::clone(&zarr_store),
                &url,
                prefix.as_deref(),
                &asset_path,
                query_coords,
            )
            .await?;

        let expected_non_spatial = dimension_names.len().checked_sub(2).ok_or_else(|| {
            ZarrError::DimensionError(format!(
                "Array must have at least 2 dimensions, got {}",
                dimension_names.len()
            ))
        })?;

        if dim_indices.len() != expected_non_spatial {
            return Err(ZarrError::DimensionError(format!(
                "Number of non-spatial dimensions in query must be 2 less than the array dimensions, received: {}, expected: {}",
                dim_indices.len(),
                dimension_names.len() - 2
            )));
        }

        let spatial_dims = match &geozarr_metadata.spatial_dims {
            Some(dims) => dims,
            None => {
                let node = nodes
                    .iter()
                    .find(|node| node.path() == &array_path)
                    .ok_or_else(|| ZarrError::NodeError("Missing node".into()))?;

                &get_spatial_dims(node)
                    .map_err(|_| ZarrError::NodeError("Missing node".into()))?
                    .ok_or_else(|| ZarrError::NodeError("Missing node".into()))?
            }
        };

        // initialize or update warp grid
        let key = WarpCacheKey(crs_str, spatial_transform);
        let bbox = {
            let mut warp_grid = self.warp_grids.entry(key.clone()).or_default();
            warp_grid.update_warp_grid(&cell_ids, &geozarr_metadata)?
        };

        let warp_grid = self.warp_grids.get(&key).ok_or(ZarrError::WarpError(
            "Missing warp grid (unexpected)".into(),
        ))?;

        let spatial_indices = get_spatial_dims_indices(spatial_dims, dimension_names)?;

        if let Some(bbox) = bbox {
            sample!(
                self, array, &cell_ids, warp_grid, bbox, dimension_names, spatial_dims, dim_indices, spatial_indices,
                Float32DataType => (f32, F32),
                Float64DataType => (f64, F64),
                UInt8DataType => (u8, U8),
                UInt16DataType => (u16, U16),
                UInt32DataType => (u32, U32),
                UInt64DataType => (u64, U64),
                Int16DataType => (i16, I16),
                Int32DataType => (i32, I32),
                Int64DataType => (i64, I64),
            )
        } else {
            Ok((SampledData::None, None))
        }
    }

    async fn retrieve_array_subset<T: ElementOwned>(
        &self,
        array: &Array<ZarrStore>,
        bbox: [u64; 4],
        dimension_names: &[Option<String>],
        spatial_dims: &[String],
        dim_indices: &HashMap<String, (Range<u64>, CoordValues)>,
    ) -> Result<ArrayD<T>, ZarrError> {
        let x_end = bbox[2]
            .checked_add(1)
            .ok_or_else(|| ZarrError::DimensionError("x range overflow".into()))?;
        let y_end = bbox[3]
            .checked_add(1)
            .ok_or_else(|| ZarrError::DimensionError("y range overflow".into()))?;
        let x_range = bbox[0]..x_end;
        let y_range = bbox[1]..y_end;

        let ranges: Vec<_> = dimension_names
            .iter()
            .flatten()
            .filter_map(|name| {
                if let Some((idx, _)) = dim_indices.get(name) {
                    return Some(idx.clone());
                }

                match spatial_dims.iter().position(|s| s == name.as_str()) {
                    Some(0) => Some(y_range.clone()),
                    Some(_) => Some(x_range.clone()),
                    None => None,
                }
            })
            .collect();

        let subset = array
            .async_retrieve_array_subset::<ArrayD<T>>(&ranges)
            .await
            .map_err(ZarrError::ArrayError)?;

        Ok(subset)
    }

    /// Sample the data at cell centers using a warp grid
    fn sample_at_warp_grid<T: ElementOwned>(
        &self,
        cell_ids: &[u64],
        warp_grid: &WarpGrid,
        bbox: [u64; 4],
        array: &ArrayD<T>,
        spatial_indices: &[usize],
    ) -> Result<Vec<Option<ArrayD<T>>>, ZarrError> {
        let mut sampled_data = vec![None; cell_ids.len()];

        let xmin = bbox[0] as i64;
        let ymin = bbox[1] as i64;
        let xmax = bbox[2] as i64;
        let ymax = bbox[3] as i64;

        let width = xmax - xmin;
        let height = ymax - ymin;

        if width < 0 || height < 0 {
            return Ok(sampled_data);
        }

        for (idx, cell_id) in cell_ids.iter().enumerate() {
            if let Some(&(right, down)) = warp_grid.grid.get(cell_id) {
                let rel_right = right - xmin;
                let rel_down = down - ymin;

                if rel_right >= 0 && rel_right <= width && rel_down >= 0 && rel_down <= height {
                    let map = spatial_indices
                        .iter()
                        .cloned()
                        .zip([rel_down as usize, rel_right as usize])
                        .collect::<HashMap<_, _>>();
                    let sample = Self::slice_at_point(array, &map)?;
                    sampled_data[idx] = Some(sample);
                }
            }
        }

        Ok(sampled_data)
    }

    fn slice_at_point<T: Clone>(
        array: &ArrayD<T>,
        fixed_indices: &HashMap<usize, usize>, // maps axis -> index
    ) -> Result<ArrayD<T>, ZarrError> {
        let ndim = array.ndim();
        let mut elems = Vec::with_capacity(ndim);

        for axis in 0..ndim {
            if let Some(&idx) = fixed_indices.get(&axis) {
                // Fix this axis to a specific point index
                // This drops the dimension from the resulting view
                elems.push(SliceInfoElem::Index(idx as isize));
            } else {
                // Keep the entire axis
                elems.push(SliceInfoElem::from(Slice::from(RangeFull)));
            }
        }

        let slice_info =
            SliceInfo::<_, IxDyn, IxDyn>::try_from(elems).map_err(ZarrError::ShapeError)?;

        Ok(array.slice(slice_info).to_owned())
    }
}

/// Possible values that can be sampled from Zarr
#[derive(Debug, Clone)]
pub enum SampledData {
    None,
    F32(Vec<Option<ArrayD<f32>>>),
    F64(Vec<Option<ArrayD<f64>>>),
    U8(Vec<Option<ArrayD<u8>>>),
    U16(Vec<Option<ArrayD<u16>>>),
    U32(Vec<Option<ArrayD<u32>>>),
    U64(Vec<Option<ArrayD<u64>>>),
    I16(Vec<Option<ArrayD<i16>>>),
    I32(Vec<Option<ArrayD<i32>>>),
    I64(Vec<Option<ArrayD<i64>>>),
}

#[macro_export]
macro_rules! sample {
    (
        $self:expr, $array:expr, $cell_ids:expr, $warp_grid:expr,
        $bbox:expr, $dimension_names:expr, $spatial_dims:expr, $dim_indices:expr, $spatial_dims_indices:expr,
        $( $T:ty => ($numeric_type:ty, $Variant:ident) ),* $(,)?
    ) => {
        {
            let data_type = $array.data_type();
            $(
                if data_type.is::<$T>() {
                    let data = $self
                        .retrieve_array_subset::<$numeric_type>(&$array, $bbox, $dimension_names, $spatial_dims, &$dim_indices)
                        .await?;
                    let sampled = $self
                        .sample_at_warp_grid::<$numeric_type>($cell_ids, &$warp_grid, $bbox, &data, &$spatial_dims_indices)?;
                    let coord_vals = $dim_indices.into_iter().map(|(key, val)|(key, val.1)).collect::<HashMap<_,_>>();
                    return Ok((SampledData::$Variant(sampled), Some(coord_vals)));
                }
            )*

            Err($crate::error::ZarrError::DataTypeError(
                format!("Unsupported data type: {:?}", data_type)
            ))
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
fn normalize_s3_prefix(raw_prefix: &str) -> String {
    let mut s = raw_prefix.trim();
    if let Some(rest) = s.strip_prefix("s3://") {
        s = rest;
    }
    s.into()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::{
        query::QueryCoordsBuilder,
        test_utils::{get_path, get_zarr_store, read_cell_ids},
    };

    #[tokio::test]
    async fn test_load_dim_coords() -> Result<(), ZarrError> {
        let zarr_store = get_zarr_store();
        let root_node = Node::async_open(Arc::clone(&zarr_store), "/")
            .await
            .expect("should have root group");
        let asset_suffix = "0";
        let asset_path = root_node
            .path()
            .join(asset_suffix)
            .map_err(ZarrError::NodePathError)
            .expect("should load asset path");
        let client = GeoZarrClient::new();
        let query_coords = QueryCoordsBuilder::new()
            .insert_point_dt_str("time", "2014-12-31T12:00:00Z")
            .expect("should parse")
            .build();
        let path = get_path("tests/fixtures/pyramid.zarr");
        let url = Url::from_file_path(path)
            .map_err(|_| ZarrError::ParameterError("Missing zarr store".into()))?;
        let dim_index = client
            .load_dim_indices(zarr_store, &url, None, &asset_path, query_coords)
            .await
            .expect("should load dim coords");

        let (coord, _) = dim_index.get("time").expect("should have item");
        assert_eq!(*coord, 2918..2918 + 1);
        Ok(())
    }

    // 2014-12-31T12:00:00Z, 2014-12-31T18:00:00Z
    #[tokio::test]
    async fn test_fetch_1() {
        let client = GeoZarrClient::new();
        let cells = read_cell_ids(Path::new("tests/fixtures/pyramid_cells.csv"))
            .expect("should load cell ids");
        let len = cells.len();
        let path = get_path("tests/fixtures/pyramid.zarr");
        let url = Url::from_file_path(path).expect("should have url");
        let query_coords = QueryCoordsBuilder::new()
            .insert_point_dt_str("time", "2014-12-31T12:00:00Z")
            .expect("should parse")
            .build();
        let storage = StoreTarget::new(url, None, StoreType::Zarr, None);
        let query = DataQuery::new(cells, "air".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");
        match data {
            (SampledData::F64(data), _) => assert_eq!(data.len(), len),
            _ => panic!("wrong data type"),
        }
    }

    #[tokio::test]
    async fn test_fetch_2() {
        let client = GeoZarrClient::new();
        let cells = read_cell_ids(Path::new("tests/fixtures/pyramid_cells.csv"))
            .expect("should load cell ids");
        let len = cells.len();
        let path = get_path("tests/fixtures/snowgrid.zarr");
        let url = Url::from_file_path(path).expect("should have url");
        let query_coords = QueryCoordsBuilder::new()
            .insert_point_dt_str("time", "2026-08-13T00:00:00Z")
            .expect("should parse")
            .build();
        let storage = StoreTarget::new(url, None, StoreType::Zarr, None);
        let query = DataQuery::new(cells, "liquid_water".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");

        match data {
            (SampledData::F32(data), _) => assert_eq!(data.len(), len),
            _ => panic!("wrong data type"),
        }
    }

    #[tokio::test]
    async fn test_fetch_3() {
        let client = GeoZarrClient::new();
        let cells = read_cell_ids(Path::new("tests/fixtures/pyramid_cells.csv"))
            .expect("should load cell ids");
        let len = cells.len();
        let path = get_path("tests/fixtures/spartacus.icechunk.zarr");
        let url = Url::from_file_path(path).expect("should be valid");
        let virtual_chunks_url =
            Url::parse("https://public.hub.geosphere.at/").expect("should parse url");
        let query_coords = QueryCoordsBuilder::new()
            .insert_point_dt_str("time", "2025-10-21T00:00:00Z")
            .expect("should parse")
            .build();
        let storage = StoreTarget::new(url, None, StoreType::Icechunk, Some(virtual_chunks_url));
        let query = DataQuery::new(cells, "RR".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");
        match data {
            (SampledData::I32(data), _) => {
                assert_eq!(data.len(), len)
            }
            _ => panic!("wrong data type"),
        }
    }

    #[tokio::test]
    async fn test_fetch_4() {
        let client = GeoZarrClient::new();
        let cells = read_cell_ids(Path::new("tests/fixtures/pyramid_cells.csv"))
            .expect("should load cell ids");
        let len = cells.len();
        let path = get_path("tests/fixtures/spartacus.icechunk.zarr");
        let url = Url::from_file_path(path).expect("should be valid");
        let virtual_chunks_url =
            Url::parse("https://public.hub.geosphere.at/").expect("should parse url");
        let query_coords = QueryCoordsBuilder::new()
            .insert_range_dt_str(
                "time",
                Some("2025-10-01T00:00:00Z"),
                Some("2025-12-01T00:00:00Z"),
            )
            .expect("should parse")
            .build();
        let storage = StoreTarget::new(url, None, StoreType::Icechunk, Some(virtual_chunks_url));
        let query = DataQuery::new(cells, "RR".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");
        match data {
            (SampledData::I32(data), _) => {
                assert_eq!(data.len(), len)
            }
            _ => panic!("wrong data type"),
        }
    }

    #[tokio::test]
    async fn test_fetch_5() -> Result<(), Box<dyn std::error::Error>> {
        let endpoint_url = Url::parse("https://webgis.geoinformation.dev")?;
        let config = ObjectStoreConfig {
            region: "eu-central-1".to_string(),
            endpoint_url,
            force_path_style: true,
            anonymous: true,
            access_key_id: None,
            secret_access_key: None,
        };
        let bucket = Url::parse("s3://geozarr")?;
        let client = GeoZarrClient::new().with_object_store_config(bucket.clone(), config);
        let cells = read_cell_ids(Path::new("tests/fixtures/a5_15_hzb_fid_13987.csv"))
            .expect("should load cell ids");
        let len = cells.len();
        let virtual_chunks_url = Url::parse("https://public.hub.geosphere.at/")?;
        let query_coords = QueryCoordsBuilder::new()
            .insert_range_dt_str("time", Some("2025-09-01"), Some("2025-12-01"))?
            .build();
        let storage = StoreTarget::new(
            bucket,
            Some("spartacus.icechunk.zarr".to_string()),
            StoreType::Icechunk,
            Some(virtual_chunks_url),
        );
        let query = DataQuery::new(cells, "RR".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");

        match data {
            (SampledData::I32(data), coords) => {
                println!("{coords:?}");
                assert_eq!(data.len(), len)
            }
            _ => panic!("wrong data type"),
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_fetch_http() -> Result<(), Box<dyn std::error::Error>> {
        let client = GeoZarrClient::new();
        let bucket =
            Url::parse("https://webgis.geoinformation.dev/geozarr/spartacus_mat.icechunk.zarr")?;
        let cells = vec![
            7680300159644729344,
            7680300160718471168,
            7680300161792212992,
            7680300162865954816,
        ];
        let len = cells.len();
        let query_coords = QueryCoordsBuilder::new()
            .insert_range_dt_str(
                "time",
                Some("2025-01-01T00:00:00Z"),
                Some("2025-12-01T00:00:00Z"),
            )?
            .build();
        let storage = StoreTarget::new(bucket, None, StoreType::Icechunk, None);
        let query = DataQuery::new(cells, "RR".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");

        match data {
            (SampledData::I32(data), coords) => {
                println!("{coords:?}");
                println!("{data:?}");
                assert_eq!(data.len(), len)
            }
            _ => panic!("wrong data type"),
        }
        Ok(())
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use wasm_bindgen_test::*;
    wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

    use super::*;
    use crate::query::QueryCoordsBuilder;

    #[wasm_bindgen_test]
    async fn test_http_wasm() -> Result<(), Box<dyn std::error::Error>> {
        let client = GeoZarrClient::new();
        let bucket =
            Url::parse("https://webgis.geoinformation.dev/geozarr/spartacus_mat.icechunk.zarr")?;
        let cells = vec![
            7680299144958705664,
            7680299149253672960,
            7680299150327414784,
            7680299151401156608,
        ];
        let len = cells.len();
        let query_coords = QueryCoordsBuilder::new()
            .insert_range_dt_str(
                "time",
                Some("2025-09-01T00:00:00Z"),
                Some("2025-12-01T00:00:00Z"),
            )?
            .build();
        let storage = StoreTarget::new(bucket, None, StoreType::Icechunk, None);
        let query = DataQuery::new(cells, "RR".to_string(), query_coords);
        let data = client
            .fetch_data(storage, query)
            .await
            .expect("should fetch");

        match data {
            (SampledData::I32(data), coords) => {
                console_log!("{coords:?}");
                console_log!("{data:?}");
                assert_eq!(data.len(), len)
            }
            _ => panic!("wrong data type"),
        }
        Ok(())
    }
}
