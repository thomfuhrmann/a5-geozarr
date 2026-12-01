use std::sync::Arc;

use object_store::ObjectStore;
use zarrs::storage::{
    AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableStorageTraits, StorageError,
    StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix, byte_range::ByteRangeIterator,
};
use zarrs_object_store::AsyncObjectStore;

use crate::icechunk_store::AsyncIcechunkStore;

/// Wrapper enum for different types of zarr stores
pub enum ZarrStore {
    Zarr(AsyncObjectStore<Arc<dyn ObjectStore>>),
    Icechunk(AsyncIcechunkStore),
}

#[icechunk_storage::maybe_send_async_trait]
impl AsyncReadableStorageTraits for ZarrStore {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        match self {
            ZarrStore::Zarr(store) => store.get_partial_many(key, byte_ranges).await,
            ZarrStore::Icechunk(store) => store.get_partial_many(key, byte_ranges).await,
        }
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match self {
            ZarrStore::Zarr(store) => store.size_key(key).await,
            ZarrStore::Icechunk(store) => store.size_key(key).await,
        }
    }

    fn supports_get_partial(&self) -> bool {
        match self {
            ZarrStore::Zarr(store) => store.supports_get_partial(),
            ZarrStore::Icechunk(store) => store.supports_get_partial(),
        }
    }
}

#[icechunk_storage::maybe_send_async_trait]
impl AsyncListableStorageTraits for ZarrStore {
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        match self {
            ZarrStore::Zarr(store) => store.list().await,
            ZarrStore::Icechunk(store) => store.list().await,
        }
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        match self {
            ZarrStore::Zarr(store) => store.list_prefix(prefix).await,
            ZarrStore::Icechunk(store) => store.list_prefix(prefix).await,
        }
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        match self {
            ZarrStore::Zarr(store) => store.list_dir(prefix).await,
            ZarrStore::Icechunk(store) => store.list_dir(prefix).await,
        }
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        match self {
            ZarrStore::Zarr(store) => store.size_prefix(prefix).await,
            ZarrStore::Icechunk(store) => store.size_prefix(prefix).await,
        }
    }
}
