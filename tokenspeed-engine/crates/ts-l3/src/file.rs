// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! A store in a local directory, whose objects outlive the process.
//!
//! Each object is one file named after its key: a header (length, CRC-32 of
//! key and payload), the key, then the payload. A file is written under a
//! temporary name, flushed and renamed, so a crash leaves a whole object or
//! none, and every read checks the CRC before it reports success.
//!
//! The directory holds at most `capacity_bytes` and leaves `min_free_bytes`
//! of its filesystem free: a write first removes the objects used least
//! recently, whichever deployment wrote them. A file's modification time is
//! its last use, which keeps that order across restarts. One process owns a
//! directory at a time.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::CString,
    fs::{self, File, FileTimes, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant, SystemTime},
};

use crate::{
    layout::Range,
    store::{HostBuffer, IoResult, Store, StoreError},
};

/// The format's name and version. Another version's files are not objects.
const MAGIC: [u8; 8] = *b"TSL3F\0\0\x01";
/// Magic, payload length, CRC-32, key length.
const HEADER_BYTES: usize = 8 + 8 + 4 + 4;
/// The longest name Linux filesystems take.
const MAX_NAME_BYTES: usize = 255;
const TEMPORARY: &str = ".writing-";
const LOCK: &str = ".lock";

/// Where a rank's file store lives and what it may use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileStoreSettings {
    /// This rank's own directory, created if missing.
    pub directory: PathBuf,
    /// The most bytes its objects may take.
    pub capacity_bytes: u64,
    /// The bytes writes leave free on the filesystem.
    pub min_free_bytes: u64,
    /// The write budget, which bounds the drive's wear.
    pub write_bytes_per_second: u64,
}

/// A directory the store cannot use.
#[derive(Debug, thiserror::Error)]
pub enum FileStoreError {
    /// Another process owns it.
    #[error("{0} is already used by another L3 file store")]
    InUse(PathBuf),
    /// The filesystem refused.
    #[error("the L3 file store cannot use {path}: {source}")]
    Io {
        /// What was being used.
        path: PathBuf,
        /// Why it failed.
        source: io::Error,
    },
}

struct Object {
    bytes: u64,
    /// Its place in [`Index::by_use`].
    last_use: u64,
}

/// What the directory holds, by key and by last use.
#[derive(Default)]
struct Index {
    objects: HashMap<String, Object>,
    by_use: BTreeMap<u64, String>,
    /// Keys a worker is writing, with the bytes counted in `bytes`.
    writing: HashSet<String>,
    /// Bytes of the objects and of the writes in progress.
    bytes: u64,
    next_use: u64,
}

impl Index {
    fn insert(&mut self, key: String, bytes: u64) {
        let last_use = self.next_use;
        self.next_use += 1;
        self.by_use.insert(last_use, key.clone());
        self.objects.insert(key, Object { bytes, last_use });
    }

    fn touch(&mut self, key: &str) {
        if let Some(object) = self.objects.get_mut(key) {
            let name = self
                .by_use
                .remove(&object.last_use)
                .expect("every object has its place by use");
            object.last_use = self.next_use;
            self.by_use.insert(self.next_use, name);
            self.next_use += 1;
        }
    }

    fn remove(&mut self, key: &str) {
        if let Some(object) = self.objects.remove(key) {
            self.by_use.remove(&object.last_use);
            self.bytes -= object.bytes;
        }
    }
}

/// See the module's description.
pub struct FileStore {
    settings: FileStoreSettings,
    index: Mutex<Index>,
    /// When the write budget allows the next write.
    next_write: Mutex<Instant>,
    /// Holds the directory's exclusive lock.
    _lock: File,
}

/// What reading one object found.
enum Found {
    Object,
    /// Missing, or not the object the key names.
    Invalid,
}

fn header(payload_bytes: u64, crc: u32, key: &str) -> Vec<u8> {
    let mut header = Vec::with_capacity(HEADER_BYTES + key.len());
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&payload_bytes.to_le_bytes());
    header.extend_from_slice(&crc.to_le_bytes());
    header.extend_from_slice(
        &u32::try_from(key.len())
            .expect("a key fits a file name")
            .to_le_bytes(),
    );
    header.extend_from_slice(key.as_bytes());
    header
}

fn checksum(key: &str, payload: &[u8]) -> u32 {
    let mut crc = crc32fast::Hasher::new();
    crc.update(key.as_bytes());
    crc.update(payload);
    crc.finalize()
}

fn object_bytes(key: &str, payload_bytes: usize) -> u64 {
    (HEADER_BYTES + key.len() + payload_bytes) as u64
}

/// Whether `key` can name a file of the store.
fn check_key(key: &str) -> Result<(), StoreError> {
    if key.is_empty()
        || key.len() > MAX_NAME_BYTES - TEMPORARY.len()
        || key.starts_with('.')
        || key.contains(['/', '\0'])
    {
        return Err(StoreError(format!("{key:?} cannot name an L3 file")));
    }
    Ok(())
}

/// Drop the file's pages from the page cache: the Host pool already holds the
/// bytes, and on a machine whose GPU shares system memory they would take
/// room from it. Best effort.
fn forget_pages(file: &File) {
    // SAFETY: the descriptor is open; the call reads no memory of ours.
    #[allow(unsafe_code)]
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

fn lock_directory(directory: &Path) -> Result<File, FileStoreError> {
    let path = directory.join(LOCK);
    let failed = |source| FileStoreError::Io {
        path: path.clone(),
        source,
    };
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&path)
        .map_err(failed)?;
    // SAFETY: the descriptor is open; the call reads no memory of ours.
    #[allow(unsafe_code)]
    let status = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if status != 0 {
        let error = io::Error::last_os_error();
        return Err(if error.kind() == io::ErrorKind::WouldBlock {
            FileStoreError::InUse(directory.to_owned())
        } else {
            failed(error)
        });
    }
    Ok(file)
}

impl FileStore {
    /// Take the directory and index what earlier processes left in it.
    pub fn open(settings: FileStoreSettings) -> Result<Self, FileStoreError> {
        let directory = settings.directory.clone();
        let failed = |source| FileStoreError::Io {
            path: directory.clone(),
            source,
        };
        fs::create_dir_all(&directory).map_err(failed)?;
        let lock = lock_directory(&directory)?;
        let mut found: Vec<(SystemTime, String, u64)> = Vec::new();
        for entry in fs::read_dir(&directory).map_err(failed)? {
            let entry = entry.map_err(failed)?;
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.starts_with(TEMPORARY) {
                // A write its process never finished.
                fs::remove_file(entry.path()).map_err(failed)?;
                continue;
            }
            let metadata = entry.metadata().map_err(failed)?;
            if name == LOCK || !metadata.is_file() {
                continue;
            }
            found.push((metadata.modified().map_err(failed)?, name, metadata.size()));
        }
        found.sort();
        let mut index = Index::default();
        for (_, key, bytes) in found {
            index.bytes += bytes;
            index.insert(key, bytes);
        }
        tracing::info!(
            directory = %directory.display(),
            objects = index.objects.len(),
            bytes = index.bytes,
            capacity_bytes = settings.capacity_bytes,
            "L3 file store opened"
        );
        let store = Self {
            settings,
            index: Mutex::new(index),
            next_write: Mutex::new(Instant::now()),
            _lock: lock,
        };
        // The capacity may be smaller than the last process's.
        store
            .make_room(&mut store.index.lock().expect("L3 file index lock"), 0)
            .map_err(failed)?;
        Ok(store)
    }

    fn path(&self, key: &str) -> PathBuf {
        self.settings.directory.join(key)
    }

    fn free_bytes(&self) -> io::Result<u64> {
        let path = CString::new(self.settings.directory.as_os_str().as_bytes())?;
        // SAFETY: `path` is a C string and `stats` a writable statvfs, both
        // live for the call; zeroes are a valid statvfs.
        #[allow(unsafe_code)]
        let stats = unsafe {
            let mut stats: libc::statvfs = std::mem::zeroed();
            if libc::statvfs(path.as_ptr(), &raw mut stats) != 0 {
                return Err(io::Error::last_os_error());
            }
            stats
        };
        #[allow(clippy::unnecessary_cast)]
        Ok(stats.f_bavail as u64 * stats.f_frsize as u64)
    }

    fn remove(&self, index: &mut Index, key: &str) -> io::Result<()> {
        match fs::remove_file(self.path(key)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => {
                index.remove(key);
                Ok(())
            }
        }
    }

    /// Remove the least recently used objects until `bytes` more fit; false
    /// when they cannot.
    fn make_room(&self, index: &mut Index, bytes: u64) -> io::Result<bool> {
        loop {
            let fits = index.bytes.saturating_add(bytes) <= self.settings.capacity_bytes
                && self.free_bytes()? >= self.settings.min_free_bytes.saturating_add(bytes);
            if fits {
                return Ok(true);
            }
            let Some((_, key)) = index.by_use.first_key_value() else {
                return Ok(false);
            };
            let key = key.clone();
            self.remove(index, &key)?;
        }
    }

    /// Wait for the write budget to reach this write.
    fn pace(&self, bytes: u64) {
        let start = {
            let mut next = self.next_write.lock().expect("L3 write budget lock");
            let start = (*next).max(Instant::now());
            *next = start
                + Duration::from_secs_f64(
                    bytes as f64 / self.settings.write_bytes_per_second as f64,
                );
            start
        };
        std::thread::sleep(start.saturating_duration_since(Instant::now()));
    }

    fn write(&self, key: &str, payload: &[u8]) -> io::Result<()> {
        let temporary = self.settings.directory.join(format!("{TEMPORARY}{key}"));
        let written = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&temporary)?;
            file.write_all(&header(payload.len() as u64, checksum(key, payload), key))?;
            file.write_all(payload)?;
            file.sync_data()?;
            forget_pages(&file);
            fs::rename(&temporary, self.path(key))
        })();
        if written.is_err() {
            // The next open removes what this cannot.
            let _ = fs::remove_file(&temporary);
        }
        written
    }

    fn read(&self, key: &str, payload: &mut [u8]) -> io::Result<Found> {
        let mut file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(self.path(key))
        {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Found::Invalid),
            opened => opened?,
        };
        if file.metadata()?.len() != object_bytes(key, payload.len()) {
            return Ok(Found::Invalid);
        }
        let mut stored = vec![0_u8; HEADER_BYTES + key.len()];
        file.read_exact(&mut stored)?;
        file.read_exact(payload)?;
        forget_pages(&file);
        if stored != header(payload.len() as u64, checksum(key, payload), key) {
            return Ok(Found::Invalid);
        }
        // Eviction order across restarts; the read itself succeeded.
        if let Err(error) = file.set_times(FileTimes::new().set_modified(SystemTime::now())) {
            tracing::warn!(%error, key, "recording an L3 file's use failed");
        }
        Ok(Found::Object)
    }

    /// Store one object: false when it does not fit.
    fn put(&self, key: &str, payload: &[u8]) -> io::Result<bool> {
        let bytes = object_bytes(key, payload.len());
        {
            let mut index = self.index.lock().expect("L3 file index lock");
            if index.objects.contains_key(key) {
                return Ok(true);
            }
            // Another worker's write of the same bytes: it may still fail, so
            // this one claims nothing.
            if index.writing.contains(key) || !self.make_room(&mut index, bytes)? {
                return Ok(false);
            }
            index.bytes += bytes;
            index.writing.insert(key.to_owned());
        }
        self.pace(bytes);
        let written = self.write(key, payload);
        let mut index = self.index.lock().expect("L3 file index lock");
        index.writing.remove(key);
        match written {
            Ok(()) => {
                index.insert(key.to_owned(), bytes);
                Ok(true)
            }
            Err(error) => {
                index.bytes -= bytes;
                // Another program filled the drive: a capacity fact.
                if matches!(
                    error.kind(),
                    io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
                ) {
                    return Ok(false);
                }
                Err(error)
            }
        }
    }
}

fn failed(operation: &str, key: &str, error: &io::Error) -> StoreError {
    StoreError(format!("L3 file {operation} of {key} failed: {error}"))
}

fn check_batch(keys: &[String], ranges: &[Range]) -> Result<(), StoreError> {
    if keys.len() != ranges.len() {
        return Err(StoreError("ragged L3 batch".to_owned()));
    }
    keys.iter().try_for_each(|key| check_key(key))
}

impl Store for FileStore {
    fn failures_retire(&self) -> bool {
        // Every call is synchronous: nothing touches the Host bytes after it.
        true
    }

    fn batch_exists(&self, keys: &[String]) -> Result<Vec<bool>, StoreError> {
        let index = self.index.lock().expect("L3 file index lock");
        Ok(keys
            .iter()
            .map(|key| index.objects.contains_key(key))
            .collect())
    }

    fn batch_get_into(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        check_batch(keys, ranges)?;
        let mut success = Vec::with_capacity(keys.len());
        for (key, &range) in keys.iter().zip(ranges) {
            // SAFETY: the range lies inside the live Host pool (the address
            // check), which the scheduler holds for this operation until its
            // retirement, so nothing else uses it meanwhile.
            #[allow(unsafe_code)]
            let payload = unsafe {
                std::slice::from_raw_parts_mut(host.address(range) as *mut u8, range.size)
            };
            let found = self
                .read(key, payload)
                .map_err(|error| failed("read", key, &error))?;
            let mut index = self.index.lock().expect("L3 file index lock");
            match found {
                Found::Object => index.touch(key),
                // An object of the index that the drive does not hold whole.
                Found::Invalid if index.objects.contains_key(key) => {
                    tracing::warn!(key, "dropping an invalid L3 file");
                    self.remove(&mut index, key)
                        .map_err(|error| failed("removal", key, &error))?;
                }
                Found::Invalid => {}
            }
            success.push(matches!(found, Found::Object));
        }
        let object_failures = success.iter().map(|ok| !ok).collect();
        Ok(IoResult {
            success,
            retired: true,
            object_failures,
        })
    }

    fn batch_put_from(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        check_batch(keys, ranges)?;
        let mut success = Vec::with_capacity(keys.len());
        for (key, &range) in keys.iter().zip(ranges) {
            // SAFETY: as in `batch_get_into`; the source blocks are pinned
            // and unchanged until the operation retires.
            #[allow(unsafe_code)]
            let payload =
                unsafe { std::slice::from_raw_parts(host.address(range) as *const u8, range.size) };
            success.push(
                self.put(key, payload)
                    .map_err(|error| failed("write", key, &error))?,
            );
        }
        Ok(IoResult {
            object_failures: vec![false; success.len()],
            success,
            retired: true,
        })
    }

    fn remove_by_prefix(&self, prefix: &str) -> bool {
        let mut index = self.index.lock().expect("L3 file index lock");
        let keys: Vec<String> = index
            .objects
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect();
        for key in keys {
            if let Err(error) = self.remove(&mut index, &key) {
                tracing::error!(%error, key, "clearing the L3 file namespace failed");
                return false;
            }
        }
        !index.writing.iter().any(|key| key.starts_with(prefix))
    }

    fn close(&self) {}
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    const PAYLOAD: usize = 1024;

    fn settings(directory: &Path) -> FileStoreSettings {
        FileStoreSettings {
            directory: directory.to_owned(),
            capacity_bytes: 1 << 30,
            min_free_bytes: 0,
            write_bytes_per_second: 1 << 40,
        }
    }

    /// A store whose capacity is `objects` payloads under one-letter keys.
    fn holding(directory: &Path, objects: u64) -> FileStore {
        FileStore::open(FileStoreSettings {
            capacity_bytes: objects * object_bytes("a", PAYLOAD),
            ..settings(directory)
        })
        .unwrap()
    }

    fn put(store: &FileStore, key: &str, fill: u8) -> bool {
        let mut payload = vec![fill; PAYLOAD];
        let host = HostBuffer {
            base: payload.as_mut_ptr() as usize,
            len: payload.len(),
        };
        let range = Range {
            offset: 0,
            size: PAYLOAD,
        };
        let result = store
            .batch_put_from(&[key.to_owned()], host, &[range])
            .unwrap();
        assert!(result.retired);
        result.success[0]
    }

    /// The object's bytes, or None when the store calls it missing or invalid.
    fn get(store: &FileStore, key: &str, size: usize) -> Option<Vec<u8>> {
        let mut payload = vec![0_u8; size];
        let host = HostBuffer {
            base: payload.as_mut_ptr() as usize,
            len: size,
        };
        let result = store
            .batch_get_into(&[key.to_owned()], host, &[Range { offset: 0, size }])
            .unwrap();
        assert!(result.retired);
        assert_eq!(result.object_failures[0], !result.success[0]);
        result.success[0].then_some(payload)
    }

    fn present(store: &FileStore, keys: &[&str]) -> Vec<bool> {
        let keys: Vec<String> = keys.iter().map(|&key| key.to_owned()).collect();
        store.batch_exists(&keys).unwrap()
    }

    #[test]
    fn objects_outlive_the_store_that_wrote_them() {
        let directory = tempfile::tempdir().unwrap();
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert!(put(&store, "a", 7));
        drop(store);
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert_eq!(present(&store, &["a", "b"]), [true, false]);
        assert_eq!(get(&store, "a", PAYLOAD), Some(vec![7; PAYLOAD]));
        assert_eq!(get(&store, "b", PAYLOAD), None);
    }

    #[test]
    fn one_store_owns_a_directory() {
        let directory = tempfile::tempdir().unwrap();
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert!(matches!(
            FileStore::open(settings(directory.path())),
            Err(FileStoreError::InUse(_))
        ));
        drop(store);
        FileStore::open(settings(directory.path())).unwrap();
    }

    #[test]
    fn damaged_objects_are_misses_and_can_be_written_again() {
        let flip = |path: &Path| {
            let mut bytes = fs::read(path).unwrap();
            *bytes.last_mut().unwrap() ^= 1;
            fs::write(path, bytes).unwrap();
        };
        let truncate = |path: &Path| {
            let bytes = fs::read(path).unwrap();
            fs::write(path, &bytes[..bytes.len() / 2]).unwrap();
        };
        // The file of another key, whole in itself.
        let swap = |path: &Path| {
            fs::copy(path.with_file_name("b"), path).unwrap();
        };
        let delete = |path: &Path| fs::remove_file(path).unwrap();
        let damages: [&dyn Fn(&Path); 4] = [&flip, &truncate, &swap, &delete];
        for damage in damages {
            let directory = tempfile::tempdir().unwrap();
            let store = FileStore::open(settings(directory.path())).unwrap();
            assert!(put(&store, "a", 7) && put(&store, "b", 8));
            damage(&directory.path().join("a"));
            assert_eq!(get(&store, "a", PAYLOAD), None);
            assert_eq!(present(&store, &["a", "b"]), [false, true]);
            assert!(put(&store, "a", 9));
            assert_eq!(get(&store, "a", PAYLOAD), Some(vec![9; PAYLOAD]));
        }
    }

    #[test]
    fn an_object_of_another_size_is_a_miss() {
        let directory = tempfile::tempdir().unwrap();
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert!(put(&store, "a", 7));
        assert_eq!(get(&store, "a", PAYLOAD - 1), None);
    }

    #[test]
    fn an_unfinished_write_is_removed() {
        let directory = tempfile::tempdir().unwrap();
        let unfinished = directory.path().join(format!("{TEMPORARY}a"));
        fs::write(&unfinished, b"half").unwrap();
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert!(!unfinished.exists());
        assert!(put(&store, "a", 7));
    }

    #[test]
    fn a_full_store_removes_what_was_used_least_recently() {
        let directory = tempfile::tempdir().unwrap();
        let store = holding(directory.path(), 2);
        assert!(put(&store, "a", 1) && put(&store, "b", 2));
        assert!(get(&store, "a", PAYLOAD).is_some());
        assert!(put(&store, "c", 3));
        assert_eq!(present(&store, &["a", "b", "c"]), [true, false, true]);
        assert!(!directory.path().join("b").exists());
    }

    #[test]
    fn the_order_of_use_survives_a_restart() {
        let directory = tempfile::tempdir().unwrap();
        let store = holding(directory.path(), 2);
        assert!(put(&store, "a", 1));
        // Coarse file clocks must tell the uses apart.
        std::thread::sleep(Duration::from_millis(20));
        assert!(put(&store, "b", 2));
        std::thread::sleep(Duration::from_millis(20));
        assert!(get(&store, "a", PAYLOAD).is_some());
        drop(store);
        let store = holding(directory.path(), 1);
        assert_eq!(present(&store, &["a", "b"]), [true, false]);
    }

    #[test]
    fn an_object_that_cannot_fit_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        assert!(!put(&holding(directory.path(), 0), "a", 1));
        // A filesystem never has this much free.
        let store = FileStore::open(FileStoreSettings {
            min_free_bytes: u64::MAX,
            ..settings(directory.path())
        })
        .unwrap();
        assert!(!put(&store, "a", 1));
        assert_eq!(present(&store, &["a"]), [false]);
    }

    #[test]
    fn clearing_a_prefix_keeps_the_others_across_a_restart() {
        let directory = tempfile::tempdir().unwrap();
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert!(put(&store, "old_a", 1) && put(&store, "new_a", 2));
        assert!(store.remove_by_prefix("old_"));
        drop(store);
        let store = FileStore::open(settings(directory.path())).unwrap();
        assert_eq!(present(&store, &["old_a", "new_a"]), [false, true]);
    }

    #[test]
    fn keys_that_leave_the_directory_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let store = FileStore::open(settings(directory.path())).unwrap();
        let host = HostBuffer { base: 0, len: 0 };
        let empty = Range { offset: 0, size: 0 };
        for key in ["../a", "", ".lock", &"k".repeat(MAX_NAME_BYTES)] {
            let keys = [key.to_owned()];
            assert!(store.batch_put_from(&keys, host, &[empty]).is_err());
            assert!(store.batch_get_into(&keys, host, &[empty]).is_err());
        }
    }

    #[test]
    fn the_write_budget_paces_writes() {
        let directory = tempfile::tempdir().unwrap();
        let store = FileStore::open(FileStoreSettings {
            // One object each 50 ms.
            write_bytes_per_second: 20 * object_bytes("a", PAYLOAD),
            ..settings(directory.path())
        })
        .unwrap();
        let started = Instant::now();
        assert!(put(&store, "a", 1) && put(&store, "b", 2) && put(&store, "c", 3));
        assert!(started.elapsed() >= Duration::from_millis(95));
    }

    #[test]
    fn concurrent_workers_keep_the_index_and_the_directory_equal() {
        let directory = tempfile::tempdir().unwrap();
        let store = holding(directory.path(), 6);
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            for worker in 0..4_u8 {
                let (store, barrier) = (&store, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    for round in 0..36_u8 {
                        let fill = (round * 7 + worker) % 10;
                        let key = char::from(b'a' + fill).to_string();
                        put(store, &key, fill);
                        if let Some(bytes) = get(store, &key, PAYLOAD) {
                            assert_eq!(bytes, vec![fill; PAYLOAD]);
                        }
                    }
                });
            }
        });
        let index = store.index.lock().unwrap();
        let mut files: Vec<String> = fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != LOCK)
            .collect();
        files.sort();
        let mut keys: Vec<String> = index.objects.keys().cloned().collect();
        keys.sort();
        assert_eq!(files, keys);
        assert_eq!(index.bytes, keys.len() as u64 * object_bytes("a", PAYLOAD));
        assert!(index.bytes <= store.settings.capacity_bytes && index.writing.is_empty());
    }
}
