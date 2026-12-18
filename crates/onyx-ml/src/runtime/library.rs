//! ONNX Runtime itself: Microsoft's official 1.31.0 release, loaded the first time a session opens.
//!
//! Onyx doesn't link ONNX Runtime. It loads the shared library at run time, from (in this order):
//!
//! 1. `ONYX_RUNTIME_PATH`: the library file, or a directory holding it. For images that ship the library elsewhere.
//! 2. `{store}/runtime/1.31.0/`, where [`install_runtime`] puts it. Its sha256 is checked before it loads.
//!
//! Why Microsoft's build: dynamically quantized int8 models (GLiNER's `model_int8.onnx`, for one) are only correct
//! after ONNX Runtime fuses `DynamicQuantizeLinear` + `MatMulInteger` into `DynamicQuantizeMatMul` or
//! `MatMulIntegerToFloat`. Microsoft's release applies those fusions; the builds `ort` downloads by default (pyke's)
//! don't, and return wrong numbers for those models without any error.
//!
//! One process loads one library: the first store to open a session decides where it comes from, and later stores use
//! the same one.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use ort::environment::Environment;
use sha2::{Digest, Sha256};

use super::STORE_DIR;
use crate::{Error, Result, Store};

/// The ONNX Runtime release Onyx runs on.
pub const ONNX_RUNTIME_VERSION: &str = "1.31.0";

/// The commit the v1.31.0 release was built from, as ONNX Runtime's build info reports it.
const RELEASE_COMMIT: &str = "402979a";

/// The environment variable that points Onyx at an ONNX Runtime library: the file, or a directory holding it.
pub const RUNTIME_PATH_ENV: &str = "ONYX_RUNTIME_PATH";

/// One of Microsoft's release archives, pinned by sha256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Build {
    /// Microsoft's name for the platform, as in `onnxruntime-{platform}-1.31.0.tgz`.
    platform: &'static str,
    archive_sha256: &'static str,
    /// The shared library's file name in the archive's `lib/` directory.
    library: &'static str,
    library_sha256: &'static str,
}

impl Build {
    fn archive(&self) -> String {
        format!("onnxruntime-{}-{ONNX_RUNTIME_VERSION}.tgz", self.platform)
    }

    fn url(&self) -> String {
        format!(
            "https://github.com/microsoft/onnxruntime/releases/download/v{ONNX_RUNTIME_VERSION}/{}",
            self.archive()
        )
    }
}

/// The archives Onyx installs from. The archive hashes match the digests GitHub lists for the v1.31.0 release.
const BUILDS: [Build; 3] = [
    Build {
        platform: "osx-arm64",
        archive_sha256: "1031b36dd3bdaa8d976a6130d9cf2a05e9be320b93ae804f8427b91dc3432afc",
        library: "libonnxruntime.1.31.0.dylib",
        library_sha256: "2a50a63e7f41f8d4d551d3ee47248df3864f6540109fce8ad520ca3b51af4b70",
    },
    Build {
        platform: "linux-x64",
        archive_sha256: "cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57",
        library: "libonnxruntime.so.1.31.0",
        library_sha256: "469849977cb60744ea160927e1a3a0643fd4c55c0aff743251c6d293402e334e",
    },
    Build {
        platform: "linux-aarch64",
        archive_sha256: "c5b8b3cca31f3d643a3b313b8f42e2d0f16a4fcefd02cda343d97bd5306afaab",
        library: "libonnxruntime.so.1.31.0",
        library_sha256: "595c7f7a6775f5c7b3d567c3ed94c04f722092575abcc092560f5208a54daf99",
    },
];

/// The pinned build for this machine.
fn build() -> Result<&'static Build> {
    let platform = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "osx-arm64",
        ("linux", "x86_64") => "linux-x64",
        ("linux", "aarch64") => "linux-aarch64",
        (os, arch) => {
            return Err(Error::Runtime(format!(
                "Onyx installs ONNX Runtime {ONNX_RUNTIME_VERSION} on macOS arm64, Linux x86_64 and Linux aarch64, \
                 not on {os} {arch}: set {RUNTIME_PATH_ENV} to an ONNX Runtime {ONNX_RUNTIME_VERSION} library instead"
            )));
        }
    };
    Ok(BUILDS
        .iter()
        .find(|build| build.platform == platform)
        .expect("every platform above is pinned"))
}

/// Where a store keeps ONNX Runtime: `{store}/runtime/1.31.0`.
pub fn runtime_dir(store: &Store) -> PathBuf {
    store.root().join(STORE_DIR).join(ONNX_RUNTIME_VERSION)
}

/// The library Onyx would load for `store`: `ONYX_RUNTIME_PATH` when it is set, otherwise the copy in the store. The
/// file may not exist yet.
pub fn library_path(store: &Store) -> Result<PathBuf> {
    Ok(locate(Some(store))?.path)
}

/// Downloads Microsoft's ONNX Runtime 1.31.0 for this machine into the store, checks it against the pinned sha256, and
/// returns the library's path. Does nothing when the right library is already there.
///
/// Blocks while it downloads (about 10 MB on Linux, 35 MB on macOS): from async code, call it inside
/// `tokio::task::spawn_blocking`.
pub fn install_runtime(store: &Store) -> Result<PathBuf> {
    install_runtime_into(&runtime_dir(store))
}

/// Like [`install_runtime`], into any directory: for an image that keeps the library outside the store, with
/// `ONYX_RUNTIME_PATH` pointing at `dir`.
pub fn install_runtime_into(dir: &Path) -> Result<PathBuf> {
    let build = build()?;
    let library = dir.join(build.library);
    if library.is_file() && sha256_of(&library)? == build.library_sha256 {
        return Ok(library);
    }
    fs::create_dir_all(dir).map_err(Error::io("couldn't create", dir))?;

    let archive = dir.join(format!(".{}.{}.partial", build.archive(), std::process::id()));
    let result = download(&build.url(), &archive)
        .and_then(|()| check_sha256(&archive, build.archive_sha256, &build.url()))
        .and_then(|()| unpack(&archive, build.library, build.library_sha256, dir));
    let _ = fs::remove_file(&archive);
    let library = result?;
    tracing::info!(target: "onyx", path = %library.display(), "installed ONNX Runtime {ONNX_RUNTIME_VERSION}");
    Ok(library)
}

fn download(url: &str, to: &Path) -> Result<()> {
    let failed = |error: &dyn std::fmt::Display| Error::Runtime(format!("couldn't download {url}: {error}"));
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(600)))
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .provider(ureq::tls::TlsProvider::NativeTls)
                    .build(),
            )
            .build(),
    );
    let response = agent.get(url).call().map_err(|error| failed(&error))?;
    let mut body = response.into_body().into_reader();
    let mut file = File::create(to).map_err(Error::io("couldn't create", to))?;
    io::copy(&mut body, &mut file).map_err(|error| failed(&error))?;
    file.sync_all().map_err(Error::io("couldn't write", to))
}

/// Extracts `library` from the archive's `lib/` directory into `dir`, checking it against `sha256`. Nothing else in the
/// archive is written.
fn unpack(archive: &Path, library: &str, sha256: &str, dir: &Path) -> Result<PathBuf> {
    let file = File::open(archive).map_err(Error::io("couldn't open", archive))?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
    let unreadable = |error: io::Error| Error::Integrity {
        path: archive.to_owned(),
        reason: format!("not a readable .tgz: {error}"),
    };
    for entry in tar.entries().map_err(unreadable)? {
        let mut entry = entry.map_err(unreadable)?;
        let path = entry.path().map_err(unreadable)?.into_owned();
        let mut parts = path.components().rev();
        let is_library = parts.next().is_some_and(|name| name.as_os_str() == library)
            && parts.next().is_some_and(|parent| parent.as_os_str() == "lib");
        if !is_library || !entry.header().entry_type().is_file() {
            continue;
        }
        let target = dir.join(library);
        let partial = dir.join(format!(".{library}.{}.partial", std::process::id()));
        let written = write_hashed(&mut entry, &partial);
        let checked = written.and_then(|actual| {
            if actual == sha256 {
                Ok(())
            } else {
                Err(Error::Integrity {
                    path: archive.join(&path),
                    reason: format!("expected sha256 {sha256}, got {actual}"),
                })
            }
        });
        if let Err(error) = checked.and_then(|()| {
            make_executable(&partial)?;
            fs::rename(&partial, &target).map_err(Error::io("couldn't move into place", &target))
        }) {
            let _ = fs::remove_file(&partial);
            return Err(error);
        }
        return Ok(target);
    }
    Err(Error::Integrity {
        path: archive.to_owned(),
        reason: format!("the archive has no lib/{library}"),
    })
}

fn write_hashed(from: &mut impl Read, to: &Path) -> Result<String> {
    let mut file = File::create(to).map_err(Error::io("couldn't create", to))?;
    let sha256 = copy_hashed(from, &mut file).map_err(Error::io("couldn't extract", to))?;
    file.sync_all().map_err(Error::io("couldn't write", to))?;
    Ok(sha256)
}

/// Copies `from` into `to` and returns the sha256 of what passed through.
fn copy_hashed(from: &mut impl Read, to: &mut impl Write) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    loop {
        let read = from.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
        to.write_all(&buffer[..read])?;
    }
}

#[cfg(unix)]
fn make_executable(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).map_err(Error::io("couldn't set permissions on", path))
}

#[cfg(not(unix))]
fn make_executable(_: &Path) -> Result<()> {
    Ok(())
}

fn sha256_of(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(Error::io("couldn't open", path))?;
    copy_hashed(&mut file, &mut io::sink()).map_err(Error::io("couldn't read", path))
}

fn check_sha256(path: &Path, expected: &str, source: &str) -> Result<()> {
    let actual = sha256_of(path)?;
    if actual == expected {
        Ok(())
    } else {
        Err(Error::Integrity {
            path: PathBuf::from(source),
            reason: format!("expected sha256 {expected}, got {actual}"),
        })
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Where the library comes from, and the sha256 it must have when Onyx installed it.
struct Located {
    path: PathBuf,
    pinned: Option<&'static str>,
}

fn locate(store: Option<&Store>) -> Result<Located> {
    if let Some(path) = std::env::var_os(RUNTIME_PATH_ENV).filter(|path| !path.is_empty()) {
        let path = PathBuf::from(path);
        let path = if path.is_dir() {
            path.join(build()?.library)
        } else {
            path
        };
        return Ok(Located { path, pinned: None });
    }
    let build = build()?;
    let default = Store::new(crate::store::DEFAULT_ROOT);
    Ok(Located {
        path: runtime_dir(store.unwrap_or(&default)).join(build.library),
        pinned: Some(build.library_sha256),
    })
}

fn hint() -> String {
    let command = if cfg!(feature = "laravel") {
        "run `laravel onyx:runtime`, "
    } else {
        ""
    };
    format!(
        "{command}call `onyx::runtime::install_runtime(&store)`, or set {RUNTIME_PATH_ENV} to Microsoft's ONNX Runtime \
         {ONNX_RUNTIME_VERSION} library"
    )
}

/// ONNX Runtime allows one environment per process: it is created on first use and kept. A failure isn't kept, so a
/// runtime installed after a failed call is picked up by the next one.
static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// The process's ONNX Runtime environment, loading the library first if no call has yet. `store` is where to look
/// for it when `ONYX_RUNTIME_PATH` isn't set; without one, the default store (`models`).
pub(crate) fn environment(store: Option<&Store>) -> Result<Environment> {
    let mut slot = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(environment) = slot.as_ref() {
        return Ok(environment.clone());
    }
    let Located { path, pinned } = locate(store)?;
    if !path.is_file() {
        return Err(Error::RuntimeNotInstalled { path, hint: hint() });
    }
    if let Some(expected) = pinned {
        check_sha256(&path, expected, &path.display().to_string()).map_err(|error| match error {
            Error::Integrity { path, reason } => Error::Integrity {
                path,
                reason: format!("{reason}; install it again with {}", hint()),
            },
            other => other,
        })?;
    }
    let environment = ort::init_from(&path)
        .map_err(|error| Error::Runtime(format!("couldn't load ONNX Runtime from {}: {error}", path.display())))?
        .with_name("onyx")
        .build()
        .map_err(|error| Error::Runtime(format!("couldn't start ONNX Runtime: {error}")))?;
    let info = ort::info();
    if !info.contains(&format!("git-commit-id={RELEASE_COMMIT}")) {
        tracing::warn!(
            target: "onyx",
            path = %path.display(),
            "this isn't ONNX Runtime {ONNX_RUNTIME_VERSION} ({info}): results may differ from Microsoft's release"
        );
    }
    tracing::info!(target: "onyx", path = %path.display(), "loaded ONNX Runtime: {info}");
    *slot = Some(environment.clone());
    Ok(environment)
}

#[cfg(test)]
mod tests {
    use flate2::Compression;
    use flate2::write::GzEncoder;

    use super::*;

    /// A .tgz laid out like Microsoft's: a versioned library, a symlink to it, and files Onyx must not extract.
    fn archive(dir: &Path, library: &[u8]) -> PathBuf {
        let path = dir.join("onnxruntime-test.tgz");
        let mut tar = tar::Builder::new(GzEncoder::new(File::create(&path).unwrap(), Compression::fast()));
        let mut add = |name: &str, data: &[u8]| {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, name, data).unwrap();
        };
        add("./onnxruntime-test/include/onnxruntime_c_api.h", b"header");
        add(
            "./onnxruntime-test/lib/libonnxruntime.dylib.dSYM/libfake.so.1",
            b"debug symbols",
        );
        add("./onnxruntime-test/lib/libfake.so.1", library);
        add("./onnxruntime-test/lib/libonnxruntime_providers_shared.so", b"provider");
        let mut link = tar::Header::new_gnu();
        link.set_entry_type(tar::EntryType::Symlink);
        link.set_size(0);
        link.set_cksum();
        tar.append_link(&mut link, "./onnxruntime-test/lib/libfake.so", "libfake.so.1")
            .unwrap();
        tar.into_inner().unwrap().finish().unwrap();
        path
    }

    fn sha256(data: &[u8]) -> String {
        hex(&Sha256::digest(data))
    }

    #[test]
    fn extracts_only_the_library() {
        let dir = tempfile::tempdir().unwrap();
        let archive = archive(dir.path(), b"the library");
        let out = dir.path().join("out");
        fs::create_dir(&out).unwrap();

        let library = unpack(&archive, "libfake.so.1", &sha256(b"the library"), &out).unwrap();
        assert_eq!(library, out.join("libfake.so.1"));
        assert_eq!(fs::read(&library).unwrap(), b"the library");
        let names: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, ["libfake.so.1"]);
    }

    #[test]
    fn refuses_a_library_that_is_not_the_pinned_one() {
        let dir = tempfile::tempdir().unwrap();
        let archive = archive(dir.path(), b"something else");
        let out = dir.path().join("out");
        fs::create_dir(&out).unwrap();

        let error = unpack(&archive, "libfake.so.1", &sha256(b"the library"), &out).unwrap_err();
        assert!(
            matches!(&error, Error::Integrity { reason, .. } if reason.contains("expected sha256")),
            "{error}"
        );
        assert_eq!(fs::read_dir(&out).unwrap().count(), 0, "nothing is left behind");

        let error = unpack(&archive, "libmissing.so", &sha256(b"x"), &out).unwrap_err();
        assert!(error.to_string().contains("no lib/libmissing.so"), "{error}");
    }

    #[test]
    fn refuses_an_archive_that_is_not_the_pinned_one() {
        let dir = tempfile::tempdir().unwrap();
        let archive = archive(dir.path(), b"the library");
        let error = check_sha256(&archive, BUILDS[0].archive_sha256, &BUILDS[0].url()).unwrap_err();
        let Error::Integrity { path, reason } = &error else {
            panic!("{error}")
        };
        assert!(
            path.to_string_lossy().ends_with("onnxruntime-osx-arm64-1.31.0.tgz"),
            "{error}"
        );
        assert!(
            reason.starts_with(&format!("expected sha256 {}", BUILDS[0].archive_sha256)),
            "{error}"
        );
    }

    #[test]
    fn loads_microsofts_release() {
        environment(None).unwrap();
        let info = ort::info();
        assert!(info.contains("git-commit-id=402979a"), "{info}");
    }

    #[test]
    fn pins_microsofts_release() {
        for build in BUILDS {
            assert!(
                build
                    .url()
                    .starts_with("https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-")
            );
            for sha in [build.archive_sha256, build.library_sha256] {
                assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()), "{sha}");
            }
        }
        let store = Store::new("/srv/models");
        assert_eq!(runtime_dir(&store), Path::new("/srv/models/runtime/1.31.0"));
    }
}
