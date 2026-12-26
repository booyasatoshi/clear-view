// SPDX-License-Identifier: Apache-2.0
//! CPU-only, fail-closed validation of one FlashVSR+ HEVC checkpoint.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File, Metadata};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::thread;

type Result<T> = io::Result<T>;
fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    device: u64,
    inode: u64,
    bytes: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl Snapshot {
    fn from(m: Metadata) -> Result<Self> {
        if !m.is_file() || m.len() == 0 {
            return Err(bad("expected nonempty regular file"));
        }
        Ok(Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        })
    }

    fn unchanged(&self, file: &File, path: &Path) -> Result<()> {
        if self != &Self::from(file.metadata()?)?
            || self != &Self::from(fs::symlink_metadata(path)?)?
        {
            return Err(bad("file changed or was replaced during verification"));
        }
        Ok(())
    }
}

// The child reopens our pinned regular file as a *seekable* descriptor on Linux.
// Hashing uses positional reads so no worker depends on a shared file offset.
fn ff(file: &File, exe: &str, args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new(exe)
        .args(args)
        .env_remove("FFREPORT")
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::from(file.try_clone()?))
        .output()?;
    if !output.status.success() || !output.stderr.is_empty() {
        let desc: String = String::from_utf8_lossy(&output.stderr)
            .trim()
            .chars()
            .take(512)
            .collect();
        return Err(bad(format!("{exe} {}: {desc}", output.status)));
    }
    Ok(output.stdout)
}

fn check_metadata(probe: &[u8], count: u64, fps: &str, profile: &str) -> Result<String> {
    let (num, den) = rate(fps)?;
    let duration = count
        .checked_mul(den)
        .filter(|v| *v != 0)
        .ok_or_else(|| bad("invalid frame count"))?;
    let info: Value = serde_json::from_slice(probe)?;
    if info["streams"].as_array().map(Vec::len) != Some(1) {
        return Err(bad("expected one video stream only"));
    }
    let stream = &info["streams"][0];
    let pixels = stream["pix_fmt"].as_str();
    match (profile, pixels) {
        ("flashvsr" | "demo", Some("yuv420p10le")) | ("demo", Some("yuv420p")) => (),
        _ => return Err(bad("unsupported profile or pixel format")),
    }
    for (key, want) in [
        ("codec_name", json!("hevc")),
        ("width", json!(3840)),
        ("height", json!(2160)),
        ("r_frame_rate", json!(fps)),
        ("avg_frame_rate", json!(fps)),
        ("time_base", json!(format!("1/{num}"))),
    ] {
        if stream[key] != want {
            return Err(bad(format!(
                "{key}: expected {want}, found {}",
                stream[key]
            )));
        }
    }
    for (key, want) in [("nb_frames", count), ("duration_ts", duration)] {
        let v = &stream[key];
        if v.as_u64().or_else(|| v.as_str()?.parse().ok()) != Some(want) {
            return Err(bad(format!("{key}: expected {want}, found {v}")));
        }
    }
    // MP4 may store packets in decode order. Check the complete presentation grid.
    let packets = info["packets"]
        .as_array()
        .ok_or_else(|| bad("missing packets"))?;
    if packets.len() as u64 != count {
        return Err(bad("packet count mismatch"));
    }
    let mut pts = Vec::with_capacity(packets.len());
    for packet in packets {
        if packet["duration"].as_u64() != Some(den) {
            return Err(bad("packet duration mismatch"));
        }
        pts.push(packet["pts"].as_u64().ok_or_else(|| bad("invalid PTS"))?);
    }
    pts.sort_unstable();
    if pts.iter().enumerate().any(|(n, &ts)| ts != n as u64 * den) {
        return Err(bad("nonuniform or duplicate frame timestamps"));
    }
    stream["extradata_hash"]
        .as_str()
        .and_then(|s| s.strip_prefix("SHA256:"))
        .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| bad("missing HEVC parameters"))
}

fn rate(fps: &str) -> Result<(u64, u64)> {
    match fps {
        "24000/1001" | "24/1" | "25/1" | "30/1" | "30000/1001" | "50/1" | "60/1" | "60000/1001" => {
            let (n, d) = fps.split_once('/').unwrap();
            Ok((n.parse().unwrap(), d.parse().unwrap()))
        }
        _ => Err(bad("unsupported frame rate")),
    }
}

fn fingerprint(file: &File, size: u64) -> Result<String> {
    let mut buf = vec![0u8; 2 * 1024 * 1024];
    let mut h = Sha256::new();
    let mut offset = 0;
    while offset < size {
        let take = (size - offset).min(buf.len() as u64) as usize;
        file.read_exact_at(&mut buf[..take], offset)?;
        h.update(&buf[..take]);
        offset += take as u64;
    }
    Ok(format!("{:x}", h.finalize()))
}

fn verify(path: &Path, count: u64, fps: &str, profile: &str) -> Result<Value> {
    let snap = Snapshot::from(fs::symlink_metadata(path)?)?;
    let file = File::open(path)?;
    snap.unchanged(&file, path)?;
    let meta = ff(
        &file,
        "/usr/bin/ffprobe",
        &[
            "-v",
            "error",
            "-protocol_whitelist", "file",
            "-show_data_hash", "sha256",
            "-show_entries",
            "packet=pts,duration:stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,time_base,duration_ts,extradata_hash",
            "-of",
            "json",
            "/proc/self/fd/0",
        ],
    )?;
    let params = check_metadata(&meta, count, fps, profile)?;
    snap.unchanged(&file, path)?;
    let hash = thread::scope(|scope| -> Result<String> {
        let hasher = scope.spawn(|| fingerprint(&file, snap.bytes));
        let report = ff(
            &file,
            "/usr/bin/ffmpeg",
            &[
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-hwaccel",
                "none",
                "-protocol_whitelist",
                "file",
                "-threads",
                "5",
                "-progress",
                "pipe:1",
                "-nostats",
                "-i",
                "/proc/self/fd/0",
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ],
        )?;
        let progress = String::from_utf8_lossy(&report);
        let n = progress
            .lines()
            .rev()
            .find_map(|s| s.strip_prefix("frame="))
            .and_then(|x| x.trim().parse::<u64>().ok());
        if n != Some(count) || !progress.lines().any(|s| s == "progress=end") {
            return Err(bad(format!(
                "incomplete decode, expected {count} frames, got {n:?}"
            )));
        }
        hasher.join().map_err(|_| bad("hash worker failed"))?
    })?;
    snap.unchanged(&file, path)?;
    Ok(json!({"sha256": hash, "bytes": snap.bytes,"extradata_sha256":params}))
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let count = args
        .get(1)
        .and_then(|v| v.to_str())
        .and_then(|s| s.parse::<u64>().ok());
    match (args.as_slice(), count) {
        ([file, _, fps, profile], Some(n)) if (1..=240).contains(&n) => match verify(
            Path::new(file),
            n,
            fps.to_str().unwrap_or(""),
            profile.to_str().unwrap_or(""),
        ) {
            Ok(value) => {
                println!("{value}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("clear-view-verify: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("usage: clear-view-verify FILE COUNT FPS PROFILE");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn metadata(fps: &str) -> Value {
        let (num, den) = rate(fps).unwrap();
        json!({"streams":[{"width":3840,"height":2160,"codec_name":"hevc","pix_fmt":"yuv420p10le",
            "r_frame_rate":fps,"avg_frame_rate":fps,"time_base":format!("1/{num}"),"nb_frames":"2",
            "duration_ts":2*den,"extradata_hash":format!("SHA256:{}","a".repeat(64))}],
            "packets":[{"pts":den,"duration":den},{"pts":0,"duration":den}]})
    }
    #[test]
    fn positive_and_negative_metadata() {
        for fps in [
            "24/1",
            "25/1",
            "30/1",
            "50/1",
            "60/1",
            "24000/1001",
            "30000/1001",
            "60000/1001",
        ] {
            let original = metadata(fps);
            let check = |v: &Value, n, profile: &str| {
                check_metadata(&serde_json::to_vec(v).unwrap(), n, fps, profile)
            };
            assert!(check(&original, 2, "flashvsr").is_ok());
            for num in [0, 1, 3, u64::MAX] {
                assert!(check(&original, num, "flashvsr").is_err());
            }
            for key in original["streams"][0].as_object().unwrap().keys() {
                let mut changed = original.clone();
                changed["streams"][0][key] = Value::Null;
                assert!(check(&changed, 2, "flashvsr").is_err());
            }
            let mut changed = original.clone();
            changed["streams"][0]["pix_fmt"] = json!("yuv420p");
            assert!(check(&changed, 2, "flashvsr").is_err());
            assert!(check(&changed, 2, "demo").is_ok());
            changed["packets"][0]["pts"] = json!(0);
            assert!(check(&changed, 2, "demo").is_err());
        }
    }
    #[test]
    fn hash_and_detect_changes() -> Result<()> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("verify-test-{}", std::process::id()));
        let other = p.with_extension("new");
        fs::write(&p, b"abc")?;
        let f = File::open(&p)?;
        let snap = Snapshot::from(f.metadata()?)?;
        assert_eq!(fingerprint(&f, 3)?, format!("{:x}", Sha256::digest(b"abc")));
        fs::write(&p, b"abcd")?;
        assert!(snap.unchanged(&f, &p).is_err());
        let snap2 = Snapshot::from(f.metadata()?)?;
        fs::write(&other, b"abcd")?;
        fs::rename(&other, &p)?;
        assert!(snap2.unchanged(&f, &p).is_err());
        fs::remove_file(&p)?;
        Ok(())
    }
}
