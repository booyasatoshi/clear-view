// SPDX-License-Identifier: Apache-2.0
//! Checkpoint-safe queue. GPU inference stays in the original CUDA runtime.
use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const GIB: u64 = 1 << 30;
const PIPELINE: &str = "clear-view-v1";
fn is_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}
fn check(cond: bool, why: &str) -> R<()> {
    if cond {
        Ok(())
    } else {
        Err(why.into())
    }
}
fn stamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as libc::time_t;
    let mut buf = [0 as libc::c_char; 40];
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        libc::strftime(
            buf.as_mut_ptr(),
            buf.len(),
            c"%Y-%m-%dT%H:%M:%S%z".as_ptr(),
            &tm,
        );
        let mut s = std::ffi::CStr::from_ptr(buf.as_ptr())
            .to_string_lossy()
            .into_owned();
        if s.len() == 24 {
            s.insert(22, ':');
        }
        s
    }
}
fn write_json(file: &Path, v: &V, replace: bool) -> R<()> {
    let tmp = file.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    serde_json::to_writer_pretty(&mut f, v)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    if replace {
        fs::rename(&tmp, file)?;
    } else {
        fs::hard_link(&tmp, file)?;
        fs::remove_file(tmp)?;
    }
    File::open(file.parent().unwrap())?.sync_all()?;
    Ok(())
}
fn read_json(p: &Path) -> R<V> {
    check(
        fs::symlink_metadata(p)?.is_file(),
        "Expected a regular JSON file",
    )?;
    Ok(serde_json::from_reader(File::open(p)?)?)
}
fn file_hash(path: &Path) -> R<String> {
    check(
        fs::symlink_metadata(path)?.is_file(),
        "Expected regular file",
    )?;
    let mut hash = Sha256::new();
    let mut f = File::open(path)?;
    let mut buf = vec![0; 2 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn available(path: &Path) -> R<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(path.as_ptr(), &mut s) != 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(s.f_bavail * s.f_frsize)
    }
}
fn headroom(out: &Path, demo: bool) -> R<()> {
    if demo {
        return check(available(out)? > 64 << 20, "WAIT demo disk reserve");
    }
    let need = GIB;
    if available(out)? < need + 5 * GIB {
        return Err("WAIT disk reserve".into());
    }
    if available(Path::new("/dev/shm"))? < 14 * GIB {
        return Err("WAIT frame buffer reserve".into());
    }
    let mem = fs::read_to_string("/proc/meminfo")?;
    let kb: u64 = mem
        .split("MemAvailable:")
        .nth(1)
        .ok_or("host RAM probe")?
        .split_whitespace()
        .next()
        .ok_or("meminfo")?
        .parse()?;
    if kb < 76 * 1024 * 1024 {
        return Err("WAIT host memory".into());
    }
    Ok(())
}
fn cold_check(gpu: &str) -> R<()> {
    let r = Command::new("nvidia-smi")
        .args([
            "-i",
            gpu,
            "--query-gpu=memory.free,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()?;
    check(r.status.success(), "GPU query failed")?;
    let text = String::from_utf8(r.stdout)?;
    let (free, t) = text.trim().split_once(',').ok_or("GPU readings")?;
    if free.trim().parse::<u64>()? < 23550 || t.trim().parse::<u64>()? > 78 {
        return Err("WAIT for free or cooler GPU".into());
    }
    Ok(())
}
struct Config {
    root: PathBuf,
    ep: PathBuf,
    job: V,
    fps: String,
    profile: String,
    total: u64,
    source: PathBuf,
    dst: PathBuf,
    num: u64,
    den: u64,
}

impl Config {
    fn load(ep: &Path) -> R<Self> {
        check(
            ep.is_absolute() && ep.is_dir(),
            "Expected an absolute job directory",
        )?;
        let ep = ep.canonicalize()?;
        let root = env::current_exe()?
            .ancestors()
            .nth(4)
            .filter(|repo| repo.join("engine/Cargo.toml").is_file())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .to_path_buf()
            });
        let raw = read_json(&ep.join("job.json"))?;
        let field = |key: &str| -> R<String> {
            Ok(raw[key]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("Invalid {key}"))?
                .to_owned())
        };
        let source = PathBuf::from(field("source")?);
        let dst = PathBuf::from(field("destination")?);
        check(
            source.is_absolute()
                && dst.is_absolute()
                && source != dst
                && dst.extension().and_then(|v| v.to_str()) == Some("mkv"),
            "Expected absolute source and distinct MKV destination",
        )?;
        check(
            dst.parent().is_some_and(Path::is_dir),
            "Missing destination directory",
        )?;
        // Queue metadata must never shadow or replace the user's input.
        let original = source.canonicalize()?;
        check(
            ![
                "status.json",
                "pause.json",
                "job.json",
                "queue.lock",
                "done",
                "cuts.txt",
            ]
            .iter()
            .any(|file| original == ep.join(file))
                && !original.starts_with(ep.join("output/Part-1")),
            "Source collides with job state",
        )?;
        let total = raw["frames"]
            .as_u64()
            .filter(|n| (1..=999_999_999).contains(n))
            .ok_or("Invalid frame count")?;
        let profile = field("profile")?;
        check(
            matches!(profile.as_str(), "flashvsr" | "demo"),
            "Unsupported profile",
        )?;
        let fps = field("fps")?;
        check(
            matches!(
                fps.as_str(),
                "24000/1001"
                    | "24/1"
                    | "25/1"
                    | "30/1"
                    | "30000/1001"
                    | "50/1"
                    | "60/1"
                    | "60000/1001"
            ),
            "Unsupported frame rate",
        )?;
        let (num, den) = fps.split_once('/').unwrap();
        let (num, den) = (num.parse()?, den.parse()?);
        let gpu = field("gpu")?;
        check(
            gpu.parse::<u32>().is_ok()
                || gpu.strip_prefix("GPU-").is_some_and(|id| {
                    id.len() == 36
                        && id.bytes().enumerate().all(|(i, c)| {
                            if matches!(i, 8 | 13 | 18 | 23) {
                                c == b'-'
                            } else {
                                c.is_ascii_hexdigit()
                            }
                        })
                }),
            "Invalid GPU selector",
        )?;
        let sha = field("sha256")?.to_ascii_lowercase();
        let cuts_sha = field("cuts_sha256")?.to_ascii_lowercase();
        check(
            is_digest(&sha) && is_digest(&cuts_sha),
            "Invalid source or cuts SHA-256",
        )?;
        // Extra dashboard fields are deliberately excluded from the immutable signature.
        let mut job = json!({"id":field("id")?,"source":source,"destination":dst,"frames":total,"sha256":sha,
                       "gpu":gpu,"fps":fps,"profile":profile,"cuts_sha256":cuts_sha,"pipeline":PIPELINE});
        // Prevent a resume or mux recovery from silently changing the chosen soundtrack.
        // Preserve the original signature for pre-selection jobs.
        for key in ["audio", "audio_samples"] {
            if let Some(value) = raw.get(key) {
                job[key] = value.clone();
            }
        }
        Ok(Self {
            root,
            ep,
            job,
            fps,
            profile,
            total,
            source,
            dst,
            num,
            den,
        })
    }
    fn demo(&self) -> bool {
        self.profile == "demo"
    }
    fn validate(&self) -> R<Vec<u64>> {
        check(
            self.job["sha256"] == file_hash(&self.source)?,
            "Source SHA-256 mismatch",
        )?;
        let cutpath = self.ep.join("cuts.txt");
        check(
            fs::symlink_metadata(&cutpath)?.is_file(),
            "Expected regular cuts file",
        )?;
        let data = fs::read(&cutpath)?;
        check(
            self.job["cuts_sha256"] == format!("{:x}", Sha256::digest(&data)),
            "Scene data changed",
        )?;
        cuts(std::str::from_utf8(&data)?, self.num, self.den)
    }
    fn lock(&self) -> R<File> {
        let file = OpenOptions::new()
            .append(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(self.ep.join("queue.lock"))?;
        file.try_lock()
            .map_err(|_| "Another worker owns this queue")?;
        Ok(file)
    }
    fn verify(&self, file: &Path, count: u64) -> R<V> {
        let out = Command::new(self.root.join("verifier/target/release/clear-view-verify"))
            .arg(file)
            .arg(count.to_string())
            .arg(&self.fps)
            .arg(&self.profile)
            .stderr(Stdio::inherit())
            .output()?;
        check(
            out.status.success(),
            "Decode or metadata verification failed",
        )?;
        let v: V = serde_json::from_slice(&out.stdout)?;
        check(
            v["bytes"] == file.metadata()?.len()
                && v["sha256"].as_str().is_some_and(|h| h.len() == 64),
            "Invalid verifier report",
        )?;
        Ok(v)
    }
}
struct Device {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}
impl Device {
    fn open(cfg: &Config, mode: &str) -> R<Self> {
        if !cfg.demo() {
            cold_check(cfg.job["gpu"].as_str().unwrap())?;
        }
        let mut child = Command::new("/bin/bash")
            .arg(cfg.root.join("backend.sh"))
            .arg(mode)
            .env("CLEAR_VIEW_JOB", &cfg.ep)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut dev = Self {
            child,
            input,
            output,
        };
        check(
            dev.receive()?["event"] == "ready",
            "Invalid backend greeting",
        )?;
        Ok(dev)
    }
    fn send(&mut self, msg: V) -> R<()> {
        serde_json::to_writer(&mut self.input, &msg)?;
        self.input.write_all(b"\n")?;
        self.input.flush()?;
        Ok(())
    }
    fn receive(&mut self) -> R<V> {
        let mut s = String::new();
        loop {
            s.clear();
            if self.output.read_line(&mut s)? == 0 {
                return Err("Render backend exited unexpectedly".into());
            }
            if let Some(msg) = s.strip_prefix("CV ") {
                let v: V = serde_json::from_str(msg)?;
                if let Some(reason) = v["error"].as_str() {
                    return Err(reason.to_owned().into());
                }
                return Ok(v);
            }
            eprint!("{s}")
        }
    }
    fn finish(&mut self) -> R<()> {
        self.send(json!({"quit":true}))?;
        check(self.child.wait()?.success(), "Backend shutdown failed")
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    start: u64,
    end: u64,
    carry: bool,
    skip: u64,
}
impl Plan {
    fn choose(start: u64, total: u64, prev: bool, first: bool, cuts: &[u64]) -> Self {
        let skip = if prev && first { 61.min(start) } else { 0 };
        let cap = if start == 0 {
            93
        } else if prev {
            240
        } else {
            237
        };
        let stop = total.min(start + cap);
        let natural = if stop == total {
            None
        } else {
            cuts.iter()
                .copied()
                .filter(|&f| f >= start + 64.max(cap - 96u64.min(cap)) && f <= stop)
                .max()
        };
        Self {
            start,
            end: natural.unwrap_or(stop),
            carry: stop < total && natural.is_none(),
            skip,
        }
    }
    fn name(&self) -> String {
        format!("{:09}-{:09}.mp4", self.start, self.end)
    }
    fn count(&self) -> u64 {
        self.end - self.start
    }
    fn request(&self, src: &Path, total: u64, tmp: &Path, new_session: bool, cuts: &[u64]) -> V {
        let mut task = json!({"path":src,"first":self.start,"end":self.end,"total":total,"skip":self.skip,"carry":self.carry,"out":tmp,"new":new_session});
        // The worker may prepare input, but only the next real request can
        // begin inference. Never speculate past a scene reset or the last frame.
        if self.carry {
            let next = Self::choose(self.end, total, true, false, cuts);
            task["next"] = json!({"end":next.end, "carry":next.carry});
        }
        task
    }
}
fn cuts(text: &str, num: u64, den: u64) -> R<Vec<u64>> {
    text.lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let t = s.parse::<f64>()?;
            check(t.is_finite() && t >= 0.0, "Invalid scene timestamp")?;
            Ok((t * num as f64 / den as f64).round_ties_even() as u64)
        })
        .collect()
}
#[derive(Clone, Default)]
struct Cursor {
    params: Option<String>,
    pos: u64,
    bytes: u64,
    secs: f64,
    carry: bool,
}
impl Cursor {
    // The first verified segment defines the codec parameters for this job.
    // Match them before publication, and again while rebuilding the cursor.
    fn parameters(&self, record: &V) -> R<String> {
        let h = record["extradata_sha256"]
            .as_str()
            .filter(|s| is_digest(s))
            .ok_or("Missing HEVC parameters")?;
        check(
            self.params.as_deref().is_none_or(|first| first == h),
            "HEVC parameters changed across segments",
        )?;
        Ok(h.to_owned())
    }
    fn accept(&mut self, record: &V, file: &Path, total: u64) -> R<()> {
        let p = Plan {
            start: record["start"].as_u64().ok_or("start")?,
            end: record["end"].as_u64().ok_or("end")?,
            skip: 0,
            carry: record["carry"].as_bool().ok_or("carry")?,
        };
        check(
            p.start == self.pos
                && p.end > self.pos
                && p.end <= total
                && p.count() <= 240
                && file.file_name().unwrap() == p.name().as_str(),
            "Non-contiguous checkpoint",
        )?;
        let bytes = fs::symlink_metadata(file)?.len();
        check(
            record["bytes"] == bytes
                && bytes > 0
                && file_hash(file)? == record["sha256"].as_str().ok_or("Missing SHA")?,
            "Checkpoint size or digest mismatch",
        )?;
        check(
            record["pipeline"] == PIPELINE && record["frames"] == p.count(),
            "Invalid checkpoint signature",
        )?;
        self.params = Some(self.parameters(record)?);
        self.pos = p.end;
        self.bytes += bytes;
        self.secs += record["seconds"].as_f64().ok_or("timing")?;
        self.carry = p.carry;
        Ok(())
    }
    fn scan(dir: &Path, total: u64) -> R<Self> {
        let mut v = vec![];
        for e in fs::read_dir(dir)? {
            let p = e?.path();
            let name = p.file_name().unwrap().to_str().ok_or("name")?;
            if name.as_bytes()[0].is_ascii_digit()
                && (name.ends_with(".mp4") || name.ends_with(".json"))
            {
                check(
                    p.with_extension("json").is_file() && p.with_extension("mp4").is_file(),
                    "Incomplete checkpoint pair",
                )?;
                if name.ends_with(".mp4") {
                    v.push(p);
                }
            }
        }
        v.sort();
        let mut state = Cursor::default();
        for p in v {
            state.accept(&read_json(&p.with_extension("json"))?, &p, total)?;
        }
        Ok(state)
    }
    fn apply(&self, s: &mut V) {
        s["carry"] = json!(self.carry);
        s["completed"] = json!(self.pos);
        s["output_bytes"] = json!(self.bytes);
        s["active_seconds"] = json!(self.secs);
        if self.secs > 0.0 {
            s["fps"] = json!(self.pos as f64 / self.secs);
        }
    }
}
fn control(ep: &Path, state: &mut V, phase: &str) -> R<()> {
    state["updated"] = json!(stamp());
    state["phase"] = json!(phase);
    write_json(&ep.join("status.json"), state, true)
}
fn merge(obj: &mut V, other: &V) {
    for (k, v) in other.as_object().unwrap() {
        obj[k] = v.clone();
    }
}
// A journal and a unique file in .pending survive power loss. Only verified
// segments are linked into the final directory, without replacing any paths.
fn publish(dir: &Path) -> R<V> {
    let pending = dir.join(".pending");
    let marker = pending.join("commit.json");
    let rec = read_json(&marker)?;
    let start = rec["start"].as_u64().ok_or("journal start")?;
    let end = rec["end"].as_u64().ok_or("journal end")?;
    let tmp = pending.join(format!("{start:09}-{end:09}.mp4"));
    let dst = dir.join(tmp.file_name().unwrap());
    let side = dst.with_extension("json");
    let proof = rec["sha256"].as_str().ok_or("no hash")?;
    if !dst.try_exists()? {
        check(
            !side.try_exists()? && file_hash(&tmp)? == proof,
            "Untrusted staging data",
        )?;
        fs::hard_link(&tmp, &dst)?;
    }
    check(
        file_hash(&dst)? == proof && rec["bytes"] == dst.metadata()?.len(),
        "Publication hash mismatch",
    )?;
    if side.try_exists()? {
        check(read_json(&side)? == rec, "Existing record conflict")?;
    } else {
        write_json(&side, &rec, false)?;
    }
    File::open(dir)?.sync_all()?;
    if tmp.try_exists()? {
        check(file_hash(&tmp)? == proof, "Unrelated staged data")?;
        fs::remove_file(tmp)?;
    }
    fs::remove_file(marker)?;
    File::open(&pending)?.sync_all()?;
    Ok(rec)
}
fn stage(dir: &Path, p: Plan) -> PathBuf {
    dir.join(".pending").join(p.name())
}
fn commit(
    cfg: &Config,
    dir: &Path,
    p: Plan,
    mut data: V,
    cur: &mut Cursor,
    total: u64,
    overlap: bool,
) -> R<()> {
    check(
        cur.pos == p.start && p.end <= total && p.end > p.start,
        "Commit sequence",
    )?;
    let file = stage(dir, p);
    let t = Instant::now();
    let v = cfg.verify(&file, p.count())?;
    cur.parameters(&v)?;
    let staged = read_json(&dir.join(".pending/rendered.json"))?;
    check(
        staged["start"] == p.start && staged["end"] == p.end && staged["digest"] == v["sha256"],
        "Staged video changed before verification",
    )?;
    check(data["frames"] == p.count(), "Unverified frame count")?;
    File::open(&file)?.sync_all()?;
    let elapsed = t.elapsed().as_secs_f64();
    merge(&mut data, &v);
    let seconds =
        data["render_seconds"].as_f64().ok_or("no timing")? + if overlap { 0. } else { elapsed };
    merge(
        &mut data,
        &json!({"start":p.start,"end":p.end,"finished":stamp(),"seconds":seconds,"carry":p.carry,
 "fps":p.count() as f64/seconds,"verification_s":elapsed,"overlap":overlap,"warmup":p.skip,"pipeline":PIPELINE}),
    );
    write_json(&dir.join(".pending/commit.json"), &data, false)?;
    let rec = publish(dir)?;
    cur.accept(&rec, &dir.join(p.name()), total)?;
    println!(
        "{} Rust verified {} {:.3} fps, verification {:.3}s overlap={}",
        stamp(),
        p.name(),
        p.count() as f64 / seconds,
        elapsed,
        overlap
    );
    Ok(())
}
fn prepare_stage(dir: &Path, p: Plan) -> R<PathBuf> {
    let tmp = stage(dir, p);
    check(
        !dir.join(p.name()).try_exists()?,
        "Refusing to replace previous segment",
    )?;
    if tmp.try_exists()? {
        // Preserve an uncommitted interrupted encode separately.
        let keep = tmp.with_extension(format!(
            "interrupted-{}",
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        check(
            fs::symlink_metadata(&tmp)?.is_file(),
            "Unexpected staging file type",
        )?;
        fs::hard_link(&tmp, &keep)?;
        fs::remove_file(&tmp)?;
        File::open(dir.join(".pending"))?.sync_all()?;
    }
    Ok(tmp)
}
fn verified_plan(dir: &Path, total: u64, list: &[u64], cur: &Cursor) -> R<()> {
    let mut pos = 0;
    let mut prev = false;
    while pos < cur.pos {
        let p = Plan::choose(pos, total, prev, false, list);
        let v = read_json(&dir.join(p.name()).with_extension("json"))?;
        check(
            v["carry"] == p.carry && v["start"] == p.start && v["end"] == p.end,
            "Changed scene or carry flag",
        )?;
        pos = p.end;
        prev = p.carry;
    }
    check(
        pos == cur.pos && cur.carry == prev,
        "Unexpected incoming context",
    )
}
fn finish_unverified(
    cfg: &Config,
    dir: &Path,
    cur: &mut Cursor,
    total: u64,
    list: &[u64],
) -> R<()> {
    let marker = dir.join(".pending/rendered.json");
    if !marker.try_exists()? {
        return Ok(());
    }
    let note = read_json(&marker)?;
    let a = note["start"].as_u64().ok_or("rendered start")?;
    let b = note["end"].as_u64().ok_or("rendered end")?;
    let file_name = format!("{a:09}-{b:09}.mp4");
    if cur.pos == b {
        check(
            read_json(&dir.join(file_name).with_extension("json"))?["sha256"] == note["digest"],
            "Staged digest mismatch",
        )?;
    } else {
        let mut p = Plan::choose(cur.pos, total, cur.carry, false, list);
        p.skip = note["warmup"].as_u64().ok_or("warmup")?;
        check(
            p.start == a
                && p.end == b
                && note["carry"] == p.carry
                && note["digest"] == file_hash(&stage(dir, p))?,
            "Render journal mismatch",
        )?;
        commit(cfg, dir, p, note["metrics"].clone(), cur, total, false)?;
    }
    fs::remove_file(marker)?;
    File::open(dir.join(".pending"))?.sync_all()?;
    Ok(())
}

/// A request is consumed only after the selected checkpoint and device shutdown.
/// The next invocation revalidates receipts before creating a fresh session.
fn should_pause(ep: &Path, carry: bool) -> R<bool> {
    let path = ep.join("pause.json");
    if !path.try_exists()? {
        return Ok(false);
    }
    match read_json(&path) {
        Ok(doc) => match doc["kind"].as_str() {
            Some("pause") => Ok(true),
            Some("scene") => Ok(!carry),
            _ => Err("Expected pause or scene".into()),
        },
        // A concurrent cancellation may win between the two filesystem reads.
        Err(_) if !path.try_exists()? => Ok(false),
        Err(err) => Err(err),
    }
}
fn paused(cfg: &Config, state: &mut V, cur: &Cursor) -> R<()> {
    cur.apply(state);
    state["through_frame"] = json!(cur.pos);
    state["resume_warmup"] = json!(if cur.carry { cur.pos.min(61) } else { 0 });
    control(&cfg.ep, state, "paused")?;
    let request = cfg.ep.join("pause.json");
    if request.try_exists()? {
        fs::remove_file(request)?;
    }
    File::open(&cfg.ep)?.sync_all()?;
    Ok(())
}
fn directory(path: &Path) -> R<()> {
    if !path.try_exists()? {
        fs::create_dir(path)?;
        File::open(path.parent().unwrap())?.sync_all()?;
    }
    check(
        fs::symlink_metadata(path)?.is_dir(),
        "Expected a real directory",
    )
}
fn publication(cfg: &Config, proof: &V, require_file: bool) -> R<()> {
    let folder = cfg.dst.parent().unwrap();
    let parent = fs::symlink_metadata(folder)?;
    check(
        parent.is_dir()
            && folder.canonicalize()? == folder
            && proof["directory_id"] == json!([parent.dev(), parent.ino()])
            && proof["path"] == json!(cfg.dst)
            && proof["frames"] == cfg.total
            && proof["id"] == cfg.job["id"]
            && proof["source_sha256"] == cfg.job["sha256"]
            && proof["audio"] == cfg.job["audio"]
            && proof["audio_samples"] == cfg.job["audio_samples"]
            && proof["sha256"].as_str().is_some_and(is_digest),
        "Invalid publication proof or destination folder changed",
    )?;
    if require_file || cfg.dst.try_exists()? || cfg.dst.is_symlink() {
        let meta = fs::symlink_metadata(&cfg.dst)?;
        check(
            meta.is_file()
                && meta.len() > 0
                && proof["bytes"] == meta.len()
                && proof["file_id"] == json!([meta.dev(), meta.ino()])
                && proof["sha256"] == file_hash(&cfg.dst)?,
            "Destination changed or conflicts with the verified video",
        )?;
    }
    Ok(())
}

fn completion(cfg: &Config, dir: &Path) -> R<bool> {
    let marker = dir.join("finished.json");
    let pending = dir.join(".pending/mux.json");
    if marker.try_exists()? {
        let receipt = read_json(&marker)?;
        publication(cfg, &receipt, true)?;
        if pending.try_exists()? {
            let mut proof = read_json(&pending)?;
            proof["finished"] = receipt["finished"].clone();
            check(receipt == proof, "Conflicting publication records")?;
        }
        return Ok(true);
    }
    check(
        !cfg.ep.join("done").try_exists()?,
        "Missing completion receipt",
    )?;
    if pending.try_exists()? {
        publication(cfg, &read_json(&pending)?, false)?;
    } else {
        check(
            !cfg.dst.try_exists()? && !cfg.dst.is_symlink(),
            "Destination already exists without a receipt",
        )?;
    }
    Ok(false)
}

fn retire_mux(dir: &Path) -> R<()> {
    let journal = dir.join(".pending/mux.json");
    if journal.try_exists()? {
        fs::remove_file(&journal)?;
        File::open(journal.parent().unwrap())?.sync_all()?;
    }
    Ok(())
}

fn finish_mux(cfg: &Config, dir: &Path) -> R<()> {
    let mut proof = read_json(&dir.join(".pending/mux.json"))?;
    publication(cfg, &proof, true)?;
    File::open(&cfg.dst)?.sync_all()?;
    File::open(cfg.dst.parent().unwrap())?.sync_all()?;
    proof["finished"] = json!(stamp());
    write_json(&dir.join("finished.json"), &proof, false)?;
    retire_mux(dir)
}

fn dry_run(cfg: &Config) -> R<()> {
    let list = cfg.validate()?;
    let dir = cfg.ep.join("output/Part-1");
    let mut cur = Cursor::default();
    let mut recovery = false;
    if dir.try_exists()? {
        let signature = dir.join("source.json");
        if signature.try_exists()? {
            check(
                read_json(&signature)? == cfg.job,
                "Checkpoint configuration mismatch",
            )?;
        }
        recovery = dir.join(".pending/commit.json").try_exists()?
            || dir.join(".pending/rendered.json").try_exists()?;
        if !recovery {
            cur = Cursor::scan(&dir, cfg.total)?;
            verified_plan(&dir, cfg.total, &list, &cur)?;
        }
    }
    let finished = completion(cfg, &dir)?;
    let mut status = json!({"id":cfg.job["id"],"phase":"dry-run","part":1,"total":cfg.total,"finished":finished,
        "recovery_required":recovery || dir.join(".pending/mux.json").try_exists()?,"profile":cfg.profile,"source_fps":cfg.fps});
    if !recovery {
        check(
            !finished || cur.pos == cfg.total,
            "Incomplete segment set for completed job",
        )?;
        cur.apply(&mut status);
        if cur.pos < cfg.total {
            let p = Plan::choose(cur.pos, cfg.total, cur.carry, true, &list);
            status["segment"] = json!([p.start, p.end]);
            status["warmup"] = json!(p.skip);
        }
    }
    println!("{status}");
    Ok(())
}
fn production(cfg: &Config, state: &mut V) -> R<()> {
    let total = cfg.total;
    let path = &cfg.source;
    let dst = &cfg.dst;
    let out = cfg.ep.join("output");
    let dir = out.join("Part-1");
    control(&cfg.ep, state, "checking")?;
    let list = cfg.validate()?;
    for d in [&out, &dir, &dir.join(".pending")] {
        directory(d)?;
    }
    let signature = dir.join("source.json");
    if !signature.try_exists()? {
        check(
            fs::read_dir(&dir)?.count() == 1
                && fs::read_dir(dir.join(".pending"))?.next().is_none(),
            "Missing job signature for existing output",
        )?;
        write_json(&signature, &cfg.job, false)?;
    }
    check(
        read_json(&signature)? == cfg.job,
        "Checkpoint configuration mismatch",
    )?;
    let finished = completion(cfg, &dir)?;
    let publishing = dir.join(".pending/commit.json").try_exists()?;
    let staged = dir.join(".pending/rendered.json").try_exists()?;
    if publishing {
        publish(&dir)?;
    }
    let mut cur = Cursor::scan(&dir, total)?;
    verified_plan(&dir, total, &list, &cur)?;
    finish_unverified(cfg, &dir, &mut cur, total, &list)?;
    cur.apply(state);
    let in_mux = dir.join(".pending/mux.json").try_exists()?;
    check(
        !(finished || in_mux) || cur.pos == total,
        "Incomplete segment set for final publication",
    )?;
    if finished {
        return retire_mux(&dir);
    }
    if (publishing || staged || cur.pos == total) && should_pause(&cfg.ep, cur.carry)? {
        return paused(cfg, state, &cur);
    }
    if cur.pos < total {
        headroom(&dir, cfg.demo())?;
        control(&cfg.ep, state, "loading")?;
        let mut device = Device::open(cfg, "production")?;
        let mut first = true;
        let mut pos = cur.pos;
        let mut prev = cur.carry;
        let mut pending: Option<(Plan, V)> = None;
        let rendered = dir.join(".pending/rendered.json");
        while pos < total {
            // Close the overlap window if a request landed after rendering.
            if pending.is_some() && should_pause(&cfg.ep, true)? {
                let (p, data) = pending.take().unwrap();
                commit(cfg, &dir, p, data, &mut cur, total, false)?;
                fs::remove_file(&rendered)?;
                File::open(dir.join(".pending"))?.sync_all()?;
                state["last_verified"] = json!(dir.join(p.name()));
                device.finish()?;
                return paused(cfg, state, &cur);
            }
            if let Err(e) = headroom(&dir, cfg.demo()) {
                if let Some((p, data)) = pending.take() {
                    commit(cfg, &dir, p, data, &mut cur, total, false)?;
                    fs::remove_file(&rendered)?;
                    cur.apply(state);
                }
                return Err(e);
            }
            let p = Plan::choose(pos, total, prev, first, &list);
            let temp = prepare_stage(&dir, p)?;
            let t = Instant::now();
            device.send(p.request(path, total, &temp, first || !prev, &list))?;
            // The backend is running independently while the CPU checks the previous checkpoint.
            if let Some((prior, data)) = pending.take() {
                commit(cfg, &dir, prior, data, &mut cur, total, true)?;
                fs::remove_file(&rendered)?;
                state["last_verified"] = json!(dir.join(prior.name()));
                cur.apply(state);
            }
            check(
                p.start == cur.pos,
                "Verification backlog exceeded one segment",
            )?;
            merge(
                state,
                &json!({"segment":[p.start,p.end],"warmup":p.skip,"free_gib":available(&dir)? as f64/GIB as f64,
 "through_frame":p.start,"segment_seconds":t.elapsed().as_secs_f64()}),
            );
            control(&cfg.ep, state, "preparing")?;
            println!(
                "{} Part 1 start {} end {} warmup {} carry {}",
                stamp(),
                p.start,
                p.end,
                p.skip,
                p.carry
            );
            let mut data = loop {
                let event = device.receive()?;
                if event["event"] == "rendered" {
                    break event["metrics"].clone();
                }
                check(event["event"] == "progress", "Unexpected backend message")?;
                state["gpu"] = event["gpu"].clone();
                let generated = event["n"].as_u64().ok_or("Missing frame count")?;
                state["through_frame"] =
                    json!(pos + generated.saturating_sub(p.skip).min(p.count()));
                state["segment_seconds"] = json!(t.elapsed().as_secs_f64());
                control(&cfg.ep, state, event["phase"].as_str().ok_or("no phase")?)?;
            };
            data["render_seconds"] = json!(t.elapsed().as_secs_f64());
            check(
                temp.is_file() && data["frames"] == p.count(),
                "Invalid render result",
            )?;
            File::open(&temp)?.sync_all()?;
            write_json(
                &rendered,
                &json!({"start":p.start,"end":p.end,"carry":p.carry,"warmup":p.skip,"digest":file_hash(&temp)?,"metrics":data}),
                false,
            )?;
            state["through_frame"] = json!(p.end);
            control(&cfg.ep, state, "verifying")?;
            // Only overlap within a continuous shot. A clean cut becomes a fully durable restart point.
            let pause = should_pause(&cfg.ep, p.carry)?;
            if p.carry && !pause {
                pending = Some((p, data));
            } else {
                commit(cfg, &dir, p, data, &mut cur, total, false)?;
                fs::remove_file(&rendered)?;
                state["last_verified"] = json!(dir.join(p.name()));
                cur.apply(state);
                File::open(dir.join(".pending"))?.sync_all()?;
                control(&cfg.ep, state, "checkpoint")?;
                if pause || should_pause(&cfg.ep, p.carry)? {
                    device.finish()?;
                    return paused(cfg, state, &cur);
                }
            }
            pos = p.end;
            prev = p.carry;
            first = false;
        }
        check(pending.is_none() && cur.pos == total, "Incomplete job")?;
        device.finish()?;
    }
    check(cur.pos == total, "Missing frames before mux")?;
    control(&cfg.ep, state, "mux")?;
    let reserve = if cfg.demo() { 64 << 20 } else { 6 * GIB };
    if !in_mux && available(dst.parent().unwrap())? < cur.bytes + path.metadata()?.len() + reserve {
        return Err("WAIT mux reserve".into());
    }
    check(
        file_hash(path)? == cfg.job["sha256"],
        "Source changed before mux",
    )?;
    check(
        Config::load(&cfg.ep)?.job == cfg.job,
        "Configuration changed before mux",
    )?;
    let st = Command::new("/usr/bin/python3")
        .arg("-B")
        .arg(cfg.root.join("finalize.py"))
        .arg(&cfg.ep)
        .status()?;
    if st.code() == Some(75) {
        return Err("WAIT mux disk space".into());
    }
    check(st.success(), "Mux or source stream verification failed")?;
    finish_mux(cfg, &dir)
}

fn main_cmd() -> R<()> {
    let args: Vec<_> = env::args_os().collect();
    check(
        args.len() == 3 && (args[1] == "run" || args[1] == "dry-run"),
        "Usage: clear-view-engine (run|dry-run) ABS_JOB_DIR",
    )?;
    let cfg = Config::load(Path::new(&args[2]))?;
    let _guard = cfg.lock()?;
    if args[1] == "dry-run" {
        return dry_run(&cfg);
    }
    let mut state = json!({"pipeline":PIPELINE,"part":1,"id":cfg.job["id"],"source":cfg.source,
        "destination":cfg.dst,"profile":cfg.profile,"source_fps":cfg.fps,"total":cfg.total});
    if let Err(e) = production(&cfg, &mut state) {
        let message = e.to_string();
        state["reason"] = json!(message);
        control(
            &cfg.ep,
            &mut state,
            if message.starts_with("WAIT ") {
                "waiting"
            } else {
                "error"
            },
        )?;
        return Err(e);
    }
    if state["phase"] != "paused" {
        control(&cfg.ep, &mut state, "finished")?;
        let done = cfg.ep.join("done");
        if !done.try_exists()? {
            write_json(&done, &json!({"finished":stamp()}), false)?;
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = main_cmd() {
        eprintln!("{} {e}", stamp());
        std::process::exit(if e.to_string().starts_with("WAIT ") {
            75
        } else {
            1
        });
    }
}

#[cfg(test)]
mod tests;
