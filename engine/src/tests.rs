// SPDX-License-Identifier: Apache-2.0
use super::*;

/// No backend, FFmpeg, personal media or GPU is needed for the queue tests.
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!(
                "test-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir_all(root.join(".pending")).unwrap();
        let source = root.join("source.mkv");
        let cuts = root.join("cuts.txt");
        fs::write(&source, b"synthetic source").unwrap();
        fs::write(&cuts, b"10.0\n").unwrap();
        write_json(
            &root.join("job.json"),
            &json!({"id":"example","profile":"demo","gpu":"0",
            "source":source,"destination":root.join("output.mkv"),"frames":400,"fps":"24/1",
            "sha256":file_hash(&source).unwrap(),"cuts_sha256":file_hash(&cuts).unwrap()}),
            false,
        )
        .unwrap();
        Self(root)
    }
    fn stage(&self) -> (Plan, PathBuf, V) {
        let p = Plan::choose(0, 400, false, true, &[]);
        let file = stage(&self.0, p);
        fs::write(&file, b"test data").unwrap();
        let record = json!({"start":0,"end":p.end,"frames":p.count(),"carry":true,
            "seconds":1.0,"bytes":9,"sha256":file_hash(&file).unwrap(),
            "extradata_sha256":"a".repeat(64),"pipeline":PIPELINE});
        write_json(&self.0.join(".pending/commit.json"), &record, false).unwrap();
        (p, file, record)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn resume_locks_the_audio_plan_and_sample_counts() {
    let d = Fixture::new();
    let config = d.0.join("job.json");
    let mut request = read_json(&config).unwrap();
    let legacy = Config::load(&d.0).unwrap();
    assert!(legacy.job.get("audio").is_none());
    assert!(legacy.job.get("audio_samples").is_none());
    request["audio"] = json!({"include":["surround:0","original:0"],"default":"surround:0"});
    request["audio_samples"] = json!({"0":800000});
    write_json(&config, &request, true).unwrap();
    let cfg = Config::load(&d.0).unwrap();
    let dir = d.0.join("output/Part-1");
    fs::create_dir_all(&dir).unwrap();
    write_json(&dir.join("source.json"), &cfg.job, false).unwrap();
    dry_run(&cfg).unwrap();

    for (key, change) in [
        ("audio", json!({"include":[],"default":null})),
        ("audio_samples", json!({"0":799999})),
    ] {
        let mut changed = request.clone();
        changed[key] = change;
        write_json(&config, &changed, true).unwrap();
        let err = dry_run(&Config::load(&d.0).unwrap()).unwrap_err();
        assert!(err
            .to_string()
            .contains("Checkpoint configuration mismatch"));
    }
}

#[test]
fn scene_and_overlap_scheduling() {
    let p = Plan::choose(0, 500, false, true, &[]);
    assert_eq!(
        p,
        Plan {
            start: 0,
            end: 93,
            skip: 0,
            carry: true
        }
    );
    let scene = Plan::choose(93, 500, true, false, &[100, 240, 300, 335]);
    assert_eq!(
        scene,
        Plan {
            start: 93,
            end: 300,
            skip: 0,
            carry: false
        }
    );
    assert_eq!(Plan::choose(93, 500, true, true, &[]).skip, 61);
    assert_eq!(Plan::choose(300, 700, false, true, &[]).end, 537);
    assert!(!Plan::choose(300, 302, false, false, &[]).carry);
    assert_eq!(cuts("1.5\n2.5\n", 24, 1).unwrap(), [36, 60]);
    assert_eq!(cuts("1.001\n", 24000, 1001).unwrap(), [24]);
    assert!(cuts("NaN", 24, 1).is_err());
}

#[test]
fn lookahead_matches_scheduler_and_stops_at_cuts() {
    let src = Path::new("source");
    let out = Path::new("stage");
    let cuts = [100, 240, 300, 335, 750];
    let total = 1211;
    let mut start = 0;
    let mut continuing = false;
    while start < total {
        let plan = Plan::choose(start, total, continuing, false, &cuts);
        let req = plan.request(src, total, out, !continuing, &cuts);
        if plan.carry {
            let next = Plan::choose(plan.end, total, true, false, &cuts);
            assert_eq!(req["next"], json!({"end":next.end, "carry":next.carry}));
            assert_eq!(next.skip, 0);
        } else {
            assert!(req.get("next").is_none());
        }
        start = plan.end;
        continuing = plan.carry;
    }
}

#[test]
fn pause_does_not_mark_done() {
    let d = Fixture::new();
    let cfg = Config::load(&d.0).unwrap();
    let signal = d.0.join("pause.json");
    assert!(!should_pause(&d.0, true).unwrap());
    write_json(&signal, &json!({"kind":"scene"}), false).unwrap();
    assert!(!should_pause(&d.0, true).unwrap());
    assert!(should_pause(&d.0, false).unwrap());
    write_json(&signal, &json!({"kind":"pause"}), true).unwrap();
    assert!(should_pause(&d.0, true).unwrap());
    let cur = Cursor {
        pos: 93,
        carry: true,
        ..Default::default()
    };
    paused(&cfg, &mut json!({}), &cur).unwrap();
    let status = read_json(&d.0.join("status.json")).unwrap();
    assert_eq!(status["phase"], "paused");
    assert_eq!(status["completed"], 93);
    assert_eq!(status["resume_warmup"], 61);
    assert!(!signal.exists());
    assert!(!d.0.join("done").exists());
}

#[test]
fn no_second_worker_or_changed_input() {
    let d = Fixture::new();
    let cfg = Config::load(&d.0).unwrap();
    let lock = cfg.lock().unwrap();
    assert!(cfg.lock().is_err());
    drop(lock);
    assert!(cfg.lock().is_ok());
    assert_eq!(cfg.validate().unwrap(), [240]);
    fs::write(d.0.join("cuts.txt"), b"1.0").unwrap();
    assert!(cfg.validate().is_err());
    fs::write(d.0.join("cuts.txt"), b"10.0\n").unwrap();
    fs::write(&cfg.source, b"changed source").unwrap();
    assert!(cfg.validate().is_err());
}

#[test]
fn recover_publication_then_detect_corruption() {
    let d = Fixture::new();
    let (plan, file, record) = d.stage();
    let dst = d.0.join(plan.name());
    fs::hard_link(&file, &dst).unwrap();
    assert!(Cursor::scan(&d.0, 400).is_err());
    assert_eq!(publish(&d.0).unwrap(), record);
    let cur = Cursor::scan(&d.0, 400).unwrap();
    assert_eq!(cur.pos, 93);
    assert!(verified_plan(&d.0, 400, &[], &cur).is_ok());
    assert!(verified_plan(&d.0, 400, &[78], &cur).is_err());
    assert!(cur
        .parameters(&json!({"extradata_sha256":"b".repeat(64)}))
        .is_err());
    fs::write(dst, b"test datA").unwrap();
    assert!(Cursor::scan(&d.0, 400).is_err());
}

#[test]
fn rendered_marker_after_durable_commit() {
    let d = Fixture::new();
    let cfg = Config::load(&d.0).unwrap();
    let (p, _, record) = d.stage();
    let marker = d.0.join(".pending/rendered.json");
    write_json(
        &marker,
        &json!({"start":p.start,"end":p.end,"digest":record["sha256"]}),
        false,
    )
    .unwrap();
    publish(&d.0).unwrap();
    let mut cur = Cursor::scan(&d.0, 400).unwrap();
    finish_unverified(&cfg, &d.0, &mut cur, 400, &[]).unwrap();
    assert!(!marker.exists());
    assert_eq!(cur.pos, 93);
}

#[test]
fn interrupted_writes_and_no_overwrite() {
    let d = Fixture::new();
    let p = Plan::choose(0, 400, false, true, &[]);
    let tmp = stage(&d.0, p);
    fs::write(&tmp, b"partial").unwrap();
    assert_eq!(prepare_stage(&d.0, p).unwrap(), tmp);
    assert!(!tmp.exists());
    assert_eq!(fs::read_dir(d.0.join(".pending")).unwrap().count(), 1);
    fs::write(d.0.join(p.name()), b"existing").unwrap();
    assert!(prepare_stage(&d.0, p).is_err());
    let side = d.0.join("receipt.json");
    write_json(&side, &json!({"verified":true}), false).unwrap();
    assert!(write_json(&side, &V::Null, false).is_err());
    assert_eq!(read_json(&side).unwrap()["verified"], true);
}

#[test]
fn mux_receipt_and_destination_protection() {
    let d = Fixture::new();
    let cfg = Config::load(&d.0).unwrap();
    fs::write(&cfg.dst, b"movie").unwrap();
    assert!(completion(&cfg, &d.0).is_err());
    let parent = d.0.metadata().unwrap();
    let meta = cfg.dst.metadata().unwrap();
    let proof = json!({"directory_id":[parent.dev(),parent.ino()],"file_id":[meta.dev(),meta.ino()],
        "bytes":meta.len(),"path":cfg.dst,"sha256":file_hash(&cfg.dst).unwrap(),
        "frames":cfg.total,"id":cfg.job["id"],"source_sha256":cfg.job["sha256"]});
    let journal = d.0.join(".pending/mux.json");
    let mut unrelated = proof.clone();
    unrelated["audio"] = json!({"include":[],"default":null});
    assert!(publication(&cfg, &unrelated, true).is_err());
    write_json(&journal, &proof, false).unwrap();
    assert!(!completion(&cfg, &d.0).unwrap());
    fs::write(&cfg.dst, b"MOVIE").unwrap();
    assert!(finish_mux(&cfg, &d.0).is_err());
    assert!(journal.exists());
    assert!(!d.0.join("finished.json").exists());
    fs::write(&cfg.dst, b"movie").unwrap();
    finish_mux(&cfg, &d.0).unwrap();
    assert!(!journal.exists());
    assert!(completion(&cfg, &d.0).unwrap());
    // Power loss after finished.json but before the final journal unlink.
    write_json(&journal, &proof, false).unwrap();
    assert!(completion(&cfg, &d.0).unwrap());
    retire_mux(&d.0).unwrap();
    fs::rename(&cfg.dst, d.0.join("old.mkv")).unwrap();
    fs::write(&cfg.dst, b"movie").unwrap();
    assert!(completion(&cfg, &d.0).is_err());
}
