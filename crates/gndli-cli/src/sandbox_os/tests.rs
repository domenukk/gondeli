// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit and live subprocess tests for `sandbox_os` (`bwrap` and `gndli-sandbox-launch`).

#![forbid(unsafe_code)]

use super::*;
use crate::args::parse_args;

fn test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_os_{tag}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn build_plan_masks_usr_local_and_sets_unshare_all() {
    let dir = test_dir("plan");
    let inp = dir.join("sample.bin");
    fs::write(&inp, [0x90, 0xc3]).unwrap();
    let argv = vec![
        "--secure-os".to_string(),
        "info".to_string(),
        inp.to_string_lossy().into_owned(),
        "--json".to_string(),
    ];
    let cmd = parse_args(&argv).unwrap();
    let exe = std::env::current_exe().unwrap();
    let plan = build_bwrap_plan(&exe, &argv, &cmd).unwrap();
    for tok in [
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--remount-ro",
        "/usr/local",
    ] {
        assert!(plan.bwrap_args.iter().any(|a| a == tok), "missing {tok}");
    }
    assert!(plan.binds.iter().any(|b| b.read_only && b.host == inp));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn backend_selection_and_missing_binaries_fail_closed() {
    let bw = PathBuf::from("/usr/bin/bwrap");
    let ln = PathBuf::from("/opt/gndli-sandbox-launch");
    assert_eq!(
        select_os_sandbox_backend(Some(bw.clone()), Some(ln.clone())).unwrap(),
        OsSandboxBackend::Bwrap(bw)
    );
    assert_eq!(
        select_os_sandbox_backend(None, Some(ln.clone())).unwrap(),
        OsSandboxBackend::Launcher(ln)
    );
    assert!(select_os_sandbox_backend(None, None).is_err());

    let argv = ["--secure-os", "info", "a.bin"].map(String::from);
    let cmd = parse_args(&argv).unwrap();
    let exe = std::env::current_exe().unwrap();
    let berr =
        run_in_bwrap_inherit(Path::new("/nonexistent/gndli-bwrap"), &exe, &argv, &cmd).unwrap_err();
    assert!(berr.to_string().contains("does not exist"));
    let lerr = run_in_launcher_inherit(Path::new("/nonexistent/gndli-sbx"), &exe, &argv, &cmd)
        .unwrap_err();
    assert!(lerr.to_string().contains("does not exist"));
}

#[test]
fn launcher_plan_rewrites_secure_os_and_stages_out() {
    let dir = test_dir("lplan");
    let inp = dir.join("in.bin");
    let outp = dir.join("out.bin");
    fs::write(&inp, [0x01, 0x02, 0x03]).unwrap();
    let argv = vec![
        "--secure-os=false".into(),
        "--secure-os".into(),
        "patch".into(),
        inp.to_string_lossy().into_owned(),
        "--out".into(),
        outp.to_string_lossy().into_owned(),
        "--at".into(),
        "0".into(),
        "--hex".into(),
        "ff".into(),
    ];
    let cmd = parse_args(&argv).unwrap();
    let exe = std::env::current_exe().unwrap();
    let plan = build_launcher_plan(&exe, &argv, &cmd).unwrap();
    let sep = plan.launcher_args.iter().position(|a| a == "--").unwrap();
    let head = &plan.launcher_args[..sep];
    let tail = &plan.launcher_args[sep + 2..];
    for tok in ["--no-net", "--no-rwx"] {
        assert!(head.iter().any(|a| a == tok), "missing {tok}");
    }
    #[cfg(target_os = "linux")]
    assert!(
        head.iter().any(|a| a == "--require-landlock"),
        "missing --require-landlock"
    );
    #[cfg(not(target_os = "linux"))]
    assert!(
        !head.iter().any(|a| a == "--require-landlock"),
        "unexpected --require-landlock on non-Linux host"
    );
    #[cfg(unix)]
    for tok in ["--chdir", "/"] {
        assert!(head.iter().any(|a| a == tok), "missing {tok}");
    }
    assert!(tail.iter().any(|a| a == "--secure"));
    assert!(!tail.iter().any(|a| a.starts_with("--secure-os")));
    let sf = plan.staged_out_file.expect("staged out file");
    assert_eq!(sf.final_dest, outp);
    assert!(tail.contains(&sf.staged_file.to_string_lossy().into_owned()));
    assert!(
        plan.binds
            .iter()
            .any(|b| !b.read_only && b.host == sf.staging_dir)
    );
    let _rm = fs::remove_dir_all(&sf.staging_dir);

    // Empty `--out` and `world serve` fail closed; flag-value `--secure-os` is preserved.
    let empty_out = vec![
        "--secure-os".into(),
        "patch".into(),
        inp.to_string_lossy().into_owned(),
        "--out=".into(),
        "--at".into(),
        "0".into(),
        "--hex".into(),
        "ff".into(),
    ];
    assert!(build_launcher_plan(&exe, &empty_out, &cmd).is_err());
    let ws_argv = ["--secure-os", "world", "serve", "w.toml"].map(String::from);
    let ws_cmd = parse_args(&ws_argv).unwrap();
    assert!(build_launcher_plan(&exe, &ws_argv, &ws_cmd).is_err());
    let ann_argv = vec![
        "--secure-os".into(),
        "project".into(),
        "annotate".into(),
        inp.to_string_lossy().into_owned(),
        "--addr".into(),
        "0".into(),
        "--text".into(),
        "--secure-os".into(),
    ];
    let ann_cmd = parse_args(&ann_argv).unwrap();
    let ann_plan = build_launcher_plan(&exe, &ann_argv, &ann_cmd).unwrap();
    assert_eq!(
        ann_plan.launcher_args.last().map(String::as_str),
        Some("--secure-os")
    );
    // Case-insensitive `parse_strict_bool` parity and direct-call downgrade rejection.
    let ci_argv = vec![
        "--secure-os=FALSE".into(),
        "--secure-os=TRUE".into(),
        "info".into(),
        inp.to_string_lossy().into_owned(),
    ];
    let ci_cmd = parse_args(&ci_argv).unwrap();
    let ci_plan = build_launcher_plan(&exe, &ci_argv, &ci_cmd).unwrap();
    let ci_sep = ci_plan
        .launcher_args
        .iter()
        .position(|a| a == "--")
        .unwrap();
    let ci_tail = &ci_plan.launcher_args[ci_sep + 2..];
    assert_eq!(
        ci_tail.iter().filter(|a| a.as_str() == "--secure").count(),
        1
    );
    let downgrade_argv = vec![
        "--secure-os".into(),
        "--secure-os=false".into(),
        "info".into(),
        inp.to_string_lossy().into_owned(),
    ];
    assert!(build_launcher_plan(&exe, &downgrade_argv, &ci_cmd).is_err());
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn staged_symlink_output_and_symlink_launcher_are_rejected() {
    let root = test_dir("sym");
    let staging = root.join("stage");
    fs::create_dir_all(&staging).unwrap();
    let secret = root.join("secret.txt");
    fs::write(&secret, b"do_not_leak").unwrap();
    let staged_file = staging.join("out.bin");
    std::os::unix::fs::symlink(&secret, &staged_file).unwrap();
    let final_dest = root.join("final.bin");
    let staged = StagedOutputs {
        file: Some(StagedOutFile {
            staging_dir: staging.clone(),
            staged_file,
            final_dest: final_dest.clone(),
        }),
        dir: None,
    };
    let err = finish_staged_plan("bwrap", staged, Ok(0)).unwrap_err();
    assert!(err.to_string().contains("sandbox violation"), "err={err}");
    assert!(fs::symlink_metadata(&final_dest).is_err());
    assert!(!staging.exists());

    let fake_exe = root.join("gndli");
    fs::write(&fake_exe, b"bin").unwrap();
    let sym_launcher = root.join(SANDBOX_LAUNCHER_BIN);
    std::os::unix::fs::symlink(&secret, &sym_launcher).unwrap();
    let argv = ["--secure-os", "info", "a.bin"].map(String::from);
    let cmd = parse_args(&argv).unwrap();
    let lerr = run_in_launcher_inherit(&sym_launcher, &fake_exe, &argv, &cmd).unwrap_err();
    assert!(lerr.to_string().contains("non-symlink"), "err={lerr}");
    assert_ne!(find_sandbox_launcher(&fake_exe), Some(sym_launcher));

    // Non-executable (`0o644`) sibling launcher and relative `self_exe` are never picked.
    let nonexec_dir = root.join("nonexec");
    fs::create_dir_all(&nonexec_dir).unwrap();
    let ne_exe = nonexec_dir.join("gndli");
    let ne_launcher = nonexec_dir.join(SANDBOX_LAUNCHER_BIN);
    fs::write(&ne_exe, b"bin").unwrap();
    fs::write(&ne_launcher, b"not-exec").unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&ne_launcher, fs::Permissions::from_mode(0o644)).unwrap();
    }
    assert_ne!(find_sandbox_launcher(&ne_exe), Some(ne_launcher.clone()));
    assert!(run_in_launcher_inherit(&ne_launcher, &ne_exe, &argv, &cmd).is_err());
    if let Some(found) = find_sandbox_launcher(Path::new("nonexistent-gndli")) {
        assert!(found.is_absolute(), "relative launcher returned: {found:?}");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[cfg(target_os = "linux")]
fn find_profile_dir() -> Option<PathBuf> {
    let Ok(cur_exe) = std::env::current_exe() else {
        return None;
    };
    // Supports both `target/<profile>/deps/<bin>` and Cargo's
    // `target/<profile>/build/<pkg>/<hash>/out/<bin>` layouts.
    for anc in cur_exe.ancestors().skip(1) {
        if (anc.join("deps").is_dir() || anc.join("build").is_dir())
            && is_executable_non_symlink(&anc.join("gndli"))
        {
            return Some(anc.to_path_buf());
        }
    }
    None
}

#[cfg(target_os = "linux")]
#[test]
fn live_launcher_and_bwrap_patch_and_isolate() {
    let Some(profile_dir) = find_profile_dir() else {
        return;
    };
    let gndli = profile_dir.join("gndli");
    if !is_executable_non_symlink(&gndli) {
        return;
    }
    let dir = test_dir("live");
    let inp = dir.join("in.bin");
    fs::write(&inp, [0x00, 0x11, 0x22, 0x33]).unwrap();

    let mut ran_launcher = false;
    let mut ran_bwrap = false;
    let launcher = profile_dir.join(SANDBOX_LAUNCHER_BIN);
    if is_executable_non_symlink(&launcher)
        && Command::new(&launcher)
            .arg("--probe")
            .output()
            .is_ok_and(|o| o.status.success())
    {
        assert_eq!(
            find_sandbox_launcher(&gndli).as_deref(),
            Some(launcher.as_path())
        );
        let outp = dir.join("out_launcher.bin");
        let argv = vec![
            "--secure-os".into(),
            "patch".into(),
            inp.to_string_lossy().into_owned(),
            "--out".into(),
            outp.to_string_lossy().into_owned(),
            "--at".into(),
            "0x1".into(),
            "--hex".into(),
            "aabb".into(),
            "--json".into(),
        ];
        let cmd = parse_args(&argv).unwrap();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code =
            run_in_launcher_captured(&launcher, &gndli, &argv, &cmd, &mut out, &mut err).unwrap();
        assert_eq!(code, 0, "stderr={}", String::from_utf8_lossy(&err));
        assert_eq!(fs::read(&outp).unwrap(), vec![0x00, 0xaa, 0xbb, 0x33]);

        // Unlisted host file `/etc/passwd` is unreadable inside launcher-confined MCP.
        let mcp_argv = ["--secure-os", "serve", "mcp"].map(String::from);
        let mcp_cmd = parse_args(&mcp_argv).unwrap();
        let plan = build_launcher_plan(&gndli, &mcp_argv, &mcp_cmd).unwrap();
        let mut child = Command::new(&launcher)
            .args(&plan.launcher_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"project\",\"arguments\":{\"action\":\"load\",\"path\":\"/etc/passwd\"}}}\n";
        child
            .stdin
            .take()
            .unwrap()
            .write_all(req.as_bytes())
            .unwrap();
        let res = child.wait_with_output().unwrap();
        assert_eq!(
            res.status.code(),
            Some(0),
            "stderr={}",
            String::from_utf8_lossy(&res.stderr)
        );
        let stdout_s = String::from_utf8_lossy(&res.stdout);
        assert!(stdout_s.contains("\"isError\":true"), "stdout={stdout_s}");
        ran_launcher = true;
    }

    if let Some(bwrap) = find_bwrap() {
        let outp = dir.join("out_bwrap.bin");
        let argv = vec![
            "--secure-os".into(),
            "patch".into(),
            inp.to_string_lossy().into_owned(),
            "--out".into(),
            outp.to_string_lossy().into_owned(),
            "--at".into(),
            "0x2".into(),
            "--hex".into(),
            "ccdd".into(),
            "--json".into(),
        ];
        let cmd = parse_args(&argv).unwrap();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run_in_bwrap_captured(&bwrap, &gndli, &argv, &cmd, &mut out, &mut err).unwrap();
        assert_eq!(code, 0, "stderr={}", String::from_utf8_lossy(&err));
        assert_eq!(fs::read(&outp).unwrap(), vec![0x00, 0x11, 0xcc, 0xdd]);
        ran_bwrap = true;
    }
    let stray = fs::read_dir(&dir).unwrap().flatten().any(|e| {
        e.file_name()
            .to_string_lossy()
            .starts_with(".gndli-os-stage-")
    });
    assert!(!stray, "leftover staging dir in {}", dir.display());
    let summary = format!("live_sandbox_os: launcher={ran_launcher} bwrap={ran_bwrap}\n");
    let _w = std::io::stdout().write_all(summary.as_bytes());
    fs::remove_dir_all(&dir).unwrap();
}
