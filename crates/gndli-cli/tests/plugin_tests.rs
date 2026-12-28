//! Integration tests for `gndli sys --plugin` and MCP `sys` `plugins` sandbox/symlink gates
//! plus live `GndliPluginV1` `cdylib` loading under `--features dynamic-plugins`.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{McpProfile, McpServer, SandboxMode};
use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::run_with_io;

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_plug_test_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn sys_plugin_cli_parses_and_blocks_secure_and_symlinks() {
    let parsed = parse_args([
        "sys",
        "riscv64_virt",
        "--plugin",
        "a.so",
        "--plugin",
        "b.so@0x70000000",
    ])
    .expect("parse --plugin");
    match parsed {
        CliCommand::Sys(s) => assert_eq!(s.plugins, vec!["a.so", "b.so@0x70000000"]),
        other => panic!("expected Sys, got {other:?}"),
    }

    let dir = temp_dir("gates");
    let fake_so = dir.join("fake.so");
    fs::write(&fake_so, b"not-an-elf").unwrap();
    let fake_str = fake_so.to_string_lossy().into_owned();

    // --secure rejects --plugin before loading any ISA or shared library.
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(
        ["sys", "riscv64_virt", "--secure", "--plugin", &fake_str],
        &mut out,
        &mut err,
    );
    assert_ne!(code, 0);
    let err_txt = String::from_utf8(err).unwrap();
    assert!(
        err_txt.contains("dynamic plugins are forbidden in --secure mode"),
        "{err_txt}"
    );

    // MCP v2 `sys` with `plugins` is rejected under `--secure`.
    let mut srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_sandbox(SandboxMode::Secure);
    let resp = srv
        .handle_request_str(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"sys","arguments":{"action":"boot","board":"riscv64_virt","plugins":["fake.so"]}}}"#,
        )
        .expect("mcp resp");
    assert!(
        resp.contains("dynamic plugins are forbidden in --secure mode"),
        "{resp}"
    );

    // When `GONDELI_GHIDRA_SLA_DIR` is set, also verify symlink rejection & feature-disabled error.
    if let Ok(sla_dir) = std::env::var("GONDELI_GHIDRA_SLA_DIR")
        && std::path::Path::new(&sla_dir).is_dir()
    {
        #[cfg(unix)]
        {
            let link = dir.join("link.so");
            std::os::unix::fs::symlink(&fake_so, &link).unwrap();
            let link_str = link.to_string_lossy().into_owned();
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = run_with_io(
                [
                    "sys",
                    "riscv64_virt",
                    "--sleigh-dir",
                    &sla_dir,
                    "--quanta",
                    "1",
                    "--plugin",
                    &link_str,
                ],
                &mut out,
                &mut err,
            );
            assert_ne!(code, 0);
            let err_txt = String::from_utf8(err).unwrap();
            assert!(err_txt.contains("symlink"), "{err_txt}");
        }

        #[cfg(not(feature = "dynamic-plugins"))]
        {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = run_with_io(
                [
                    "sys",
                    "riscv64_virt",
                    "--sleigh-dir",
                    &sla_dir,
                    "--quanta",
                    "1",
                    "--plugin",
                    &fake_str,
                ],
                &mut out,
                &mut err,
            );
            assert_ne!(code, 0);
            let err_txt = String::from_utf8(err).unwrap();
            assert!(err_txt.contains("dynamic-plugins"), "{err_txt}");
        }
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(all(feature = "dynamic-plugins", unix))]
#[test]
fn sys_plugin_loads_real_c_cdylib_when_feature_enabled() {
    use std::process::Command;

    let Ok(sla_dir) = std::env::var("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    if !std::path::Path::new(&sla_dir).is_dir() {
        return;
    }
    let dir = temp_dir("real_so");
    let c_src = r#"
#include <stddef.h>
#include <stdint.h>
typedef struct {
    uint8_t magic[8];
    uint32_t abi_version;
    uint8_t fidelity;
    uint8_t reserved[3];
    const uint8_t *name;
    size_t name_len;
    uint64_t mmio_size;
    int32_t (*create)(const uint8_t *, size_t, void **);
    void (*destroy)(void *);
    int32_t (*mmio_read)(void *, uint64_t, uint8_t *, size_t);
    int32_t (*mmio_write)(void *, uint64_t, const uint8_t *, size_t);
    int32_t (*tick)(void *, uint64_t, uint64_t);
    int32_t (*irq_ack)(void *, uint32_t);
    int32_t (*snapshot_len)(void *, size_t *);
    int32_t (*snapshot_write)(void *, uint8_t *, size_t, size_t *);
    int32_t (*snapshot_restore)(void *, const uint8_t *, size_t);
} GndliPluginV1;
static int32_t p_create(const uint8_t *c, size_t n, void **o) { (void)c; (void)n; *o = NULL; return 0; }
static void p_destroy(void *ctx) { (void)ctx; }
static int32_t p_read(void *ctx, uint64_t off, uint8_t *b, size_t n) {
    (void)ctx; (void)off;
    for (size_t i = 0; i < n; i++) b[i] = 0x5a;
    return 0;
}
static int32_t p_write(void *ctx, uint64_t off, const uint8_t *d, size_t n) {
    (void)ctx; (void)off; (void)d; (void)n; return 0;
}
static const uint8_t NAME[] = "smoke-mmio";
static const GndliPluginV1 VT = {
    {'G','N','D','L','I','P','L','G'}, 1, 1, {0,0,0},
    NAME, 10, 0x1000, p_create, p_destroy, p_read, p_write,
    NULL, NULL, NULL, NULL, NULL
};
const GndliPluginV1 *gndli_plugin_v1(void) { return &VT; }
"#;
    let c_path = dir.join("smoke.c");
    let so_path = dir.join("smoke.so");
    fs::write(&c_path, c_src).unwrap();
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2"])
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .status();
    let Ok(st) = status else {
        fs::remove_dir_all(&dir).unwrap();
        return;
    };
    if !st.success() {
        fs::remove_dir_all(&dir).unwrap();
        return;
    }

    let spec = format!("{}@0x60000000", so_path.display());
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(
        [
            "sys",
            "riscv64_virt",
            "--sleigh-dir",
            &sla_dir,
            "--quanta",
            "1",
            "--plugin",
            &spec,
            "--json",
        ],
        &mut out,
        &mut err,
    );
    let out_txt = String::from_utf8(out).unwrap();
    let err_txt = String::from_utf8(err).unwrap();
    assert_eq!(code, 0, "stderr={err_txt} stdout={out_txt}");
    assert!(out_txt.contains("smoke-mmio@0x60000000"), "{out_txt}");
    assert!(
        out_txt.contains("\"ttd_supported\": false") || out_txt.contains("\"ttd_supported\":false"),
        "{out_txt}"
    );

    fs::remove_dir_all(&dir).unwrap();
}
