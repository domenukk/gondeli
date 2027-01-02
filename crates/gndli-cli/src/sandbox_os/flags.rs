// SPDX-License-Identifier: MIT OR Apache-2.0
//! Flag and positional-argument classification for `--secure-os` bind-mount planning.

#![forbid(unsafe_code)]

use crate::args::{CliCommand, ProjectAction, WorldCommand};

/// Return `true` when `flag` expects a regular input-file path that must be bind-mounted read-only.
pub(super) fn is_input_file_flag(cmd: &CliCommand, flag: &str) -> bool {
    matches!(
        flag,
        "--file"
            | "--image"
            | "--kernel"
            | "--initrd"
            | "--dtb"
            | "--rootfs"
            | "--lua"
            | "--lua-script"
            | "--lua-path"
            | "--from-snapshot"
            | "--load-snapshot"
            | "--symbex-snapshot"
            | "--wasm"
            | "--probe"
            | "--binary"
            | "--index"
            | "--r8-mapping"
            | "--supply-chain"
            | "--type-archive"
            | "--apply"
            | "--payload-file"
            | "--tier-a"
            | "--layouts"
            | "--jni"
            | "--compile-commands"
            | "--fid-db"
            | "--f4-orig"
            | "--f4-cand"
    ) || (matches!(cmd, CliCommand::Spec(_)) && matches!(flag, "--base" | "--manifest"))
        || (matches!(cmd, CliCommand::Rehost(_)) && flag == "--profile")
        || (matches!(
            cmd,
            CliCommand::Project(ProjectAction::CheckDocs { update: false, .. })
        ) && flag == "--path")
}

/// Return `true` when `flag` expects an input directory or regular file path (mounted read-only;
/// `--rw-sysroot` and `--lua-dir` are classified here and rejected under `--secure` before
/// `--secure-os` re-exec so they are never bind-mounted).
pub(super) fn is_input_dir_or_file_flag(flag: &str, is_objdump_cmd: bool) -> bool {
    matches!(
        flag,
        "--sleigh-dir"
            | "--cache"
            | "--cache-dir"
            | "--lift-cache-dir"
            | "--root"
            | "--static-dir"
            | "--isa-dir"
            | "--isa-cache-dir"
            | "--project"
            | "--fleet"
            | "--sysroot"
            | "--rw-sysroot"
            | "--lua-dir"
    ) || (flag == "-C" && !is_objdump_cmd)
}

/// Return `true` when positional input paths (and default project-dir bindings) may be directories.
pub(super) fn pos_allows_dir(cmd: &CliCommand) -> bool {
    matches!(
        cmd,
        CliCommand::Project(
            ProjectAction::Vcs(_)
                | ProjectAction::Check(_)
                | ProjectAction::Index(_)
                | ProjectAction::Workspace(_)
        )
    ) || matches!(
        cmd,
        CliCommand::Spec(s)
            if matches!(
                s.action,
                crate::args::SpecAction::Install | crate::args::SpecAction::Fetch
            )
    )
}

/// Return the expected number of leading positional input paths for `cmd`.
pub(super) fn positional_input_count(cmd: &CliCommand) -> usize {
    match cmd {
        CliCommand::Query(q) if matches!(q.mode, crate::args::QueryMode::Fleet { .. }) => 0,
        CliCommand::Disasm(d) if d.hex.is_some() || d.stdin => 0,
        CliCommand::Spec(s)
            if s.action == crate::args::SpecAction::InstallBins
                || (s.action == crate::args::SpecAction::Fetch && s.remote.is_some()) =>
        {
            0
        }
        CliCommand::Objdump(o) => o.binaries.len(),
        CliCommand::Info(_)
        | CliCommand::Load(_)
        | CliCommand::Disasm(_)
        | CliCommand::Ir(_)
        | CliCommand::Decompile(_)
        | CliCommand::Emu(_)
        | CliCommand::Run(_)
        | CliCommand::Query(_)
        | CliCommand::Verify(_)
        | CliCommand::Unpack(_)
        | CliCommand::Patch(_)
        | CliCommand::Rewrite(_)
        | CliCommand::Fuzz(_)
        | CliCommand::Rehost(_)
        | CliCommand::DebugRca(_)
        | CliCommand::Spec(_)
        | CliCommand::World(
            WorldCommand::Run(_) | WorldCommand::Status(_) | WorldCommand::InspectSnapshot(_),
        ) => 1,
        CliCommand::Diff(_) => 2,
        CliCommand::Project(
            ProjectAction::Info(_)
            | ProjectAction::SourceMount { .. }
            | ProjectAction::SourceAudit { .. }
            | ProjectAction::Annotate(_)
            | ProjectAction::Check(_),
        ) => 1,
        CliCommand::Project(ProjectAction::Index(ix)) => match &ix.cmd {
            crate::args_vcs::IndexSubcmd::Build { .. } => 1,
            crate::args_vcs::IndexSubcmd::Query { .. } => 0,
        },
        CliCommand::Project(ProjectAction::Vcs(v)) => match &v.cmd {
            crate::args_vcs::VcsSubcmd::Status
            | crate::args_vcs::VcsSubcmd::Log { .. }
            | crate::args_vcs::VcsSubcmd::Conflicts
            | crate::args_vcs::VcsSubcmd::Recover
            | crate::args_vcs::VcsSubcmd::Undo => 1,
            _ => 0,
        },
        CliCommand::Project(
            ProjectAction::CheckDocs { .. }
            | ProjectAction::SourceList { .. }
            | ProjectAction::SourceUnmount { .. }
            | ProjectAction::Workspace(_),
        )
        | CliCommand::Help(_)
        | CliCommand::Version
        | CliCommand::Sys(_)
        | CliCommand::Asm(_)
        | CliCommand::Serve(_)
        | CliCommand::Mcp(_)
        | CliCommand::Collab(_)
        | CliCommand::Web(_)
        | CliCommand::World(WorldCommand::Serve(_)) => 0,
    }
}

const VALUE_FLAG_GROUPS: &[&[&str]] = &[
    &["--base", "--file", "--image", "--wasm", "--binary"],
    &["--from-snapshot", "--symbex-snapshot", "--save-snapshot"],
    &["--load-snapshot", "--sleigh-dir", "--cache", "--cache-dir"],
    &["--lift-cache-dir", "--root", "--project", "-C"],
    &["--project-name", "--name", "--email", "--message", "-m"],
    &["--rev", "--onto", "--from", "--into", "--conflict"],
    &["--choose", "--remote", "--bookmark", "--index", "--custom"],
    &["--code-addr", "--code-name", "--symbols", "--xrefs-to"],
    &["--xrefs-from", "--limit", "-n", "--static-dir", "--out"],
    &["-o", "--arch", "--wal", "--func", "--count", "--format"],
    &["--prefix", "--entry", "--max-insns", "--gdb", "--quanta"],
    &["--expr", "--symbex-target", "--target-addr", "--rungs"],
    &["--symbolic-reg", "--mode", "--at", "--hex", "--asm"],
    &["--min-len", "--bps-out", "--addr", "--stop-at"],
    &["--input-at", "--input-max-len", "--input-len-reg"],
    &["--max-iters", "--seed", "--engine", "--run-until"],
    &["--power-schedule", "--corpus-dir", "--crashes-dir"],
    &["--timeout-ms", "--seed-hex", "--token-hex", "--max-bytes"],
    &["--profile", "--tools", "--bind", "--max-clients", "--id"],
    &["--role", "--license", "--exclude-source-role"],
    &["--exclude-role", "--drcov", "--sanitize", "--alloc-mode"],
    &["--r8-mapping", "--supply-chain", "--fleet", "--path"],
    &["--board", "--load-addr", "--uart-base", "--max-rounds"],
    &["--steps-per-round", "--target-output", "--profile-format"],
    &["--probe", "--crash-addr", "--start-address"],
    &["--stop-address", "--text", "--key", "--target"],
    &["--registry", "--tap-socket", "--attack", "--lua-script"],
    &["--lua-fuel", "--token", "--allow-origin", "--max-payload"],
    &["--rate-limit-per-sec", "-M", "--fuzz-config-out"],
    &["--plugin", "--type-archive", "--workbench-ws", "--display"],
    &["--isa-dir", "--isa-cache-dir", "--kernels-dir"],
    &["--patch-mode", "--static-stdlib-mode", "--candidate"],
    &["--cand-span", "--ips-out", "--expected-blake3", "--nop-len"],
    &["--fat-slice", "--apply", "--inject", "--payload-file"],
    &["--perms", "--detour", "--path-remap", "--dest", "--env"],
    &["--taint-reg", "--taint-sink-reg", "--cand-func"],
    &["--lua-path", "--kernel", "--initrd", "--dtb", "--cmdline"],
    &["--smp", "--exec-mode", "--alloc-fn", "--scan-pattern"],
    &["--syntax", "--section", "-j", "--disassembler-options"],
    &["--target", "-b", "--architecture", "--adjust-vma"],
    &["--tier-a", "--layouts", "--jni", "--compile-commands"],
    &["--scope", "--align", "--label"],
    &["--fid-db", "--f4-orig", "--f4-cand", "--transform"],
    &["--cpg-slice", "--dir", "--direction", "--max-hops"],
    &["--max-nodes", "--max-edges", "--f3-input"],
    &["--f4-checkpoint", "--oracle-bin", "--qemu"],
    &["--oracle-case", "--prune-older-than"],
    &["--oracle-timeout-ms", "--sysroot", "--rw-sysroot"],
    &["--gdb-source", "--hook", "--max-prefix", "--max-gadgets"],
    &["--manifest", "--lua-dir", "--lua", "--rootfs", "--net"],
    &["--max-steps", "--max-ram-mb", "--max-vfs-mb", "--max-fds"],
    &["--max-procs", "--max-output-bytes", "--tap", "--share-9p"],
];

fn flag_takes_value(flag: &str) -> bool {
    VALUE_FLAG_GROUPS.iter().any(|group| group.contains(&flag))
}

pub(crate) fn flag_takes_value_for(subcmd: Option<&str>, flag: &str) -> bool {
    if subcmd == Some("run") && flag == "--os" {
        return true;
    }
    if subcmd == Some("objdump") {
        // `-C` is boolean `--demangle` on `objdump`, whereas it takes a directory on `project vcs`.
        if flag == "-C" {
            return false;
        }
        // GNU short-flag clusters (e.g. `-dM intel`, `-dj .text`, `-db binary`, `-dm x86_64`)
        // consume the following argv token iff a value-taking short flag appears as the LAST char.
        if flag.starts_with('-') && !flag.starts_with("--") && flag.len() > 2 && !flag.contains('=')
        {
            let mut chars = flag[1..].chars().peekable();
            while let Some(ch) = chars.next() {
                if matches!(ch, 'j' | 'M' | 'b' | 'm') {
                    return chars.peek().is_none();
                }
            }
            return false;
        }
    }
    flag_takes_value(flag)
}
