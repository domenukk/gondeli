// SPDX-License-Identifier: MIT OR Apache-2.0
//! REST endpoint handlers for `/api/world/*` served by [`crate::world_srv::WorldServer`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_agent::gndli_system::{
    ChipId, NetLinkProfile, NetPortId, SysError, WorldRuntime, WorldSnapshot,
};
use gndli_agent::session_world::{
    load_world_from_spec_with_cache, read_world_chip_frame, read_world_frame, resolve_chip_id,
};
use gndli_agent::{AgentError, decode_base64, encode_base64, encode_hex, parse_address};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::args::DEFAULT_WORLD_QUANTA;
use crate::workbench_ws::encode_gdfb;
use crate::world_srv::{
    ChipBookmark, ClusterBookmark, MAX_WORLD_BOOKMARKS, MachineBookmark, WorldServerState,
};

const MAX_BOOKMARK_NAME_LEN: usize = 256;
const MAX_WORLD_API_QUANTA: u64 = 1_000_000;
const MAX_WORLD_API_INSNS: u64 = 10_000_000;
const MAX_VLAN_ID: u16 = 4_095;
const MAX_LINK_BPS: u16 = 10_000;

fn bounded_quanta(raw: u64) -> Result<u64, ApiError> {
    if raw > MAX_WORLD_API_QUANTA {
        return Err(ApiError::bad_request(format!(
            "quanta {raw} exceeds maximum {MAX_WORLD_API_QUANTA}"
        )));
    }
    Ok(raw)
}

fn bounded_insns(raw: u64) -> Result<u64, ApiError> {
    if raw == 0 || raw > MAX_WORLD_API_INSNS {
        return Err(ApiError::bad_request(format!(
            "insns {raw} out of range 1..={MAX_WORLD_API_INSNS}"
        )));
    }
    Ok(raw)
}

/// Successful `/api/world/*` response payload.
pub(crate) enum ApiResponse {
    Json(String),
    Binary(Vec<u8>),
    NoContent,
}

/// Typed HTTP error returned by `/api/world/*` endpoint dispatch.
pub(crate) struct ApiError {
    pub(crate) status: u16,
    pub(crate) message: String,
    pub(crate) allow: Option<&'static str>,
}

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: msg.into(),
            allow: None,
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: msg.into(),
            allow: None,
        }
    }

    fn method_not_allowed(allow: &'static str) -> Self {
        Self {
            status: 405,
            message: "method not allowed".to_string(),
            allow: Some(allow),
        }
    }

    fn conflict(msg: impl Into<String>) -> Self {
        Self {
            status: 409,
            message: msg.into(),
            allow: None,
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: msg.into(),
            allow: None,
        }
    }
}

#[derive(Deserialize)]
struct EmptyObj {}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChipSelector {
    Id(u32),
    Name(String),
}

#[derive(Deserialize)]
struct QuantaReq {
    #[serde(default)]
    quanta: Option<u64>,
}

#[derive(Deserialize)]
struct MachineReq {
    machine: String,
}

#[derive(Deserialize)]
struct StepMachineReq {
    machine: String,
    #[serde(default)]
    quanta: Option<u64>,
}

#[derive(Deserialize)]
struct StepChipReq {
    machine: String,
    #[serde(default)]
    chip: Option<ChipSelector>,
    #[serde(default)]
    insns: Option<u64>,
}

#[derive(Deserialize)]
struct MachineChipReq {
    machine: String,
    #[serde(default)]
    chip: Option<ChipSelector>,
}

#[derive(Deserialize)]
struct MachineClusterReq {
    machine: String,
    cluster: String,
}

#[derive(Deserialize)]
struct NameReq {
    name: String,
}

#[derive(Deserialize)]
struct SnapshotMachineReq {
    machine: String,
    name: String,
}

#[derive(Deserialize)]
struct SnapshotClusterReq {
    machine: String,
    cluster: String,
    name: String,
}

#[derive(Deserialize)]
struct RestoreClusterReq {
    machine: String,
    #[serde(default)]
    cluster: Option<String>,
    name: String,
}

#[derive(Deserialize)]
struct SnapshotChipReq {
    machine: String,
    #[serde(default)]
    chip: Option<ChipSelector>,
    name: String,
}

#[derive(Deserialize)]
struct SerialWriteReq {
    machine: String,
    #[serde(default)]
    chip: Option<ChipSelector>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    bytes_b64: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadSpecWrapper {
    spec: String,
}

fn deserialize_non_null<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

fn deserialize_tri_opt<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
struct LinkProfileReq {
    switch: String,
    port: u32,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    profile: Option<NetLinkProfile>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    latency_ps: Option<u128>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    jitter_ps: Option<u128>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    drop_bps: Option<u16>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    corrupt_bps: Option<u16>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    duplicate_bps: Option<u16>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    partitioned: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_tri_opt")]
    vlan_id: Option<Option<u16>>,
}

#[derive(Serialize)]
struct StatusResp<S> {
    ok: bool,
    status: S,
}

#[derive(Serialize)]
struct ReportStatusResp<R, S> {
    ok: bool,
    report: R,
    status: S,
}

#[derive(Serialize)]
struct ExitStatusResp<E, S> {
    ok: bool,
    exit: E,
    status: S,
}

#[derive(Serialize)]
struct RestoreResp<'a, S> {
    ok: bool,
    name: &'a str,
    status: S,
}

#[derive(Serialize)]
struct WorldSnapshotResp<'a> {
    ok: bool,
    name: &'a str,
    kind: &'static str,
    digest_hex: String,
}

#[derive(Serialize)]
struct MachineSnapshotResp<'a> {
    ok: bool,
    name: &'a str,
    kind: &'static str,
    machine: &'a str,
}

#[derive(Serialize)]
struct ClusterSnapshotResp<'a> {
    ok: bool,
    name: &'a str,
    kind: &'static str,
    machine: &'a str,
    cluster: &'a str,
}

#[derive(Serialize)]
struct ChipSnapshotResp<'a> {
    ok: bool,
    name: &'a str,
    kind: &'static str,
    machine: &'a str,
    chip: u16,
}

#[derive(Serialize)]
struct MachineBookmarkEntry<'a> {
    name: &'a str,
    machine: &'a str,
}

#[derive(Serialize)]
struct ClusterBookmarkEntry<'a> {
    name: &'a str,
    machine: &'a str,
    cluster: &'a str,
}

#[derive(Serialize)]
struct ChipBookmarkEntry<'a> {
    name: &'a str,
    machine: &'a str,
    chip: u16,
}

#[derive(Serialize)]
struct SnapshotListResp<'a> {
    ok: bool,
    world: Vec<&'a str>,
    machine: Vec<MachineBookmarkEntry<'a>>,
    cluster: Vec<ClusterBookmarkEntry<'a>>,
    chip: Vec<ChipBookmarkEntry<'a>>,
}

#[derive(Serialize)]
struct SnapshotImportResp<'a> {
    ok: bool,
    name: &'a str,
    bytes: usize,
    digest_hex: String,
}

#[derive(Serialize)]
struct SerialReadResp<'a> {
    ok: bool,
    machine: &'a str,
    chip: u16,
    text: String,
    bytes_b64: String,
    len: usize,
}

#[derive(Serialize)]
struct SerialWriteResp {
    ok: bool,
    written: usize,
}

#[derive(Serialize)]
struct LoadChipImageResp {
    ok: bool,
    bytes: usize,
    load_addr: u64,
}

fn json_response<T: Serialize>(payload: &T) -> Result<ApiResponse, ApiError> {
    serde_json::to_string(payload)
        .map(ApiResponse::Json)
        .map_err(|err| ApiError::internal(format!("failed to serialize JSON response: {err}")))
}

/// Dispatch one authenticated `/api/world/*` request against the locked [`WorldServerState`].
pub(crate) fn dispatch_world_api(
    state: &mut WorldServerState,
    method: &str,
    path: &str,
    query: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    match path {
        "/api/world/status" => {
            require_method(method, "GET")?;
            status_response(&state.world)
        }
        "/api/world/start" => {
            require_method(method, "POST")?;
            let _empty: EmptyObj = parse_json_body(body)?;
            state.world.start_world();
            status_response(&state.world)
        }
        "/api/world/stop" => {
            require_method(method, "POST")?;
            let _empty: EmptyObj = parse_json_body(body)?;
            state.world.stop_world();
            status_response(&state.world)
        }
        "/api/world/reset" => {
            require_method(method, "POST")?;
            let _empty: EmptyObj = parse_json_body(body)?;
            state.world.reset().map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/run" => {
            require_method(method, "POST")?;
            let req: QuantaReq = parse_json_body(body)?;
            let quanta = bounded_quanta(req.quanta.unwrap_or(DEFAULT_WORLD_QUANTA))?;
            let report = state.world.run_quanta(quanta).map_err(sys_err_to_api)?;
            json_response(&ReportStatusResp {
                ok: true,
                report,
                status: state.world.status(),
            })
        }
        "/api/world/step" => {
            require_method(method, "POST")?;
            let req: QuantaReq = parse_json_body(body)?;
            let quanta = bounded_quanta(req.quanta.unwrap_or(1))?;
            let report = state.world.step_world(quanta).map_err(sys_err_to_api)?;
            json_response(&ReportStatusResp {
                ok: true,
                report,
                status: state.world.status(),
            })
        }
        "/api/world/step-machine" => {
            require_method(method, "POST")?;
            let req: StepMachineReq = parse_json_body(body)?;
            let quanta = bounded_quanta(req.quanta.unwrap_or(1))?;
            let report = state
                .world
                .step_machine_isolated(&req.machine, quanta)
                .map_err(sys_err_to_api)?;
            json_response(&ReportStatusResp {
                ok: true,
                report,
                status: state.world.status(),
            })
        }
        "/api/world/step-chip" => {
            require_method(method, "POST")?;
            let req: StepChipReq = parse_json_body(body)?;
            let insns = bounded_insns(req.insns.unwrap_or(1))?;
            let chip = resolve_chip_selector(&state.world, &req.machine, req.chip.as_ref())?;
            let exit = state
                .world
                .step_chip_isolated(&req.machine, chip, insns)
                .map_err(sys_err_to_api)?;
            json_response(&ExitStatusResp {
                ok: true,
                exit,
                status: state.world.status(),
            })
        }
        "/api/world/pause-chip" => {
            require_method(method, "POST")?;
            let req: MachineChipReq = parse_json_body(body)?;
            let chip = resolve_chip_selector(&state.world, &req.machine, req.chip.as_ref())?;
            state
                .world
                .pause_chip(&req.machine, chip)
                .map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/resume-chip" => {
            require_method(method, "POST")?;
            let req: MachineChipReq = parse_json_body(body)?;
            let chip = resolve_chip_selector(&state.world, &req.machine, req.chip.as_ref())?;
            state
                .world
                .resume_chip(&req.machine, chip)
                .map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/pause-machine" => {
            require_method(method, "POST")?;
            let req: MachineReq = parse_json_body(body)?;
            state
                .world
                .pause_machine(&req.machine)
                .map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/resume-machine" => {
            require_method(method, "POST")?;
            let req: MachineReq = parse_json_body(body)?;
            state
                .world
                .resume_machine(&req.machine)
                .map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/pause-cluster" => {
            require_method(method, "POST")?;
            let req: MachineClusterReq = parse_json_body(body)?;
            state
                .world
                .pause_cluster(&req.machine, &req.cluster)
                .map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/resume-cluster" => {
            require_method(method, "POST")?;
            let req: MachineClusterReq = parse_json_body(body)?;
            state
                .world
                .resume_cluster(&req.machine, &req.cluster)
                .map_err(sys_err_to_api)?;
            status_response(&state.world)
        }
        "/api/world/link-profile" => {
            require_method(method, "POST")?;
            handle_link_profile(state, body)
        }
        "/api/world/snapshot" => {
            require_method(method, "POST")?;
            handle_snapshot_world(state, body)
        }
        "/api/world/restore" => {
            require_method(method, "POST")?;
            handle_restore_world(state, body)
        }
        "/api/world/snapshot-machine" => {
            require_method(method, "POST")?;
            handle_snapshot_machine(state, body)
        }
        "/api/world/restore-machine" => {
            require_method(method, "POST")?;
            handle_restore_machine(state, body)
        }
        "/api/world/snapshot-cluster" => {
            require_method(method, "POST")?;
            handle_snapshot_cluster(state, body)
        }
        "/api/world/restore-cluster" => {
            require_method(method, "POST")?;
            handle_restore_cluster(state, body)
        }
        "/api/world/snapshot-chip" => {
            require_method(method, "POST")?;
            handle_snapshot_chip(state, body)
        }
        "/api/world/restore-chip" => {
            require_method(method, "POST")?;
            handle_restore_chip(state, body)
        }
        "/api/world/snapshots" => {
            require_method(method, "GET")?;
            handle_list_snapshots(state)
        }
        "/api/world/snapshot-blob" => {
            require_method(method, "GET")?;
            let name = require_query(query, "name")?;
            let snap = state
                .world_bookmarks
                .get(name)
                .ok_or_else(|| ApiError::not_found(format!("unknown world snapshot `{name}`")))?;
            let bytes = snap.to_bytes().map_err(sys_err_to_api)?;
            Ok(ApiResponse::Binary(bytes))
        }
        "/api/world/snapshot-import" => {
            require_method(method, "POST")?;
            handle_snapshot_import(state, query, body)
        }
        "/api/world/serial" => {
            require_method(method, "GET")?;
            handle_serial_read(state, query)
        }
        "/api/world/serial-write" => {
            require_method(method, "POST")?;
            handle_serial_write(state, body)
        }
        "/api/world/frame" => {
            require_method(method, "GET")?;
            handle_frame_read(state, query)
        }
        "/api/world/load-spec" => {
            require_method(method, "POST")?;
            handle_load_spec(state, body)
        }
        "/api/world/load-chip-image" => {
            require_method(method, "POST")?;
            handle_load_chip_image(state, query, body)
        }
        _ => Err(ApiError::not_found(format!("unknown endpoint `{path}`"))),
    }
}

fn require_method(actual: &str, expected: &'static str) -> Result<(), ApiError> {
    if actual == expected {
        Ok(())
    } else if expected == "GET" {
        Err(ApiError::method_not_allowed("GET, OPTIONS"))
    } else {
        Err(ApiError::method_not_allowed("POST, OPTIONS"))
    }
}

fn status_response(world: &WorldRuntime) -> Result<ApiResponse, ApiError> {
    json_response(&StatusResp {
        ok: true,
        status: world.status(),
    })
}

fn handle_link_profile(state: &mut WorldServerState, body: &[u8]) -> Result<ApiResponse, ApiError> {
    let req: LinkProfileReq = parse_json_body(body)?;
    let port_id = NetPortId(req.port);
    let mut profile = if let Some(prof) = req.profile {
        prof
    } else {
        let mut cur = state
            .world
            .link_profile(&req.switch, port_id)
            .unwrap_or_default();
        if let Some(v) = req.latency_ps {
            cur.latency_ps = v;
        }
        if let Some(v) = req.jitter_ps {
            cur.jitter_ps = v;
        }
        if let Some(v) = req.drop_bps {
            cur.drop_bps = v;
        }
        if let Some(v) = req.corrupt_bps {
            cur.corrupt_bps = v;
        }
        if let Some(v) = req.duplicate_bps {
            cur.duplicate_bps = v;
        }
        if let Some(v) = req.partitioned {
            cur.partitioned = v;
        }
        if let Some(v) = req.vlan_id {
            cur.vlan_id = v;
        }
        cur
    };
    profile.drop_bps = profile.drop_bps.min(MAX_LINK_BPS);
    profile.corrupt_bps = profile.corrupt_bps.min(MAX_LINK_BPS);
    profile.duplicate_bps = profile.duplicate_bps.min(MAX_LINK_BPS);
    if let Some(vlan) = profile.vlan_id
        && vlan > MAX_VLAN_ID
    {
        return Err(ApiError::bad_request(format!(
            "vlan_id {vlan} exceeds maximum {MAX_VLAN_ID}"
        )));
    }
    state
        .world
        .set_link_profile(&req.switch, port_id, profile)
        .map_err(sys_err_to_api)?;
    status_response(&state.world)
}

fn handle_snapshot_world(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: NameReq = parse_json_body(body)?;
    let name = validate_bookmark_name(&req.name)?;
    check_bookmark_cap(&state.world_bookmarks, name, "world")?;
    let snap = state.world.snapshot().map_err(sys_err_to_api)?;
    let digest_hex = encode_hex(&state.world.state_digest());
    let _prev = state.world_bookmarks.insert(name.to_string(), snap);
    json_response(&WorldSnapshotResp {
        ok: true,
        name,
        kind: "world",
        digest_hex,
    })
}

fn handle_restore_world(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: NameReq = parse_json_body(body)?;
    let snap = state
        .world_bookmarks
        .get(&req.name)
        .ok_or_else(|| ApiError::not_found(format!("unknown world snapshot `{}`", req.name)))?
        .clone();
    state.world.restore(&snap).map_err(sys_err_to_api)?;
    json_response(&RestoreResp {
        ok: true,
        name: &req.name,
        status: state.world.status(),
    })
}

fn handle_snapshot_machine(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: SnapshotMachineReq = parse_json_body(body)?;
    let name = validate_bookmark_name(&req.name)?;
    check_bookmark_cap(&state.machine_bookmarks, name, "machine")?;
    let snapshot = state
        .world
        .snapshot_machine(&req.machine)
        .map_err(sys_err_to_api)?;
    let _prev = state.machine_bookmarks.insert(
        name.to_string(),
        MachineBookmark {
            machine: req.machine.clone(),
            snapshot,
        },
    );
    json_response(&MachineSnapshotResp {
        ok: true,
        name,
        kind: "machine",
        machine: &req.machine,
    })
}

fn handle_restore_machine(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: SnapshotMachineReq = parse_json_body(body)?;
    let entry = state
        .machine_bookmarks
        .get(&req.name)
        .ok_or_else(|| ApiError::not_found(format!("unknown machine snapshot `{}`", req.name)))?;
    if entry.machine != req.machine {
        return Err(ApiError::bad_request(format!(
            "machine snapshot `{}` belongs to `{}`, not `{}`",
            req.name, entry.machine, req.machine
        )));
    }
    let snapshot = entry.snapshot.clone();
    state
        .world
        .restore_machine(&req.machine, &snapshot)
        .map_err(sys_err_to_api)?;
    json_response(&RestoreResp {
        ok: true,
        name: &req.name,
        status: state.world.status(),
    })
}

fn handle_snapshot_cluster(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: SnapshotClusterReq = parse_json_body(body)?;
    let name = validate_bookmark_name(&req.name)?;
    check_bookmark_cap(&state.cluster_bookmarks, name, "cluster")?;
    let snapshot = state
        .world
        .snapshot_cluster(&req.machine, &req.cluster)
        .map_err(sys_err_to_api)?;
    let _prev = state.cluster_bookmarks.insert(
        name.to_string(),
        ClusterBookmark {
            machine: req.machine.clone(),
            cluster: req.cluster.clone(),
            snapshot,
        },
    );
    json_response(&ClusterSnapshotResp {
        ok: true,
        name,
        kind: "cluster",
        machine: &req.machine,
        cluster: &req.cluster,
    })
}

fn handle_restore_cluster(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: RestoreClusterReq = parse_json_body(body)?;
    let entry = state
        .cluster_bookmarks
        .get(&req.name)
        .ok_or_else(|| ApiError::not_found(format!("unknown cluster snapshot `{}`", req.name)))?;
    if entry.machine != req.machine {
        return Err(ApiError::bad_request(format!(
            "cluster snapshot `{}` belongs to machine `{}`, not `{}`",
            req.name, entry.machine, req.machine
        )));
    }
    if let Some(ref cluster) = req.cluster
        && entry.cluster != *cluster
    {
        return Err(ApiError::bad_request(format!(
            "cluster snapshot `{}` belongs to cluster `{}`, not `{cluster}`",
            req.name, entry.cluster
        )));
    }
    let snapshot = entry.snapshot.clone();
    state
        .world
        .restore_cluster(&req.machine, &snapshot)
        .map_err(sys_err_to_api)?;
    json_response(&RestoreResp {
        ok: true,
        name: &req.name,
        status: state.world.status(),
    })
}

fn handle_snapshot_chip(
    state: &mut WorldServerState,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let req: SnapshotChipReq = parse_json_body(body)?;
    let chip = resolve_chip_selector(&state.world, &req.machine, req.chip.as_ref())?;
    let name = validate_bookmark_name(&req.name)?;
    check_bookmark_cap(&state.chip_bookmarks, name, "chip")?;
    let snapshot = state
        .world
        .snapshot_chip(&req.machine, chip)
        .map_err(sys_err_to_api)?;
    let _prev = state.chip_bookmarks.insert(
        name.to_string(),
        ChipBookmark {
            machine: req.machine.clone(),
            chip,
            snapshot,
        },
    );
    json_response(&ChipSnapshotResp {
        ok: true,
        name,
        kind: "chip",
        machine: &req.machine,
        chip: chip.0,
    })
}

fn handle_restore_chip(state: &mut WorldServerState, body: &[u8]) -> Result<ApiResponse, ApiError> {
    let req: SnapshotChipReq = parse_json_body(body)?;
    let chip = resolve_chip_selector(&state.world, &req.machine, req.chip.as_ref())?;
    let entry = state
        .chip_bookmarks
        .get(&req.name)
        .ok_or_else(|| ApiError::not_found(format!("unknown chip snapshot `{}`", req.name)))?;
    if entry.machine != req.machine || entry.chip != chip {
        return Err(ApiError::bad_request(format!(
            "chip snapshot `{}` belongs to `{}` chip {}, not `{}` chip {}",
            req.name, entry.machine, entry.chip.0, req.machine, chip.0
        )));
    }
    let snapshot = entry.snapshot.clone();
    state
        .world
        .restore_chip(&req.machine, chip, &snapshot)
        .map_err(sys_err_to_api)?;
    json_response(&RestoreResp {
        ok: true,
        name: &req.name,
        status: state.world.status(),
    })
}

fn handle_list_snapshots(state: &WorldServerState) -> Result<ApiResponse, ApiError> {
    let world: Vec<&str> = state.world_bookmarks.keys().map(String::as_str).collect();
    let machine: Vec<MachineBookmarkEntry<'_>> = state
        .machine_bookmarks
        .iter()
        .map(|(name, entry)| MachineBookmarkEntry {
            name: name.as_str(),
            machine: entry.machine.as_str(),
        })
        .collect();
    let cluster: Vec<ClusterBookmarkEntry<'_>> = state
        .cluster_bookmarks
        .iter()
        .map(|(name, entry)| ClusterBookmarkEntry {
            name: name.as_str(),
            machine: entry.machine.as_str(),
            cluster: entry.cluster.as_str(),
        })
        .collect();
    let chip: Vec<ChipBookmarkEntry<'_>> = state
        .chip_bookmarks
        .iter()
        .map(|(name, entry)| ChipBookmarkEntry {
            name: name.as_str(),
            machine: entry.machine.as_str(),
            chip: entry.chip.0,
        })
        .collect();
    json_response(&SnapshotListResp {
        ok: true,
        world,
        machine,
        cluster,
        chip,
    })
}

fn handle_snapshot_import(
    state: &mut WorldServerState,
    query: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let name = validate_bookmark_name(require_query(query, "name")?)?;
    let restore_now = match query.get("restore").map(String::as_str) {
        None | Some("false") => false,
        Some("true") => true,
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "invalid restore flag `{other}` (expected true or false)"
            )));
        }
    };
    check_bookmark_cap(&state.world_bookmarks, name, "world")?;
    let snap = WorldSnapshot::from_bytes(body)
        .map_err(|err| ApiError::bad_request(format!("invalid world snapshot blob: {err}")))?;
    if restore_now {
        state.world.restore(&snap).map_err(sys_err_to_api)?;
    }
    let digest_hex = blake3::hash(body).to_hex().to_string();
    let _prev = state.world_bookmarks.insert(name.to_string(), snap);
    json_response(&SnapshotImportResp {
        ok: true,
        name,
        bytes: body.len(),
        digest_hex,
    })
}

fn handle_serial_read(
    state: &mut WorldServerState,
    query: &BTreeMap<String, String>,
) -> Result<ApiResponse, ApiError> {
    let machine = require_query(query, "machine")?;
    let chip_raw = query.get("chip").map_or("0", String::as_str);
    let chip = resolve_chip_from_str(&state.world, machine, chip_raw)?;
    let bytes = state
        .world
        .drain_uart_tx(machine, chip)
        .map_err(sys_err_to_api)?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let bytes_b64 = encode_base64(&bytes);
    json_response(&SerialReadResp {
        ok: true,
        machine,
        chip: chip.0,
        text,
        bytes_b64,
        len: bytes.len(),
    })
}

fn handle_serial_write(state: &mut WorldServerState, body: &[u8]) -> Result<ApiResponse, ApiError> {
    let req: SerialWriteReq = parse_json_body(body)?;
    let chip = resolve_chip_selector(&state.world, &req.machine, req.chip.as_ref())?;
    let payload: Vec<u8> = match (req.text.as_deref(), req.bytes_b64.as_deref()) {
        (Some(text), None) => text.as_bytes().to_vec(),
        (None, Some(b64)) => decode_base64(b64)
            .map_err(|err| ApiError::bad_request(format!("invalid bytes_b64: {err}")))?,
        (Some(_), Some(_)) => {
            return Err(ApiError::bad_request(
                "specify only one of `text` or `bytes_b64`",
            ));
        }
        (None, None) => {
            return Err(ApiError::bad_request(
                "missing required `text` or `bytes_b64` field",
            ));
        }
    };
    let written = state
        .world
        .push_uart_rx(&req.machine, chip, &payload)
        .map_err(sys_err_to_api)?;
    json_response(&SerialWriteResp { ok: true, written })
}

fn handle_frame_read(
    state: &WorldServerState,
    query: &BTreeMap<String, String>,
) -> Result<ApiResponse, ApiError> {
    let machine = require_query(query, "machine")?;
    let frame = if let Some(chip_raw) = query.get("chip") {
        let chip = resolve_chip_from_str(&state.world, machine, chip_raw)?;
        read_world_chip_frame(&state.world, machine, chip).map_err(agent_err_to_api)?
    } else {
        read_world_frame(&state.world, machine).map_err(agent_err_to_api)?
    };
    match frame {
        Some(frame) => {
            let encoded = encode_gdfb(frame.width, frame.height, &frame.rgba)
                .map_err(|err| ApiError::internal(err.to_string()))?;
            Ok(ApiResponse::Binary(encoded))
        }
        None => Ok(ApiResponse::NoContent),
    }
}

fn handle_load_spec(state: &mut WorldServerState, body: &[u8]) -> Result<ApiResponse, ApiError> {
    let raw_text = std::str::from_utf8(body)
        .map_err(|err| ApiError::bad_request(format!("spec body is not valid UTF-8: {err}")))?;
    let unwrapped = serde_json::from_str::<LoadSpecWrapper>(raw_text);
    let spec_text = match unwrapped {
        Ok(ref wrapper) => wrapper.spec.as_str(),
        Err(_not_wrapper) => raw_text,
    };
    let new_world = load_world_from_spec_with_cache(spec_text, &mut state.isa_cache)
        .map_err(agent_err_to_api)?;
    state.world = new_world;
    state.clear_bookmarks();
    status_response(&state.world)
}

fn handle_load_chip_image(
    state: &mut WorldServerState,
    query: &BTreeMap<String, String>,
    body: &[u8],
) -> Result<ApiResponse, ApiError> {
    let machine_name = require_query(query, "machine")?;
    let chip_raw = query.get("chip").map_or("0", String::as_str);
    let addr_raw = require_query(query, "load_addr")?;
    let load_addr = parse_address(addr_raw)
        .map_err(|err| ApiError::bad_request(format!("invalid load_addr `{addr_raw}`: {err}")))?;
    let chip_id = resolve_chip_from_str(&state.world, machine_name, chip_raw)?;
    let machine = state
        .world
        .machine_mut(machine_name)
        .ok_or_else(|| ApiError::not_found(format!("unknown machine `{machine_name}`")))?;
    let chip = machine.chip_mut(chip_id).ok_or_else(|| {
        ApiError::not_found(format!(
            "unknown chip {} in machine `{machine_name}`",
            chip_id.0
        ))
    })?;
    chip.load_phys(load_addr, body).map_err(sys_err_to_api)?;
    json_response(&LoadChipImageResp {
        ok: true,
        bytes: body.len(),
        load_addr,
    })
}

fn resolve_chip_selector(
    world: &WorldRuntime,
    machine_name: &str,
    sel: Option<&ChipSelector>,
) -> Result<ChipId, ApiError> {
    match sel {
        None => resolve_chip_from_str(world, machine_name, "0"),
        Some(ChipSelector::Id(id)) => resolve_chip_from_str(world, machine_name, &id.to_string()),
        Some(ChipSelector::Name(name)) => resolve_chip_from_str(world, machine_name, name),
    }
}

fn resolve_chip_from_str(
    world: &WorldRuntime,
    machine_name: &str,
    raw: &str,
) -> Result<ChipId, ApiError> {
    let machine = world
        .machine(machine_name)
        .ok_or_else(|| ApiError::not_found(format!("unknown machine `{machine_name}`")))?;
    resolve_chip_id(machine, raw).map_err(agent_err_to_api)
}

fn parse_json_body<T: DeserializeOwned>(body: &[u8]) -> Result<T, ApiError> {
    let trimmed = body
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&b"{}"[..], |start| &body[start..]);
    if trimmed.first() != Some(&b'{') {
        return Err(ApiError::bad_request("request body must be a JSON object"));
    }
    serde_json::from_slice::<T>(trimmed)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}")))
}

fn require_query<'a>(query: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str, ApiError> {
    query
        .get(key)
        .map(String::as_str)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| ApiError::bad_request(format!("missing required query parameter `{key}`")))
}

fn validate_bookmark_name(name: &str) -> Result<&str, ApiError> {
    if name.is_empty() || name.len() > MAX_BOOKMARK_NAME_LEN {
        return Err(ApiError::bad_request(format!(
            "snapshot name length must be 1..={MAX_BOOKMARK_NAME_LEN}"
        )));
    }
    if name.bytes().any(|b| b.is_ascii_control()) {
        return Err(ApiError::bad_request(
            "snapshot name must not contain ASCII control characters",
        ));
    }
    Ok(name)
}

fn check_bookmark_cap<T>(
    map: &BTreeMap<String, T>,
    name: &str,
    kind: &str,
) -> Result<(), ApiError> {
    if !map.contains_key(name) && map.len() >= MAX_WORLD_BOOKMARKS {
        return Err(ApiError::bad_request(format!(
            "{kind} snapshot bookmark limit ({MAX_WORLD_BOOKMARKS}) reached"
        )));
    }
    Ok(())
}

fn sys_err_to_api(err: SysError) -> ApiError {
    match err {
        SysError::UnknownChip(_) | SysError::UnknownSmmu(_) => ApiError::not_found(err.to_string()),
        SysError::Poisoned(_) | SysError::DuplicateChip(_) => ApiError::conflict(err.to_string()),
        SysError::InvalidConfig(ref msg) | SysError::Snapshot(ref msg) => {
            let lower = msg.to_ascii_lowercase();
            if lower.contains("unknown") || lower.contains("not found") {
                ApiError::not_found(err.to_string())
            } else {
                ApiError::bad_request(err.to_string())
            }
        }
        other => ApiError::internal(other.to_string()),
    }
}

fn agent_err_to_api(err: AgentError) -> ApiError {
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("unknown") || lower.contains("not found") {
        ApiError::not_found(msg)
    } else {
        ApiError::bad_request(msg)
    }
}
