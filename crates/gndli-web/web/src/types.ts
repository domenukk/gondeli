// SPDX-License-Identifier: MIT OR Apache-2.0
// Strict TypeScript protocol and state contracts for the Gondeli Wasm workbench.

export type SideTab = "functions" | "symbols" | "segments" | "findings";
export type ViewTab = "disasm" | "c" | "rs" | "mid_ir" | "emu" | "player" | "world";
export type SourceFormat = "c" | "rs";
export type DialogMode = "rename" | "comment";
export type ScrollTarget = "disasm" | "source" | null;
export type DisplayMode = "local" | "ws";
export type DisplayLayout = "display" | "split" | "console";
export type InputMode = "kbd" | "pad";
export type BoardId = "aarch64_virt" | "riscv64_virt" | "arm_virt" | "x86_64_pc" | "cortex_m33_tz";

export interface WasmExports {
  memory: WebAssembly.Memory;
  gndli_alloc(len: number): number;
  gndli_dealloc(ptr: number, len: number): void;
  gndli_web_init(): number;
  gndli_web_version(): bigint | number;
  gndli_web_dispatch(ptr: number, len: number): bigint | number;
  gndli_web_load_binary(ptr: number, len: number): bigint | number;
  gndli_web_load_isa(ptr: number, len: number): bigint | number;
  // Optional Wave 7 additive ABI exports (probed at runtime for backward compatibility).
  gndli_web_probe_binary?: (ptr: number, len: number) => bigint | number;
  gndli_web_call_bin?: (
    reqPtr: number,
    reqLen: number,
    binPtr: number,
    binLen: number,
  ) => bigint | number;
  gndli_web_take_blob?: () => bigint | number;
  gndli_web_sys_frame?: () => bigint | number;
  gndli_jit_sync_in?: (targetKind: number, budget: bigint) => number;
  gndli_jit_info_ptr?: () => number;
  gndli_jit_compile?: (pcLo: number, pcHi: number, ctxW0: number) => bigint | number;
  gndli_jit_mem_load?: (ctxBase: number, addr: bigint, size: number) => bigint;
  gndli_jit_mem_store?: (ctxBase: number, addr: bigint, val: bigint, size: number) => number;
  gndli_jit_bailout?: (ctxBase: number, instPc: bigint) => number;
  gndli_jit_sync_out?: () => bigint | number;
  gndli_jit_reset?: () => void;
}

export interface WasmCapabilities {
  hasProbeBinary: boolean;
  hasCallBin: boolean;
  hasTakeBlob: boolean;
  hasSysFrame: boolean;
  hasJit: boolean;
}

export interface RpcEnvelope<T> {
  ok: boolean;
  data?: T;
  error?: string;
}

export interface PolicyState {
  decompile: "allowed" | "forbidden";
  allow_ir_output: boolean;
  allow_disasm: boolean;
}

export interface InfoData {
  version: string;
  loaded: boolean;
  revision: number | null;
  digest: string | null;
  arch: string | null;
  endian: string | null;
  format: string | null;
  base_addr: string | null;
  entry_points: string[];
  function_count: number;
  symbol_count: number;
  segment_count: number;
  annotation_count: number;
  reloc_count: number;
  isa_loaded: boolean;
  isa_language_id: string | null;
  isa_arch: string | null;
  isa_addr_bits?: number | null;
  isa_digest: string | null;
  emu_active: boolean;
  ttd_active: boolean;
  sys_active?: boolean;
  isa_hot_isa?: boolean;
  isa_exec_only?: boolean;
  jit_smc_epoch?: number;
  policy?: PolicyState;
  last_error: string | null;
}

export interface LoadBinaryData {
  format: string;
  arch: string;
  function_count: number;
}

export interface ProbeBinaryData {
  format?: string;
  arch?: string;
  endian?: string;
  bits?: number;
  language_id?: string | null;
  recommended_language_id?: string | null;
  entry?: string | null;
}

export interface LoadIsaData {
  language_id?: string | null;
  arch: string;
  addr_bits: number;
  hot_isa?: boolean;
  exec_only?: boolean;
}

export interface IsaIndexEntry {
  language_id: string;
  filename: string;
  arch?: string;
  bits?: number;
  endian?: string;
  size_bytes?: number;
  etag?: string;
}

export interface KernelIndexEntry {
  filename: string;
  name?: string;
  kind?: "kernel" | "initrd" | "dtb" | "raw" | string;
  arch?: string;
  board?: BoardId | string;
  size_bytes?: number;
  load_addr?: string;
  is_raw_bin?: boolean;
  cmdline?: string;
}

export interface FunctionItem {
  name: string;
  addr: string;
  size?: number | null;
  is_thunk?: boolean;
  is_noreturn?: boolean;
}

export interface SymbolItem {
  name: string;
  addr: string;
  kind: string;
  size?: number | null;
}

export interface SegmentItem {
  name: string;
  perms: string;
  start: string;
  end: string;
  size: number;
}

export interface FindingItem {
  rule_id: string;
  severity: string;
  fidelity: string;
  title: string;
  func_addr: string;
  site_addr: string;
}

export interface ListEnvelope<T> {
  items: T[];
  total?: number;
  offset?: number;
  limit?: number;
  next_offset?: number | null;
  truncated?: boolean;
}

export interface DisasmInst {
  addr: string;
  bytes_hex: string;
  mnemonic: string;
  operands: string;
  comment?: string | null;
}

export interface DisasmData {
  instructions?: DisasmInst[];
}

export interface SourceSpan {
  line: number;
  addr: string;
}

export interface SourceMetrics {
  loc?: number;
  goto_count?: number;
  cyclomatic_complexity?: number;
  cast_count?: number;
}

export interface SourceData {
  format: string;
  code?: string;
  metrics?: SourceMetrics;
  source_map?: SourceSpan[];
}

export interface DecompileBatchItem {
  func: string;
  addr: string;
  offset: number;
  ok: boolean;
  data?: SourceData;
  error?: string;
}

export interface DecompileBatchData {
  items: DecompileBatchItem[];
  total: number;
  offset: number;
  limit: number;
  next_offset: number | null;
  truncated: boolean;
  succeeded: number;
  failed: number;
  format: SourceFormat;
}

export interface MidIrData {
  text?: string;
}

export interface QueryData {
  columns?: string[];
  rows: Array<Array<string | number | boolean | null | undefined>>;
  row_count: number;
  functions_analyzed: number;
}

export interface CweScanData {
  findings?: FindingItem[];
  total: number;
  functions_analyzed: number;
}

export interface SarifReport {
  runs?: Array<{ results?: unknown[] }>;
}

export interface MutationData {
  name?: string;
  revision: number;
  digest: string;
}

export interface JitTelemetry {
  active: boolean;
  mips: number;
  compiledBlocks: number;
  insns: number;
  elapsedMs: number;
  exit: string;
  bailouts: number;
  smcFlushes: number;
}

export interface EmuData {
  exit?: string;
  pc?: string;
  icount?: number;
  min_icount?: number;
  max_icount?: number;
  ttd_active?: boolean;
  regs?: Record<string, string | number>;
  stdout?: string;
  stderr?: string;
  jit?: JitTelemetry;
}

export interface SysBootParams {
  board: BoardId;
  ram_mb: number;
  cmdline?: string;
  width: number;
  height: number;
  enable_gpu: boolean;
  enable_input: boolean;
  enable_simplefb: boolean;
  simplefb_base?: string;
  simplefb_format?: "rgba8888" | "xrgb8888";
  is_raw_bin: boolean;
  load_addr?: string;
}

export interface SysRunData {
  exit?: string;
  insns?: number;
  total_insns?: number;
  halted?: boolean;
  waiting_for_irq?: boolean;
  serial_tx_hex?: string;
  serial_tx?: string;
  frame_seq?: number;
  frame_ready?: boolean;
  width?: number;
  height?: number;
}

export interface SysPointerEvent {
  kind: 0 | 1 | 2 | 3; // 0=rel, 1=abs, 2=btn, 3=wheel
  button: number;
  pressed: boolean;
  x: number;
  y: number;
  dx?: number;
  dy?: number;
  wheel?: number;
}

export interface SysUploadData {
  staged: "kernel" | "initrd" | "dtb" | string;
  bytes: number;
}

export interface SysRegsData {
  board: BoardId | string | null;
  exit: string;
  pc: string;
  pc_offset: number;
  icount: number;
  total_insns: number;
  halted: boolean;
  waiting_for_irq: boolean;
  priv_level: number;
  regs: Record<string, string>;
}

export interface SysSnapshotData {
  bytes: number;
  blob_ready: boolean;
  bytes_hex?: string;
}

export interface SysRestoreData {
  restored: boolean;
  bytes: number;
}

export interface CollabCursor {
  func_addr?: string;
  addr?: string;
  line?: number;
  selection_end?: string;
}

export interface CollabPeer {
  client_id: number;
  client: string;
  cursor?: CollabCursor;
}

export interface CollabConflict {
  id: string;
  seq: number;
  client: string;
  expected_rev: number;
  got_base: number;
  parked_branch?: string;
  conflict_count: number;
  message: string;
}

export interface CollabCommit {
  rev?: number;
  seq?: number;
  client?: string;
  ops_hex?: string;
  digest?: string;
  shard_path?: string;
  shard_toml?: string;
}

export interface CollabMessage {
  type?: string;
  rev?: number;
  seq?: number;
  head_seq?: number;
  client_id?: number;
  client?: string;
  action?: string;
  peer?: CollabPeer;
  peers?: CollabPeer[];
  cursor?: CollabCursor;
  expected_rev?: number;
  got_base?: number;
  parked_branch?: string;
  parked_commit?: string;
  conflict_count?: number;
  message?: string;
  code?: string;
  peer_count?: number;
  ops_hex?: string;
  digest?: string;
  shard_path?: string;
  shard_toml?: string;
  commits?: CollabCommit[];
  events?: CollabMessage[];
}

export interface CurrentTarget {
  name: string;
  addr: string;
}

export interface WasmClientLike {
  readonly version: string;
  readonly capabilities: WasmCapabilities;
  readonly isWorker: boolean;
  dispatch<T>(op: string, params?: Record<string, unknown>): Promise<T>;
  callBin<T>(op: string, params: Record<string, unknown>, bytes: Uint8Array | ArrayBuffer): Promise<T>;
  loadBinary(bytes: Uint8Array | ArrayBuffer): Promise<LoadBinaryData>;
  loadIsa(bytes: Uint8Array | ArrayBuffer): Promise<LoadIsaData>;
  probeBinary(bytes: Uint8Array | ArrayBuffer): Promise<ProbeBinaryData | null>;
  emuRunJit(params: Record<string, unknown>, useJit: boolean, hotThreshold?: number): Promise<EmuData>;
  jitReset(): Promise<void>;
  sysStartLoop(quanta: number, maxInsns: number): Promise<void>;
  sysStopLoop(): Promise<void>;
  sysFrame(): Promise<ArrayBuffer | null>;
  takeBlob(): Promise<ArrayBuffer | null>;
  worldStartLoop(
    quanta: number,
    intervalMs?: number,
    serialTarget?: { machine: string; chip: number } | null,
  ): Promise<void>;
  worldStopLoop(): Promise<void>;
  worldSetSerialTarget(target: { machine: string; chip: number } | null): Promise<void>;
  terminate(): void;
}

export interface SysFramePush {
  frame: ArrayBuffer;
  frameSeq: number;
}

export interface SysTickPush {
  running: boolean;
  halted: boolean;
  waitingForIrq: boolean;
  totalInsns: number;
  mips: number;
  width: number;
  height: number;
  frameSeq: number;
  exit: string;
}

export interface AppState {
  wasm: WasmClientLike | null;
  info: InfoData | null;
  policy: PolicyState;
  isaIndex: IsaIndexEntry[];
  kernelIndex: KernelIndexEntry[];
  sideTab: SideTab;
  viewTab: ViewTab;
  split: boolean;
  filter: string;
  isaAddrBits: number | null;
  functions: FunctionItem[];
  symbols: SymbolItem[];
  segments: SegmentItem[];
  findings: FindingItem[];
  currentTarget: CurrentTarget | null;
  activeAddr: string | null;
  activeLine: number | null;
  disasmData: DisasmData | null;
  sourceFormat: SourceFormat;
  sourceData: SourceData | null;
  irData: MidIrData | null;
  lineToAddrs: Map<number, Set<string>>;
  addrToLines: Map<string, Set<number>>;
  jitEnabled: boolean;
  ws: WebSocket | null;
  wsLastUrl: string | null;
  wsRev: number;
  wsSeq: number;
  wsAppliedRev: number;
  wsPeers: CollabPeer[];
  wsConflicts: CollabConflict[];
  wsConflictsOpen: boolean;
  wsDeferredCommits: CollabCommit[];
  wsHeartbeatId: number | null;
  dialogMode: DialogMode | null;
}

export interface DomRefs {
  dropOverlay: HTMLElement;
  versionBadge: HTMLElement;
  binFile: HTMLInputElement;
  isaFile: HTMLInputElement;
  metaFormat: HTMLElement;
  metaIsa: HTMLElement;
  metaRev: HTMLElement;
  jitBadge: HTMLElement | null;
  wsUrl: HTMLInputElement;
  wsToken: HTMLInputElement | null;
  wsToggle: HTMLButtonElement;
  wsDot: HTMLElement;
  wsPeers: HTMLElement | null;
  wsConflictsBtn: HTMLButtonElement | null;
  wsConflictsPanel: HTMLElement | null;
  wsConflictsList: HTMLElement | null;
  wsConflictsClear: HTMLButtonElement | null;
  btnNoDecompile: HTMLButtonElement | null;
  themeToggle: HTMLButtonElement;
  sideFilter: HTMLInputElement;
  sideList: HTMLElement;
  curFunc: HTMLElement;
  curAddr: HTMLElement;
  btnSplit: HTMLButtonElement;
  btnRename: HTMLButtonElement;
  btnComment: HTMLButtonElement;
  metricsBar: HTMLElement;
  codePanes: HTMLElement;
  paneDisasm: HTMLElement;
  paneSource: HTMLElement;
  paneIr: HTMLElement;
  paneEmu: HTMLElement;
  panePlayer: HTMLElement | null;
  paneWorld: HTMLElement | null;
  playerModeLocal: HTMLButtonElement | null;
  playerModeWs: HTMLButtonElement | null;
  playerLocalControls: HTMLElement | null;
  playerWsControls: HTMLElement | null;
  playerUrl: HTMLInputElement | null;
  playerToggle: HTMLButtonElement | null;
  playerMute: HTMLButtonElement | null;
  playerFullscreen: HTMLButtonElement | null;
  playerInputMode: HTMLButtonElement | null;
  playerStatus: HTMLElement | null;
  playerBody: HTMLElement | null;
  playerStage: HTMLElement | null;
  playerCanvas: HTMLCanvasElement | null;
  playerHint: HTMLElement | null;
  playerTerminalWrap: HTMLElement | null;
  playerTerminal: HTMLElement | null;
  playerTermClear: HTMLButtonElement | null;
  vmBoard: HTMLSelectElement | null;
  vmKernelSelect: HTMLSelectElement | null;
  vmKernelFile: HTMLInputElement | null;
  vmInitrdFile: HTMLInputElement | null;
  vmKernelLabel: HTMLElement | null;
  vmRam: HTMLSelectElement | null;
  vmRes: HTMLSelectElement | null;
  vmRaw: HTMLInputElement | null;
  vmBoot: HTMLButtonElement | null;
  vmPause: HTMLButtonElement | null;
  vmReset: HTMLButtonElement | null;
  disasmBody: HTMLElement;
  sourceBody: HTMLElement;
  irBody: HTMLElement;
  emuRun: HTMLButtonElement;
  emuStep: HTMLButtonElement;
  emuRev: HTMLButtonElement;
  emuRevCont: HTMLButtonElement | null;
  emuReset: HTMLButtonElement;
  emuTtd: HTMLInputElement;
  emuJit: HTMLInputElement | null;
  emuJitStats: HTMLElement | null;
  emuMax: HTMLInputElement;
  emuBp: HTMLInputElement | null;
  emuDemoSelect: HTMLSelectElement | null;
  emuHex: HTMLInputElement;
  emuScrub: HTMLInputElement;
  emuStatus: HTMLElement;
  emuRegs: HTMLElement;
  emuStdout: HTMLElement;
  gndqlInput: HTMLTextAreaElement;
  btnRunQuery: HTMLButtonElement;
  btnCweScan: HTMLButtonElement;
  btnExportSarif: HTMLButtonElement | null;
  queryResults: HTMLElement;
  statusBar: HTMLElement;
  statusMsg: HTMLElement;
  statusCounts: HTMLElement;
  editDialog: HTMLDialogElement;
  dialogTitle: HTMLElement;
  dialogAddr: HTMLElement;
  dialogInput: HTMLInputElement;
}
