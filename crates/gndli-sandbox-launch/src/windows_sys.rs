// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal `unsafe` Windows boundary executing a [`WindowsSandboxPlan`].
//!
//! Creates a fresh, per-launch zero-capability AppContainer profile (failing closed if the unique
//! name already exists), grants its SID access to the planned paths, creates a Job Object with the
//! planned limits, and launches the target suspended via `CreateProcessW` with
//! `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES`, `PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY`, and a
//! `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` limited to stdio. The process is assigned to the job before
//! its first instruction runs, then resumed and awaited; the DACL grants are revoked and the
//! profile is deleted on every return path. Because the SID is unique per launch, grants left
//! behind by an abnormally terminated launcher name a SID no other process ever runs under.
//!
//! DACL edits operate on a handle opened once per grant path (`FILE_FLAG_OPEN_REPARSE_POINT` when
//! symlinks are rejected), so the reparse-point check, the grant, and the revocation all apply to
//! the same file object with no path re-resolution in between. This is the ONLY Windows module
//! containing `unsafe`; it uses raw `extern "system"` declarations (no new dependencies).

use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;
use std::ffi::OsString;
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::path::Path;

use crate::cli::LaunchSpec;
use crate::error::SandboxError;
use crate::launch_env::sanitized_environment;
use crate::windows_policy::{
    DEFAULT_SYSTEM_ROOT, PathGrant, SYSTEM_ROOT_ENV_KEY, WINDOWS_FORWARDED_ENV_KEYS,
    WindowsSandboxPlan, build_windows_plan, to_wide_nul, windows_safe_path,
};

type Bool = i32;
type Psid = *mut c_void;
type Pacl = *mut c_void;
type Hresult = i32;

/// `JobObjectExtendedLimitInformation` information class.
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
/// `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`.
const PROC_THREAD_ATTRIBUTE_HANDLE_LIST: usize = 0x0002_0002;
/// `PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY`.
const PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY: usize = 0x0002_0007;
/// `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES`.
const PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES: usize = 0x0002_0009;
/// Number of process/thread attributes reserved in the attribute list.
const ATTRIBUTE_COUNT: u32 = 3;
/// `CREATE_SUSPENDED` process creation flag.
const CREATE_SUSPENDED: u32 = 0x0000_0004;
/// `CREATE_UNICODE_ENVIRONMENT` process creation flag.
const CREATE_UNICODE_ENVIRONMENT: u32 = 0x0000_0400;
/// `EXTENDED_STARTUPINFO_PRESENT` process creation flag.
const EXTENDED_STARTUPINFO_PRESENT: u32 = 0x0008_0000;
/// `STARTF_USESTDHANDLES` startup flag.
const STARTF_USESTDHANDLES: u32 = 0x0000_0100;
/// `HANDLE_FLAG_INHERIT`.
const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;
/// `STD_INPUT_HANDLE` (`(DWORD)-10`).
const STD_INPUT_HANDLE: u32 = 0xFFFF_FFF6;
/// `STD_OUTPUT_HANDLE` (`(DWORD)-11`).
const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5;
/// `STD_ERROR_HANDLE` (`(DWORD)-12`).
const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4;
/// `INVALID_HANDLE_VALUE` (`(HANDLE)-1`).
const INVALID_HANDLE_VALUE: isize = -1;
/// `INFINITE` wait timeout.
const INFINITE: u32 = 0xFFFF_FFFF;
/// `WAIT_OBJECT_0`.
const WAIT_OBJECT_0: u32 = 0;
/// `ResumeThread` failure sentinel (`(DWORD)-1`).
const RESUME_THREAD_FAILED: u32 = u32::MAX;
/// Exit code used when terminating a child that could not be fully confined.
const CONFINEMENT_FAILURE_EXIT_CODE: u32 = 1;
/// `SE_FILE_OBJECT`.
const SE_FILE_OBJECT: i32 = 1;
/// `DACL_SECURITY_INFORMATION`.
const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
/// `GRANT_ACCESS` ACL access mode.
const GRANT_ACCESS: i32 = 1;
/// `REVOKE_ACCESS` ACL access mode.
const REVOKE_ACCESS: i32 = 4;
/// `NO_MULTIPLE_TRUSTEE`.
const NO_MULTIPLE_TRUSTEE: i32 = 0;
/// `TRUSTEE_IS_SID`.
const TRUSTEE_IS_SID: i32 = 0;
/// `TRUSTEE_IS_WELL_KNOWN_GROUP`.
const TRUSTEE_IS_WELL_KNOWN_GROUP: i32 = 5;
/// `SUB_CONTAINERS_AND_OBJECTS_INHERIT` ACE inheritance.
const SUB_CONTAINERS_AND_OBJECTS_INHERIT: u32 = 0x0000_0003;
/// `NO_INHERITANCE` ACE inheritance.
const NO_INHERITANCE: u32 = 0;
/// Number of `EXPLICIT_ACCESS_W` entries passed per DACL edit.
const SINGLE_EXPLICIT_ENTRY: u32 = 1;
/// `ERROR_SUCCESS`.
const ERROR_SUCCESS: u32 = 0;
/// `S_OK`.
const S_OK: Hresult = 0;
/// `HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)`.
const HRESULT_ALREADY_EXISTS: Hresult = i32::from_ne_bytes(0x8007_00B7_u32.to_ne_bytes());
/// `READ_CONTROL` standard access right (read the security descriptor).
const READ_CONTROL: u32 = 0x0002_0000;
/// `WRITE_DAC` standard access right (modify the DACL).
const WRITE_DAC: u32 = 0x0004_0000;
/// `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE` (never block the child or others).
const FILE_SHARE_ALL: u32 = 0x0000_0007;
/// `OPEN_EXISTING` creation disposition.
const OPEN_EXISTING: u32 = 3;
/// `FILE_FLAG_BACKUP_SEMANTICS` (required to open directory handles).
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
/// `FILE_FLAG_OPEN_REPARSE_POINT` (open a symlink/junction itself instead of its target).
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
/// `FILE_ATTRIBUTE_DIRECTORY`.
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
/// `FILE_ATTRIBUTE_REPARSE_POINT`.
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

/// Win32 `STARTUPINFOW`.
#[repr(C)]
struct StartupInfoW {
    cb: u32,
    reserved: *mut u16,
    desktop: *mut u16,
    title: *mut u16,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    reserved2_len: u16,
    reserved2: *mut u8,
    std_input: RawHandle,
    std_output: RawHandle,
    std_error: RawHandle,
}

/// Win32 `STARTUPINFOEXW`.
#[repr(C)]
struct StartupInfoExW {
    startup_info: StartupInfoW,
    attribute_list: *mut c_void,
}

/// Win32 `PROCESS_INFORMATION`.
#[repr(C)]
struct ProcessInformation {
    process: RawHandle,
    thread: RawHandle,
    process_id: u32,
    thread_id: u32,
}

/// Win32 `JOBOBJECT_BASIC_LIMIT_INFORMATION`.
#[repr(C)]
struct JobBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

/// Win32 `IO_COUNTERS`.
#[repr(C)]
struct IoCounters {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

/// Win32 `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
#[repr(C)]
struct JobExtendedLimitInformation {
    basic: JobBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

/// Win32 `SECURITY_CAPABILITIES` (zero capabilities: no network, no library access).
#[repr(C)]
struct SecurityCapabilities {
    app_container_sid: Psid,
    capabilities: *mut c_void,
    capability_count: u32,
    reserved: u32,
}

/// Win32 `FILETIME`.
#[repr(C)]
struct FileTime {
    low: u32,
    high: u32,
}

/// Win32 `BY_HANDLE_FILE_INFORMATION`.
#[repr(C)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

/// Win32 `TRUSTEE_W`.
#[repr(C)]
struct TrusteeW {
    multiple_trustee: *mut TrusteeW,
    multiple_trustee_operation: i32,
    trustee_form: i32,
    trustee_type: i32,
    name: *mut u16,
}

/// Win32 `EXPLICIT_ACCESS_W`.
#[repr(C)]
struct ExplicitAccessW {
    access_permissions: u32,
    access_mode: i32,
    inheritance: u32,
    trustee: TrusteeW,
}

// SAFETY: Prototypes match the documented Win32 `kernel32.dll` exports (`processthreadsapi.h`,
// `jobapi2.h`, `handleapi.h`, `processenv.h`, `winbase.h`); all pointer arguments reference
// caller-owned memory that outlives each call.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> RawHandle;
    fn SetInformationJobObject(job: RawHandle, class: i32, info: *const c_void, len: u32) -> Bool;
    fn AssignProcessToJobObject(job: RawHandle, process: RawHandle) -> Bool;
    fn InitializeProcThreadAttributeList(
        list: *mut c_void,
        count: u32,
        flags: u32,
        size: *mut usize,
    ) -> Bool;
    fn UpdateProcThreadAttribute(
        list: *mut c_void,
        flags: u32,
        attribute: usize,
        value: *const c_void,
        size: usize,
        previous: *mut c_void,
        return_size: *mut usize,
    ) -> Bool;
    fn DeleteProcThreadAttributeList(list: *mut c_void);
    fn CreateProcessW(
        application: *const u16,
        command_line: *mut u16,
        process_attributes: *const c_void,
        thread_attributes: *const c_void,
        inherit_handles: Bool,
        creation_flags: u32,
        environment: *const c_void,
        current_dir: *const u16,
        startup_info: *const StartupInfoW,
        process_info: *mut ProcessInformation,
    ) -> Bool;
    fn ResumeThread(thread: RawHandle) -> u32;
    fn WaitForSingleObject(handle: RawHandle, millis: u32) -> u32;
    fn GetExitCodeProcess(process: RawHandle, exit_code: *mut u32) -> Bool;
    fn TerminateProcess(process: RawHandle, exit_code: u32) -> Bool;
    fn GetStdHandle(which: u32) -> RawHandle;
    fn SetHandleInformation(handle: RawHandle, mask: u32, flags: u32) -> Bool;
    fn LocalFree(mem: *mut c_void) -> *mut c_void;
    fn CreateFileW(
        name: *const u16,
        access: u32,
        share_mode: u32,
        security_attributes: *const c_void,
        creation_disposition: u32,
        flags_and_attributes: u32,
        template_file: RawHandle,
    ) -> RawHandle;
    fn GetFileInformationByHandle(file: RawHandle, info: *mut ByHandleFileInformation) -> Bool;
}

// SAFETY: Prototypes match the documented `userenv.dll` exports (`userenv.h`).
#[link(name = "userenv")]
unsafe extern "system" {
    fn CreateAppContainerProfile(
        name: *const u16,
        display_name: *const u16,
        description: *const u16,
        capabilities: *const c_void,
        capability_count: u32,
        sid: *mut Psid,
    ) -> Hresult;
    fn DeleteAppContainerProfile(name: *const u16) -> Hresult;
}

// SAFETY: Prototypes match the documented `advapi32.dll` exports (`securitybaseapi.h`,
// `aclapi.h`).
#[link(name = "advapi32")]
unsafe extern "system" {
    fn FreeSid(sid: Psid) -> *mut c_void;
    fn GetSecurityInfo(
        handle: RawHandle,
        object_type: i32,
        info: u32,
        owner: *mut Psid,
        group: *mut Psid,
        dacl: *mut Pacl,
        sacl: *mut Pacl,
        descriptor: *mut *mut c_void,
    ) -> u32;
    fn SetEntriesInAclW(
        count: u32,
        entries: *const ExplicitAccessW,
        old_acl: Pacl,
        new_acl: *mut Pacl,
    ) -> u32;
    fn SetSecurityInfo(
        handle: RawHandle,
        object_type: i32,
        info: u32,
        owner: Psid,
        group: Psid,
        dacl: Pacl,
        sacl: Pacl,
    ) -> u32;
}

fn platform_err(mechanism: &'static str, source: io::Error) -> SandboxError {
    SandboxError::PlatformSandbox { mechanism, source }
}

fn last_err(mechanism: &'static str) -> SandboxError {
    platform_err(mechanism, io::Error::last_os_error())
}

fn win32_err(mechanism: &'static str, code: u32) -> SandboxError {
    platform_err(
        mechanism,
        io::Error::from_raw_os_error(i32::from_ne_bytes(code.to_ne_bytes())),
    )
}

/// Per-launch AppContainer profile: its SID is released with `FreeSid` and the profile itself
/// is deleted with `DeleteAppContainerProfile` when dropped.
struct AppContainerProfile {
    sid: Psid,
    name: Vec<u16>,
}

impl AppContainerProfile {
    /// Create the uniquely named profile, failing closed if it already exists (a reused name
    /// would share its SID, and therefore any stale DACL grants, with another launch).
    fn create(name: &[u16]) -> Result<Self, SandboxError> {
        let mut sid: Psid = ptr::null_mut();
        // SAFETY: `name` is NUL-terminated UTF-16 that outlives the call; the display name and
        // description reuse it; zero capabilities are passed; `&mut sid` receives a new SID.
        let hr = unsafe {
            CreateAppContainerProfile(
                name.as_ptr(),
                name.as_ptr(),
                name.as_ptr(),
                ptr::null(),
                0,
                &mut sid,
            )
        };
        if hr == HRESULT_ALREADY_EXISTS {
            return Err(platform_err(
                "CreateAppContainerProfile",
                io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "per-launch AppContainer profile name already exists",
                ),
            ));
        }
        if hr != S_OK {
            return Err(platform_err(
                "CreateAppContainerProfile",
                io::Error::other(format!("HRESULT {hr:#010x}")),
            ));
        }
        let profile = Self {
            sid,
            name: name.to_vec(),
        };
        if profile.sid.is_null() {
            return Err(platform_err(
                "CreateAppContainerProfile",
                io::Error::other("null AppContainer SID"),
            ));
        }
        Ok(profile)
    }
}

impl Drop for AppContainerProfile {
    fn drop(&mut self) {
        if !self.sid.is_null() {
            // SAFETY: `self.sid` was returned by `CreateAppContainerProfile` and is freed
            // exactly once here.
            let _previous = unsafe { FreeSid(self.sid) };
        }
        // Best-effort: a failed deletion cannot be surfaced from `Drop`; the unique name keeps a
        // leftover profile from ever being reused by another launch.
        // SAFETY: `self.name` is the NUL-terminated UTF-16 name this profile was created with.
        let _hr = unsafe { DeleteAppContainerProfile(self.name.as_ptr()) };
    }
}

/// Apply (`GRANT_ACCESS`) or remove (`REVOKE_ACCESS`) an ACE for `sid` on the open `file`.
fn edit_dacl(
    file: &OwnedHandle,
    sid: Psid,
    access_mode: i32,
    access_mask: u32,
    inheritance: u32,
) -> Result<(), SandboxError> {
    let mut old_dacl: Pacl = ptr::null_mut();
    let mut descriptor: *mut c_void = ptr::null_mut();
    // SAFETY: `file` is a live handle opened with `READ_CONTROL`; out-pointers reference live
    // locals; the returned security descriptor is released with `LocalFree` below.
    let status = unsafe {
        GetSecurityInfo(
            file.as_raw_handle(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut old_dacl,
            ptr::null_mut(),
            &mut descriptor,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(win32_err("GetSecurityInfo", status));
    }
    let entry = ExplicitAccessW {
        access_permissions: access_mask,
        access_mode,
        inheritance,
        trustee: TrusteeW {
            multiple_trustee: ptr::null_mut(),
            multiple_trustee_operation: NO_MULTIPLE_TRUSTEE,
            trustee_form: TRUSTEE_IS_SID,
            trustee_type: TRUSTEE_IS_WELL_KNOWN_GROUP,
            name: sid.cast::<u16>(),
        },
    };
    let mut new_dacl: Pacl = ptr::null_mut();
    // SAFETY: `entry` is a valid `EXPLICIT_ACCESS_W` whose trustee SID outlives the call,
    // `old_dacl` points into `descriptor` (still allocated), and `&mut new_dacl` receives a
    // `LocalAlloc`ed ACL released below.
    let status =
        unsafe { SetEntriesInAclW(SINGLE_EXPLICIT_ENTRY, &entry, old_dacl, &mut new_dacl) };
    let result = if status == ERROR_SUCCESS {
        // SAFETY: `file` is a live handle opened with `WRITE_DAC` and `new_dacl` is a valid ACL.
        let set = unsafe {
            SetSecurityInfo(
                file.as_raw_handle(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                ptr::null_mut(),
                ptr::null_mut(),
                new_dacl,
                ptr::null_mut(),
            )
        };
        if set == ERROR_SUCCESS {
            Ok(())
        } else {
            Err(win32_err("SetSecurityInfo", set))
        }
    } else {
        Err(win32_err("SetEntriesInAclW", status))
    };
    // SAFETY: Both pointers were allocated by the APIs above with `LocalAlloc` (or are null).
    unsafe {
        LocalFree(new_dacl);
        LocalFree(descriptor);
    }
    result
}

/// DACL grant that is revoked (through the same handle) when dropped.
struct GrantGuard<'profile> {
    file: OwnedHandle,
    profile: &'profile AppContainerProfile,
}

impl Drop for GrantGuard<'_> {
    fn drop(&mut self) {
        // Best-effort cleanup: a failed revocation cannot be surfaced from `Drop`. A leftover ACE
        // names this launch's unique AppContainer SID, which no other process ever runs under.
        let _revoked = edit_dacl(
            &self.file,
            self.profile.sid,
            REVOKE_ACCESS,
            0,
            NO_INHERITANCE,
        );
    }
}

/// Open `path` once for DACL editing, rejecting reparse points (symlinks, junctions) on the
/// opened object itself when `reject_symlinks` is set (no check-then-use race).
fn open_grant_target(path: &str, reject_symlinks: bool) -> Result<GrantTarget, SandboxError> {
    let wide = to_wide_nul(path);
    let flags = if reject_symlinks {
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
    } else {
        FILE_FLAG_BACKUP_SEMANTICS
    };
    // SAFETY: `wide` is NUL-terminated UTF-16 that outlives the call; null security attributes
    // and template handle are permitted; the result is checked against `INVALID_HANDLE_VALUE`.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            READ_CONTROL | WRITE_DAC,
            FILE_SHARE_ALL,
            ptr::null(),
            OPEN_EXISTING,
            flags,
            ptr::null_mut(),
        )
    };
    if raw.is_null() || raw as isize == INVALID_HANDLE_VALUE {
        return Err(SandboxError::PathOpen {
            path: Path::new(path).to_path_buf(),
            source: io::Error::last_os_error(),
        });
    }
    // SAFETY: `CreateFileW` succeeded, returning a fresh uniquely owned handle.
    let file = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut info = ByHandleFileInformation {
        file_attributes: 0,
        creation_time: FileTime { low: 0, high: 0 },
        last_access_time: FileTime { low: 0, high: 0 },
        last_write_time: FileTime { low: 0, high: 0 },
        volume_serial_number: 0,
        file_size_high: 0,
        file_size_low: 0,
        number_of_links: 0,
        file_index_high: 0,
        file_index_low: 0,
    };
    // SAFETY: `file` is live and `&mut info` is writable `BY_HANDLE_FILE_INFORMATION` storage.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(last_err("GetFileInformationByHandle"));
    }
    if reject_symlinks && info.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(SandboxError::SymlinkRejected {
            path: Path::new(path).to_path_buf(),
        });
    }
    Ok(GrantTarget {
        file,
        is_dir: info.file_attributes & FILE_ATTRIBUTE_DIRECTORY != 0,
    })
}

/// Handle opened by [`open_grant_target`] plus its directory flag.
struct GrantTarget {
    file: OwnedHandle,
    is_dir: bool,
}

fn apply_grant<'profile>(
    grant: &PathGrant,
    profile: &'profile AppContainerProfile,
    reject_symlinks: bool,
) -> Result<GrantGuard<'profile>, SandboxError> {
    let target = open_grant_target(&grant.path, reject_symlinks)?;
    let inheritance = if target.is_dir {
        SUB_CONTAINERS_AND_OBJECTS_INHERIT
    } else {
        NO_INHERITANCE
    };
    edit_dacl(
        &target.file,
        profile.sid,
        GRANT_ACCESS,
        grant.access_mask,
        inheritance,
    )?;
    Ok(GrantGuard {
        file: target.file,
        profile,
    })
}

fn create_job(plan: &WindowsSandboxPlan) -> Result<OwnedHandle, SandboxError> {
    // SAFETY: Null security attributes and a null name create an anonymous job object.
    let raw = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
    if raw.is_null() {
        return Err(last_err("CreateJobObjectW"));
    }
    // SAFETY: `raw` is a freshly created, uniquely owned job handle.
    let job = unsafe { OwnedHandle::from_raw_handle(raw) };
    let info = JobExtendedLimitInformation {
        basic: JobBasicLimitInformation {
            per_process_user_time_limit: plan.per_process_user_time_limit,
            per_job_user_time_limit: 0,
            limit_flags: plan.job_limit_flags,
            minimum_working_set_size: 0,
            maximum_working_set_size: 0,
            active_process_limit: plan.active_process_limit,
            affinity: 0,
            priority_class: 0,
            scheduling_class: 0,
        },
        io_info: IoCounters {
            read_operation_count: 0,
            write_operation_count: 0,
            other_operation_count: 0,
            read_transfer_count: 0,
            write_transfer_count: 0,
            other_transfer_count: 0,
        },
        process_memory_limit: plan.process_memory_limit,
        job_memory_limit: 0,
        peak_process_memory_used: 0,
        peak_job_memory_used: 0,
    };
    let len = u32::try_from(size_of::<JobExtendedLimitInformation>())
        .map_err(|err| platform_err("SetInformationJobObject", io::Error::other(err)))?;
    let info_ptr: *const JobExtendedLimitInformation = &info;
    // SAFETY: `job` is a live job handle and `info_ptr` references `len` readable bytes.
    let ok = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            info_ptr.cast(),
            len,
        )
    };
    if ok == 0 {
        return Err(last_err("SetInformationJobObject"));
    }
    Ok(job)
}

/// Pointer-aligned `PROC_THREAD_ATTRIBUTE_LIST` storage, deleted on drop.
struct AttributeList {
    storage: Vec<usize>,
}

impl AttributeList {
    fn new(count: u32) -> Result<Self, SandboxError> {
        let mut size = 0usize;
        // SAFETY: Querying the required size with a null list is the documented usage; the call
        // fails with `ERROR_INSUFFICIENT_BUFFER` while writing the size to `&mut size`.
        let _probe =
            unsafe { InitializeProcThreadAttributeList(ptr::null_mut(), count, 0, &mut size) };
        if size == 0 {
            return Err(last_err("InitializeProcThreadAttributeList"));
        }
        let mut storage = vec![0usize; size.div_ceil(size_of::<usize>())];
        // SAFETY: `storage` provides at least `size` writable, pointer-aligned bytes.
        let ok = unsafe {
            InitializeProcThreadAttributeList(storage.as_mut_ptr().cast(), count, 0, &mut size)
        };
        if ok == 0 {
            return Err(last_err("InitializeProcThreadAttributeList"));
        }
        Ok(Self { storage })
    }

    fn as_ptr(&mut self) -> *mut c_void {
        self.storage.as_mut_ptr().cast()
    }

    /// Add `value` under `attribute`; `value` must outlive `CreateProcessW`.
    fn update<T>(
        &mut self,
        attribute: usize,
        value: *const T,
        size: usize,
    ) -> Result<(), SandboxError> {
        // SAFETY: The list was initialized by `new`; `value` points to `size` readable bytes that
        // the caller keeps alive until after `CreateProcessW`.
        let ok = unsafe {
            UpdateProcThreadAttribute(
                self.as_ptr(),
                0,
                attribute,
                value.cast(),
                size,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if ok == 0 {
            return Err(last_err("UpdateProcThreadAttribute"));
        }
        Ok(())
    }
}

impl Drop for AttributeList {
    fn drop(&mut self) {
        // SAFETY: The list was successfully initialized in `new` and is deleted exactly once.
        unsafe { DeleteProcThreadAttributeList(self.as_ptr()) };
    }
}

/// Collect distinct, valid stdio handles and mark them inheritable.
fn inheritable_stdio() -> Result<Vec<RawHandle>, SandboxError> {
    let mut handles: Vec<RawHandle> = Vec::new();
    for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
        // SAFETY: `GetStdHandle` takes a constant selector and returns a borrowed handle.
        let handle = unsafe { GetStdHandle(which) };
        if handle.is_null() || handle as isize == INVALID_HANDLE_VALUE || handles.contains(&handle)
        {
            continue;
        }
        // SAFETY: `handle` is a live standard handle owned by this process.
        let ok = unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) };
        if ok == 0 {
            return Err(last_err("SetHandleInformation"));
        }
        handles.push(handle);
    }
    Ok(handles)
}

fn std_handle_or_null(which: u32) -> RawHandle {
    // SAFETY: `GetStdHandle` takes a constant selector and returns a borrowed handle.
    let handle = unsafe { GetStdHandle(which) };
    if handle as isize == INVALID_HANDLE_VALUE {
        ptr::null_mut()
    } else {
        handle
    }
}

fn terminate(process: &OwnedHandle) {
    // SAFETY: `process` is a live process handle with `PROCESS_TERMINATE` access (we created it).
    let _terminated =
        unsafe { TerminateProcess(process.as_raw_handle(), CONFINEMENT_FAILURE_EXIT_CODE) };
}

/// Launch the plan and wait for the child, returning its exit code.
fn run_plan(plan: &WindowsSandboxPlan, reject_symlinks: bool) -> Result<u32, SandboxError> {
    let profile = AppContainerProfile::create(&plan.app_container_name)?;
    let mut grants = Vec::with_capacity(plan.grants.len());
    for grant in &plan.grants {
        grants.push(apply_grant(grant, &profile, reject_symlinks)?);
    }
    let job = create_job(plan)?;
    let handles = inheritable_stdio()?;

    let mut attrs = AttributeList::new(ATTRIBUTE_COUNT)?;
    let mitigation: u64 = plan.mitigation_policy;
    attrs.update(
        PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY,
        &mitigation,
        size_of::<u64>(),
    )?;
    let caps = SecurityCapabilities {
        app_container_sid: profile.sid,
        capabilities: ptr::null_mut(),
        capability_count: 0,
        reserved: 0,
    };
    attrs.update(
        PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
        &caps,
        size_of::<SecurityCapabilities>(),
    )?;
    if !handles.is_empty() {
        attrs.update(
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            handles.as_ptr(),
            handles.len() * size_of::<RawHandle>(),
        )?;
    }

    let startup = StartupInfoExW {
        startup_info: StartupInfoW {
            cb: u32::try_from(size_of::<StartupInfoExW>())
                .map_err(|err| platform_err("CreateProcessW", io::Error::other(err)))?,
            reserved: ptr::null_mut(),
            desktop: ptr::null_mut(),
            title: ptr::null_mut(),
            x: 0,
            y: 0,
            x_size: 0,
            y_size: 0,
            x_count_chars: 0,
            y_count_chars: 0,
            fill_attribute: 0,
            flags: STARTF_USESTDHANDLES,
            show_window: 0,
            reserved2_len: 0,
            reserved2: ptr::null_mut(),
            std_input: std_handle_or_null(STD_INPUT_HANDLE),
            std_output: std_handle_or_null(STD_OUTPUT_HANDLE),
            std_error: std_handle_or_null(STD_ERROR_HANDLE),
        },
        attribute_list: attrs.as_ptr(),
    };
    let mut command_line = plan.command_line.clone();
    let cwd_ptr = plan
        .current_dir
        .as_ref()
        .map_or(ptr::null(), |d| d.as_ptr());
    let mut info = ProcessInformation {
        process: ptr::null_mut(),
        thread: ptr::null_mut(),
        process_id: 0,
        thread_id: 0,
    };
    let inherit: Bool = Bool::from(!handles.is_empty());
    // SAFETY: All string buffers are NUL-terminated UTF-16 that outlive the call
    // (`command_line` is a mutable copy as required), the environment block is double-NUL
    // terminated UTF-16 (`CREATE_UNICODE_ENVIRONMENT`), `startup` is a fully initialized
    // `STARTUPINFOEXW` whose attribute list and referenced values (`mitigation`, `caps`,
    // `handles`) are alive, and `&mut info` receives the new process/thread handles.
    let ok = unsafe {
        CreateProcessW(
            plan.application.as_ptr(),
            command_line.as_mut_ptr(),
            ptr::null(),
            ptr::null(),
            inherit,
            CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            plan.environment_block.as_ptr().cast(),
            cwd_ptr,
            &startup.startup_info,
            &mut info,
        )
    };
    if ok == 0 {
        return Err(last_err("CreateProcessW"));
    }
    // SAFETY: `CreateProcessW` succeeded, returning fresh uniquely owned handles.
    let process = unsafe { OwnedHandle::from_raw_handle(info.process) };
    // SAFETY: As above, for the primary thread handle.
    let thread = unsafe { OwnedHandle::from_raw_handle(info.thread) };

    // SAFETY: `job` and `process` are live handles owned by this function.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle(), process.as_raw_handle()) } == 0 {
        let err = last_err("AssignProcessToJobObject");
        terminate(&process);
        return Err(err);
    }
    // SAFETY: `thread` is the live, suspended primary thread of `process`.
    if unsafe { ResumeThread(thread.as_raw_handle()) } == RESUME_THREAD_FAILED {
        let err = last_err("ResumeThread");
        terminate(&process);
        return Err(err);
    }
    drop(thread);
    // SAFETY: `process` is a live process handle with `SYNCHRONIZE` access.
    if unsafe { WaitForSingleObject(process.as_raw_handle(), INFINITE) } != WAIT_OBJECT_0 {
        let err = last_err("WaitForSingleObject");
        terminate(&process);
        return Err(err);
    }
    let mut exit_code = 0u32;
    // SAFETY: `process` is live and `&mut exit_code` is valid writable storage.
    if unsafe { GetExitCodeProcess(process.as_raw_handle(), &mut exit_code) } == 0 {
        return Err(last_err("GetExitCodeProcess"));
    }
    drop(grants);
    Ok(exit_code)
}

/// Run `spec` inside the AppContainer/Job sandbox and exit with the child's exit code.
///
/// Only returns on failure (mirroring `execve` semantics on Unix).
pub(crate) fn exec_windows(spec: &LaunchSpec) -> SandboxError {
    let system_root = std::env::var(SYSTEM_ROOT_ENV_KEY)
        .unwrap_or_else(|_missing| DEFAULT_SYSTEM_ROOT.to_string());
    let env = sanitized_environment(
        &windows_safe_path(&system_root),
        WINDOWS_FORWARDED_ENV_KEYS,
        &spec.env,
        |key: &str| -> Option<OsString> { std::env::var_os(key) },
    );
    let plan = match build_windows_plan(spec, &env) {
        Ok(plan) => plan,
        Err(err) => return err,
    };
    match run_plan(&plan, spec.policy.reject_symlinks) {
        Ok(code) => std::process::exit(i32::from_ne_bytes(code.to_ne_bytes())),
        Err(err) => err,
    }
}
