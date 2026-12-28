//! Unit tests for [`super::AllocWireConfig`] validation (stack redzone fail-closed policy).

use super::{AllocHookRouter, AllocWireConfig, DEFAULT_STACK_REDZONE, STACK_REDZONE_DISABLED};

#[test]
fn default_config_disables_stack_redzone_and_validates() {
    let cfg = AllocWireConfig::default();
    assert_eq!(cfg.stack_redzone, STACK_REDZONE_DISABLED);
    assert_eq!(cfg.validate(), Ok(()));
    assert!(AllocHookRouter::new(cfg).is_ok());
}

#[test]
fn nonzero_stack_redzone_fails_closed_in_validate_and_router() {
    let cfg = AllocWireConfig {
        stack_redzone: DEFAULT_STACK_REDZONE,
        ..AllocWireConfig::default()
    };
    let err = cfg
        .validate()
        .expect_err("non-zero stack_redzone must be rejected");
    assert!(err.contains("unsupported stack_redzone"), "{err}");
    assert!(err.contains("push_frame"), "{err}");
    let router_err = AllocHookRouter::new(cfg).expect_err("router must refuse the config");
    assert_eq!(router_err, err);
}

#[test]
fn explicit_push_frame_still_available_with_disabled_config() {
    let router = AllocHookRouter::new(AllocWireConfig::default()).expect("router");
    assert_eq!(router.stack_redzones().depth(), 0);
    assert_eq!(router.stack_redzones().top_frame(), None);
}
