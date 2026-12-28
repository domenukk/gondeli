//! Strongly-typed MCP v2 transactional mutation handlers.
//!
//! All mutations execute inside [`ProjectSession::apply_mutation`] /
//! [`ProjectSession::batch_mutate`] on `ProgramDb` tagged `ProvenanceKind::Agent`.

use serde::Serialize;

use crate::error::AgentError;
use crate::mcp_tools_args::{
    BatchMutateArgs, SetCommentArgs, SetPrototypeArgs, SetSymbolArgs, SetTypeArgs,
};
use crate::mcp_tools_dto::BatchMutateResponse;
use crate::mcp_v2_args::{BatchOpInput, MutateAction, MutateArgs};
use crate::session::{MutationOp, MutationOutcome, ProjectSession};

/// Polymorphic typed response for the composite `mutate` MCP v2 tool.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum MutateToolResponse {
    /// Single committed mutation outcome.
    Single(MutationOutcome),
    /// Atomic batch mutation outcome.
    Batch(BatchMutateResponse),
}

/// Execute `set_symbol` with strongly-typed arguments.
pub(crate) fn handle_set_symbol(
    session: &ProjectSession,
    args: SetSymbolArgs,
) -> Result<MutationOutcome, AgentError> {
    let op = MutationOp::SetSymbol {
        addr: args.addr.0,
        name: args.name,
        kind: args.kind,
        size: args.size,
    };
    session.apply_mutation(&op)
}

/// Execute `set_comment` with strongly-typed arguments.
pub(crate) fn handle_set_comment(
    session: &ProjectSession,
    args: SetCommentArgs,
) -> Result<MutationOutcome, AgentError> {
    let op = MutationOp::SetComment {
        addr: args.addr.0,
        text: args.text,
        key: args.key,
    };
    session.apply_mutation(&op)
}

/// Execute `set_type` with strongly-typed arguments.
pub(crate) fn handle_set_type(
    session: &ProjectSession,
    args: SetTypeArgs,
) -> Result<MutationOutcome, AgentError> {
    let func = args
        .func
        .and_then(|s| s.non_empty().map(str::to_string))
        .or_else(|| args.target.and_then(|s| s.non_empty().map(str::to_string)));
    let addr = args.addr.and_then(|a| a.non_empty().map(str::to_string));
    let op = MutationOp::SetType {
        ty: args.ty,
        func,
        addr,
        symbol: args.symbol,
        param_index: args.param_index,
        slot_index: args.slot_index,
    };
    session.apply_mutation(&op)
}

/// Execute `set_prototype` with strongly-typed arguments.
pub(crate) fn handle_set_prototype(
    session: &ProjectSession,
    args: SetPrototypeArgs,
) -> Result<MutationOutcome, AgentError> {
    let func = args
        .func
        .and_then(|s| s.non_empty().map(str::to_string))
        .or_else(|| args.target.and_then(|s| s.non_empty().map(str::to_string)));
    let addr = args.addr.and_then(|a| a.non_empty().map(str::to_string));
    if func.is_none() && addr.is_none() {
        return Err(AgentError::InvalidArgument(
            "set_prototype requires `func` or `addr`".to_string(),
        ));
    }
    let params = args
        .params
        .into_iter()
        .enumerate()
        .map(|(idx, item)| item.into_param_spec(idx))
        .collect();
    let op = MutationOp::SetPrototype {
        func,
        addr,
        ret: args.ret,
        params,
        variadic: args.variadic,
        calling_conv: args.calling_conv,
    };
    session.apply_mutation(&op)
}

/// Execute atomic `batch_mutate` with strongly-typed operations.
pub(crate) fn handle_batch_mutate(
    session: &ProjectSession,
    args: BatchMutateArgs,
) -> Result<BatchMutateResponse, AgentError> {
    let mut ops = Vec::with_capacity(args.ops.len());
    for (idx, item) in args.ops.into_iter().enumerate() {
        let op = convert_batch_op(item).map_err(|err| AgentError::BatchRollback {
            index: idx,
            reason: err.to_string(),
        })?;
        ops.push(op);
    }
    let outcome = session.batch_mutate(&ops)?;
    Ok(BatchMutateResponse {
        revision: outcome.revision,
        digest: outcome.digest,
        applied: outcome.applied,
        summaries: outcome.summaries,
    })
}

/// Dispatch the composite MCP v2 `mutate` tool across all [`MutationOp`] actions.
pub(crate) fn handle_mutate_v2(
    session: &ProjectSession,
    args: MutateArgs,
) -> Result<MutateToolResponse, AgentError> {
    let action = match args.action.0 {
        Some(act) => act,
        None if args.ops.is_some() => MutateAction::Batch,
        None => {
            return Err(AgentError::InvalidArgument(
                "mutate requires `action`".to_string(),
            ));
        }
    };
    match action {
        MutateAction::SetSymbol => {
            let addr = args.addr.ok_or_else(|| {
                AgentError::InvalidArgument("missing required field `addr`".to_string())
            })?;
            let name = args.name.ok_or_else(|| {
                AgentError::InvalidArgument("missing string field `name`".to_string())
            })?;
            let out = handle_set_symbol(
                session,
                SetSymbolArgs {
                    addr,
                    name,
                    kind: args.kind,
                    size: args.size,
                    budget: args.budget,
                },
            )?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::SetComment => {
            let addr = args.addr.ok_or_else(|| {
                AgentError::InvalidArgument("missing required field `addr`".to_string())
            })?;
            let text = args.text.ok_or_else(|| {
                AgentError::InvalidArgument("missing string field `text`".to_string())
            })?;
            let out = handle_set_comment(
                session,
                SetCommentArgs {
                    addr,
                    text,
                    key: args.key,
                    budget: args.budget,
                },
            )?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::SetType => {
            let ty = args.ty.ok_or_else(|| {
                AgentError::InvalidArgument("missing required field `type`".to_string())
            })?;
            let out = handle_set_type(
                session,
                SetTypeArgs {
                    ty,
                    func: args.func,
                    target: args.target,
                    addr: args.addr,
                    symbol: args.symbol,
                    param_index: args.param_index,
                    slot_index: args.slot_index,
                    budget: args.budget,
                },
            )?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::SetPrototype => {
            let ret = args.ret.ok_or_else(|| {
                AgentError::InvalidArgument("missing required field `ret`".to_string())
            })?;
            let params = args.params.ok_or_else(|| {
                AgentError::InvalidArgument("`params` must be an array".to_string())
            })?;
            let out = handle_set_prototype(
                session,
                SetPrototypeArgs {
                    func: args.func,
                    target: args.target,
                    addr: args.addr,
                    ret,
                    params,
                    variadic: args.variadic.unwrap_or(false),
                    calling_conv: args.calling_conv,
                    budget: args.budget,
                },
            )?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::Batch => {
            let ops = args
                .ops
                .ok_or_else(|| AgentError::InvalidArgument("`ops` must be an array".to_string()))?;
            let out = handle_batch_mutate(
                session,
                BatchMutateArgs {
                    ops,
                    budget: args.budget,
                },
            )?;
            Ok(MutateToolResponse::Batch(out))
        }
        MutateAction::PatchBytes => {
            let addr = args.addr.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.patch_bytes requires `addr`".to_string())
            })?;
            let bytes_hex = args.bytes_hex.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.patch_bytes requires `bytes_hex`".to_string())
            })?;
            let out = session.apply_mutation(&MutationOp::PatchBytes {
                addr: addr.0,
                bytes_hex,
            })?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::NopRange => {
            let addr = args.addr.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.nop_range requires `addr`".to_string())
            })?;
            let len = args.len.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.nop_range requires `len`".to_string())
            })?;
            let out = session.apply_mutation(&MutationOp::NopRange { addr: addr.0, len })?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::PutIndirectEdge => {
            let from = args.from.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.put_indirect_edge requires `from`".to_string())
            })?;
            let to = args.to.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.put_indirect_edge requires `to`".to_string())
            })?;
            let out = session.apply_mutation(&MutationOp::PutIndirectEdge {
                from: from.0,
                to: to.0,
            })?;
            Ok(MutateToolResponse::Single(out))
        }
        MutateAction::AddFunction => {
            let addr = args.addr.ok_or_else(|| {
                AgentError::InvalidArgument("mutate.add_function requires `addr`".to_string())
            })?;
            let out = session.apply_mutation(&MutationOp::AddFunction {
                addr: addr.0,
                name: args.name,
                size: args.size,
            })?;
            Ok(MutateToolResponse::Single(out))
        }
    }
}

fn convert_batch_op(item: BatchOpInput) -> Result<MutationOp, AgentError> {
    match item {
        BatchOpInput::SetSymbol {
            addr,
            name,
            kind,
            size,
        } => Ok(MutationOp::SetSymbol {
            addr: addr.0,
            name,
            kind,
            size,
        }),
        BatchOpInput::SetComment { addr, text, key } => Ok(MutationOp::SetComment {
            addr: addr.0,
            text,
            key,
        }),
        BatchOpInput::SetType {
            ty,
            func,
            target,
            addr,
            symbol,
            param_index,
            slot_index,
        } => Ok(MutationOp::SetType {
            ty,
            func: func
                .and_then(|s| s.non_empty().map(str::to_string))
                .or_else(|| target.and_then(|s| s.non_empty().map(str::to_string))),
            addr: addr.and_then(|a| a.non_empty().map(str::to_string)),
            symbol,
            param_index,
            slot_index,
        }),
        BatchOpInput::SetPrototype {
            func,
            target,
            addr,
            ret,
            params,
            variadic,
            calling_conv,
        } => {
            let func_sel = func
                .and_then(|s| s.non_empty().map(str::to_string))
                .or_else(|| target.and_then(|s| s.non_empty().map(str::to_string)));
            let addr_sel = addr.and_then(|a| a.non_empty().map(str::to_string));
            if func_sel.is_none() && addr_sel.is_none() {
                return Err(AgentError::InvalidArgument(
                    "set_prototype requires `func` or `addr`".to_string(),
                ));
            }
            let converted_params = params
                .into_iter()
                .enumerate()
                .map(|(idx, p)| p.into_param_spec(idx))
                .collect();
            Ok(MutationOp::SetPrototype {
                func: func_sel,
                addr: addr_sel,
                ret,
                params: converted_params,
                variadic,
                calling_conv,
            })
        }
        BatchOpInput::PatchBytes { addr, bytes_hex } => Ok(MutationOp::PatchBytes {
            addr: addr.0,
            bytes_hex,
        }),
        BatchOpInput::NopRange { addr, len } => Ok(MutationOp::NopRange { addr: addr.0, len }),
        BatchOpInput::PutIndirectEdge { from, to } => Ok(MutationOp::PutIndirectEdge {
            from: from.0,
            to: to.0,
        }),
        BatchOpInput::AddFunction { addr, name, size } => Ok(MutationOp::AddFunction {
            addr: addr.0,
            name,
            size,
        }),
    }
}
