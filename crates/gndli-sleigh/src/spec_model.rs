//! Versioned, clean-room `SpecModel` data structure and deterministic `.slaspec` renderer.
//!
//! Enables custom and agent-synthesized ISAs to be modeled purely as data and
//! rendered into valid SLEIGH `.slaspec` text without hardcoding opcodes in Rust.

use std::fmt::Write;

use gndli_core::{AddressSpaceKind, Endianness};
use serde::{Deserialize, Serialize};

/// Declarative, data-only ISA specification that renders to SLEIGH `.slaspec`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecModel {
    /// Human-readable ISA name (emitted in a header comment).
    pub name: String,
    /// Specification version (monotonic).
    pub version: u32,
    /// Default byte order (`define endian=...`).
    pub endian: Endianness,
    /// Instruction fetch alignment in bytes (`define alignment=...`).
    pub alignment: u8,
    /// Address spaces (`define space ...`).
    pub spaces: Vec<SpecSpace>,
    /// Register bank groups (`define register offset=... size=... [ ... ]`).
    pub register_groups: Vec<SpecRegisterGroup>,
    /// Optional context register field declarations (`define context ...`).
    pub context: Option<SpecContext>,
    /// Instruction token definitions (`define token ...`).
    pub tokens: Vec<SpecToken>,
    /// `attach variables` bindings.
    pub attach_variables: Vec<SpecAttachVariables>,
    /// `attach values` bindings.
    pub attach_values: Vec<SpecAttachValues>,
    /// `attach names` bindings.
    pub attach_names: Vec<SpecAttachNames>,
    /// `define pcodeop` declarations.
    pub user_ops: Vec<String>,
    /// Constructor definitions (`<table?>:<display> is <pattern> [ <actions> ] { <body> }`).
    pub constructors: Vec<SpecConstructor>,
    /// Optional verbatim trailing SLEIGH statements.
    pub extra_lines: Vec<String>,
}

/// Address space entry in a [`SpecModel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecSpace {
    /// Space name (e.g. `ram`, `register`, `csreg`).
    pub name: String,
    /// Space kind (only `Ram`, `Register`, and `Other`->`rom_space` are emitted).
    pub kind: AddressSpaceKind,
    /// Address width in bytes.
    pub size: u8,
    /// Addressable unit size in bytes (omitted when `1`).
    pub wordsize: u32,
    /// Marks this space as `default`.
    pub is_default: bool,
}

/// Contiguous register declaration block in a [`SpecModel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecRegisterGroup {
    /// Starting byte offset in `register` space.
    pub offset: u64,
    /// Size of each register in bytes.
    pub size: u32,
    /// Register names (use `"_"` for padding slots).
    pub names: Vec<String>,
}

/// Context register partition in a [`SpecModel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecContext {
    /// Backing register name (e.g. `contextreg`).
    pub register: String,
    /// Named bitfields.
    pub fields: Vec<SpecContextField>,
}

/// One context field inside [`SpecContext`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecContextField {
    /// Field name.
    pub name: String,
    /// Inclusive lowest bit index.
    pub low_bit: u8,
    /// Inclusive highest bit index.
    pub high_bit: u8,
    /// Whether the field is signed.
    pub signed: bool,
    /// Whether the field carries the `noflow` attribute.
    pub noflow: bool,
}

/// Instruction token definition in a [`SpecModel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecToken {
    /// Token name.
    pub name: String,
    /// Token width in bits.
    pub bits: u16,
    /// Optional explicit endianness override.
    pub endian: Option<Endianness>,
    /// Named token fields.
    pub fields: Vec<SpecTokenField>,
}

/// One bitfield inside [`SpecToken`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecTokenField {
    /// Field name.
    pub name: String,
    /// Inclusive lowest bit index.
    pub low_bit: u16,
    /// Inclusive highest bit index.
    pub high_bit: u16,
    /// Whether the field is signed.
    pub signed: bool,
    /// Whether the field renders in hexadecimal.
    pub hex: bool,
}

/// `attach variables [fields] [registers];` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecAttachVariables {
    /// Field names.
    pub fields: Vec<String>,
    /// Attached register names (or `"_"`).
    pub registers: Vec<String>,
}

/// `attach values [fields] [values];` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecAttachValues {
    /// Field names.
    pub fields: Vec<String>,
    /// Attached signed integer values (`None` emits `"_"`).
    pub values: Vec<Option<i64>>,
}

/// `attach names [fields] [names];` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecAttachNames {
    /// Field names.
    pub fields: Vec<String>,
    /// Attached string names (`None` emits `"_"`).
    pub names: Vec<Option<String>>,
}

/// One SLEIGH constructor inside a [`SpecModel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecConstructor {
    /// Sub-table name (`None` or empty for the root `instruction` table).
    pub table: Option<String>,
    /// Display template (the part between `:` and `is`).
    pub display: String,
    /// Bit/context pattern expression (after `is`).
    pub pattern: String,
    /// Optional disassembly action block (inside `[ ... ]`).
    pub actions: Option<String>,
    /// P-Code semantic body (inside `{ ... }`).
    pub body: String,
}

impl SpecModel {
    /// Renders this model into deterministic SLEIGH `.slaspec` source text.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let endian = match self.endian {
            Endianness::Little => "little",
            Endianness::Big => "big",
        };
        push_fmt(
            &mut out,
            format_args!(
                "# Generated from SpecModel `{}` v{}\n",
                self.name, self.version
            ),
        );
        push_fmt(&mut out, format_args!("define endian={endian};\n"));
        if self.alignment > 0 {
            push_fmt(
                &mut out,
                format_args!("define alignment={};\n", self.alignment),
            );
        }
        out.push('\n');

        for space in &self.spaces {
            let kind = match space.kind {
                AddressSpaceKind::Register => "register_space",
                AddressSpaceKind::Other => "rom_space",
                _ => "ram_space",
            };
            push_fmt(
                &mut out,
                format_args!(
                    "define space {} type={kind} size={}",
                    space.name, space.size
                ),
            );
            if space.wordsize > 1 {
                push_fmt(&mut out, format_args!(" wordsize={}", space.wordsize));
            }
            if space.is_default {
                out.push_str(" default");
            }
            out.push_str(";\n");
        }
        if !self.spaces.is_empty() {
            out.push('\n');
        }

        for group in &self.register_groups {
            push_fmt(
                &mut out,
                format_args!(
                    "define register offset={:#x} size={} [ {} ];\n",
                    group.offset,
                    group.size,
                    group.names.join(" ")
                ),
            );
        }
        if !self.register_groups.is_empty() {
            out.push('\n');
        }

        if let Some(ctx) = &self.context {
            push_fmt(&mut out, format_args!("define context {}\n", ctx.register));
            for field in &ctx.fields {
                push_fmt(
                    &mut out,
                    format_args!("    {}=({},{})", field.name, field.low_bit, field.high_bit),
                );
                if field.signed {
                    out.push_str(" signed");
                }
                if field.noflow {
                    out.push_str(" noflow");
                }
                out.push('\n');
            }
            out.push_str(";\n\n");
        }

        for tok in &self.tokens {
            push_fmt(
                &mut out,
                format_args!("define token {}({})", tok.name, tok.bits),
            );
            if let Some(tok_endian) = tok.endian {
                let label = match tok_endian {
                    Endianness::Little => "little",
                    Endianness::Big => "big",
                };
                push_fmt(&mut out, format_args!(" endian={label}"));
            }
            out.push('\n');
            for field in &tok.fields {
                push_fmt(
                    &mut out,
                    format_args!("    {}=({},{})", field.name, field.low_bit, field.high_bit),
                );
                if field.signed {
                    out.push_str(" signed");
                }
                if field.hex {
                    out.push_str(" hex");
                }
                out.push('\n');
            }
            out.push_str(";\n\n");
        }

        for av in &self.attach_variables {
            push_fmt(
                &mut out,
                format_args!(
                    "attach variables [ {} ] [ {} ];\n",
                    av.fields.join(" "),
                    av.registers.join(" ")
                ),
            );
        }
        for av in &self.attach_values {
            let vals: Vec<String> = av
                .values
                .iter()
                .map(|v| match v {
                    Some(n) => n.to_string(),
                    None => "_".to_string(),
                })
                .collect();
            push_fmt(
                &mut out,
                format_args!(
                    "attach values [ {} ] [ {} ];\n",
                    av.fields.join(" "),
                    vals.join(" ")
                ),
            );
        }
        for an in &self.attach_names {
            let names: Vec<String> = an
                .names
                .iter()
                .map(|n| match n {
                    Some(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
                    None => "_".to_string(),
                })
                .collect();
            push_fmt(
                &mut out,
                format_args!(
                    "attach names [ {} ] [ {} ];\n",
                    an.fields.join(" "),
                    names.join(" ")
                ),
            );
        }
        if !self.attach_variables.is_empty()
            || !self.attach_values.is_empty()
            || !self.attach_names.is_empty()
        {
            out.push('\n');
        }

        for op in &self.user_ops {
            push_fmt(&mut out, format_args!("define pcodeop {op};\n"));
        }
        if !self.user_ops.is_empty() {
            out.push('\n');
        }

        for ctor in &self.constructors {
            let table = ctor.table.as_deref().unwrap_or("");
            push_fmt(
                &mut out,
                format_args!("{table}:{} is {}", ctor.display, ctor.pattern),
            );
            if let Some(actions) = &ctor.actions
                && !actions.trim().is_empty()
            {
                push_fmt(&mut out, format_args!(" [ {} ]", actions.trim()));
            }
            if ctor.body.trim().is_empty() {
                out.push_str(" { }\n");
            } else {
                push_fmt(&mut out, format_args!(" {{ {} }}\n", ctor.body.trim()));
            }
        }

        for line in &self.extra_lines {
            out.push_str(line);
            if !line.ends_with('\n') {
                out.push('\n');
            }
        }

        out
    }
}

fn push_fmt(buf: &mut String, args: std::fmt::Arguments<'_>) {
    if buf.write_fmt(args).is_err() {
        unreachable!("writing to String cannot fail");
    }
}
