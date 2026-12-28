//! Optional Windows PDB symbol and basic TPI type importer (`feature = "pdb"`).
//!
//! Operates strictly over an in-memory `std::io::Cursor<&[u8]>` so it stays `wasm32`-clean and
//! `#![forbid(unsafe_code)]`.

use std::collections::BTreeSet;
use std::io::Cursor;

use gndli_core::{
    Address, DEFAULT_RAM_SPACE, FieldDef, ProgramDb, Provenance, ProvenanceKind, SymbolKind,
    TypeDef, TypeId,
};
use pdb::{FallibleIterator, PDB, PrimitiveKind, SymbolData, TypeData, TypeFinder, TypeIndex};

use crate::error::LoaderError;

/// Maximum symbols imported from a single PDB stream.
const MAX_PDB_SYMBOLS: usize = 1_000_000;

/// Maximum TPI types imported from a single PDB stream.
const MAX_PDB_TYPES: usize = 500_000;

/// Summary counters returned by [`load_pdb_bytes`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PdbLoadStats {
    /// Number of symbols inserted into `ProgramDb`.
    pub symbols_added: usize,
    /// Number of functions inserted into `ProgramDb`.
    pub functions_added: usize,
    /// Number of TPI struct/enum types interned into `ProgramDb`.
    pub types_added: usize,
}

/// Parse an in-memory PDB image and import public/global/procedure symbols and basic TPI
/// struct/enum types into `db`, adding `image_base` to each RVA.
pub fn load_pdb_bytes(
    db: &mut ProgramDb,
    pdb_bytes: &[u8],
    image_base: u64,
) -> Result<PdbLoadStats, LoaderError> {
    if pdb_bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let mut pdb =
        PDB::open(Cursor::new(pdb_bytes)).map_err(|err| LoaderError::Pdb(err.to_string()))?;
    let addr_map = pdb
        .address_map()
        .map_err(|err| LoaderError::Pdb(err.to_string()))?;

    let mut stats = PdbLoadStats::default();
    let prov = Provenance::certain(ProvenanceKind::Loader, "pdb");
    let mut tx = db.begin();
    let space = DEFAULT_RAM_SPACE;
    let mut seen_funcs: BTreeSet<Address> = tx
        .snapshot()
        .functions
        .values()
        .filter(|f| f.entry.space == space)
        .map(|f| f.entry)
        .collect();

    // 1. Global / public symbols.
    if let Ok(global) = pdb.global_symbols() {
        let mut iter = global.iter();
        while stats.symbols_added < MAX_PDB_SYMBOLS {
            let Ok(Some(sym)) = iter.next() else {
                break;
            };
            let Ok(parsed) = sym.parse() else {
                continue;
            };
            let mut sctx = PdbSymCtx {
                addr_map: &addr_map,
                image_base,
                space,
                prov: &prov,
                seen_funcs: &mut seen_funcs,
                stats: &mut stats,
            };
            ingest_pdb_symbol(&parsed, &mut tx, &mut sctx)?;
        }
    }

    // 2. Module-private procedure & global data symbols from DBI.
    if let Ok(dbi) = pdb.debug_information()
        && let Ok(mut modules) = dbi.modules()
    {
        while stats.symbols_added < MAX_PDB_SYMBOLS {
            let Ok(Some(module)) = modules.next() else {
                break;
            };
            let Ok(Some(info)) = pdb.module_info(&module) else {
                continue;
            };
            let Ok(mut syms) = info.symbols() else {
                continue;
            };
            while stats.symbols_added < MAX_PDB_SYMBOLS {
                let Ok(Some(sym)) = syms.next() else {
                    break;
                };
                let Ok(parsed) = sym.parse() else {
                    continue;
                };
                let mut sctx = PdbSymCtx {
                    addr_map: &addr_map,
                    image_base,
                    space,
                    prov: &prov,
                    seen_funcs: &mut seen_funcs,
                    stats: &mut stats,
                };
                ingest_pdb_symbol(&parsed, &mut tx, &mut sctx)?;
            }
        }
    }

    // 3. Basic TPI struct and enum types.
    if let Ok(tpi) = pdb.type_information() {
        let mut finder = tpi.finder();
        let mut iter = tpi.iter();
        while let Ok(Some(item)) = iter.next() {
            finder.update(&iter);
            if stats.types_added >= MAX_PDB_TYPES {
                break;
            }
            let Ok(parsed) = item.parse() else {
                continue;
            };
            match parsed {
                TypeData::Class(cls) if !cls.properties.forward_reference() => {
                    let name = cls.name.to_string().into_owned();
                    let fields = cls
                        .fields
                        .map(|fi| collect_fields(&finder, fi, &mut tx))
                        .unwrap_or_default();
                    let def = TypeDef::Struct {
                        name,
                        fields,
                        size: cls.size,
                        align: 1,
                        is_packed: cls.properties.packed(),
                    };
                    if let Ok(_id) = tx.intern_type(def) {
                        stats.types_added += 1;
                    }
                }
                TypeData::Enumeration(en) if !en.properties.forward_reference() => {
                    let name = en.name.to_string().into_owned();
                    let variants = collect_enum_variants(&finder, en.fields);
                    let def = TypeDef::Enum {
                        name,
                        repr_bits: 32,
                        signed: true,
                        variants,
                    };
                    if let Ok(_id) = tx.intern_type(def) {
                        stats.types_added += 1;
                    }
                }
                _ => {}
            }
        }
    }

    let _rev = tx.commit()?;
    Ok(stats)
}

struct PdbSymCtx<'a, 'b> {
    addr_map: &'a pdb::AddressMap<'b>,
    image_base: u64,
    space: gndli_core::AddressSpaceId,
    prov: &'a Provenance,
    seen_funcs: &'a mut BTreeSet<Address>,
    stats: &'a mut PdbLoadStats,
}

fn ingest_pdb_symbol(
    parsed: &SymbolData<'_>,
    tx: &mut gndli_core::ProgramTx<'_>,
    ctx: &mut PdbSymCtx<'_, '_>,
) -> Result<(), LoaderError> {
    let (offset, name, kind, size, is_func) = match parsed {
        SymbolData::Public(pub_sym) => (
            pub_sym.offset,
            pub_sym.name.to_string().into_owned(),
            if pub_sym.function {
                SymbolKind::Function
            } else {
                SymbolKind::Data
            },
            0u64,
            pub_sym.function,
        ),
        SymbolData::Data(data_sym) => (
            data_sym.offset,
            data_sym.name.to_string().into_owned(),
            SymbolKind::Data,
            0u64,
            false,
        ),
        SymbolData::Procedure(proc_sym) => (
            proc_sym.offset,
            proc_sym.name.to_string().into_owned(),
            SymbolKind::Function,
            u64::from(proc_sym.len),
            true,
        ),
        _ => return Ok(()),
    };
    if name.is_empty() {
        return Ok(());
    }
    let Some(rva) = offset.to_rva(ctx.addr_map) else {
        return Ok(());
    };
    let Some(vaddr) = ctx.image_base.checked_add(u64::from(rva.0)) else {
        return Ok(());
    };
    let addr = Address::new(ctx.space, vaddr);
    let _sid = tx.add_symbol(name.clone(), addr, size, kind, None, ctx.prov.clone())?;
    ctx.stats.symbols_added += 1;
    if is_func && ctx.seen_funcs.insert(addr) {
        let size_opt = (size > 0).then_some(size);
        let _fid = tx.add_function(addr, name, size_opt, None, ctx.prov.clone())?;
        ctx.stats.functions_added += 1;
    }
    Ok(())
}

fn collect_fields(
    finder: &TypeFinder<'_>,
    field_list: TypeIndex,
    tx: &mut gndli_core::ProgramTx<'_>,
) -> Vec<FieldDef> {
    let Ok(item) = finder.find(field_list) else {
        return Vec::new();
    };
    let Ok(TypeData::FieldList(list)) = item.parse() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for field in list.fields {
        if let TypeData::Member(member) = field {
            let ty = resolve_basic_type(finder, member.field_type, tx);
            out.push(FieldDef {
                name: member.name.to_string().into_owned(),
                offset: member.offset,
                ty,
            });
        }
    }
    out
}

fn collect_enum_variants(finder: &TypeFinder<'_>, field_list: TypeIndex) -> Vec<(String, i128)> {
    let Ok(item) = finder.find(field_list) else {
        return Vec::new();
    };
    let Ok(TypeData::FieldList(list)) = item.parse() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for field in list.fields {
        if let TypeData::Enumerate(ev) = field {
            let val = match ev.value {
                pdb::Variant::U8(v) => i128::from(v),
                pdb::Variant::U16(v) => i128::from(v),
                pdb::Variant::U32(v) => i128::from(v),
                pdb::Variant::U64(v) => i128::from(v),
                pdb::Variant::I8(v) => i128::from(v),
                pdb::Variant::I16(v) => i128::from(v),
                pdb::Variant::I32(v) => i128::from(v),
                pdb::Variant::I64(v) => i128::from(v),
            };
            out.push((ev.name.to_string().into_owned(), val));
        }
    }
    out
}

fn resolve_basic_type(
    finder: &TypeFinder<'_>,
    index: TypeIndex,
    tx: &mut gndli_core::ProgramTx<'_>,
) -> TypeId {
    let def = match finder.find(index).and_then(|item| item.parse()) {
        Ok(TypeData::Primitive(prim)) => match prim.kind {
            PrimitiveKind::Void => TypeDef::Void,
            PrimitiveKind::Bool8 => TypeDef::Bool,
            PrimitiveKind::Char | PrimitiveKind::RChar | PrimitiveKind::I8 => TypeDef::Int {
                bits: 8,
                signed: true,
            },
            PrimitiveKind::UChar | PrimitiveKind::U8 => TypeDef::Int {
                bits: 8,
                signed: false,
            },
            PrimitiveKind::Short | PrimitiveKind::I16 => TypeDef::Int {
                bits: 16,
                signed: true,
            },
            PrimitiveKind::UShort | PrimitiveKind::U16 | PrimitiveKind::WChar => TypeDef::Int {
                bits: 16,
                signed: false,
            },
            PrimitiveKind::Long | PrimitiveKind::I32 => TypeDef::Int {
                bits: 32,
                signed: true,
            },
            PrimitiveKind::ULong | PrimitiveKind::U32 => TypeDef::Int {
                bits: 32,
                signed: false,
            },
            PrimitiveKind::Quad | PrimitiveKind::I64 => TypeDef::Int {
                bits: 64,
                signed: true,
            },
            PrimitiveKind::UQuad | PrimitiveKind::U64 => TypeDef::Int {
                bits: 64,
                signed: false,
            },
            PrimitiveKind::F32 => TypeDef::Float { bits: 32 },
            PrimitiveKind::F64 => TypeDef::Float { bits: 64 },
            _ => TypeDef::Int {
                bits: 32,
                signed: false,
            },
        },
        _ => TypeDef::Void,
    };
    match tx.intern_type(def) {
        Ok(id) => id,
        Err(_err) => tx.intern_type(TypeDef::Void).unwrap_or(TypeId(1)),
    }
}
