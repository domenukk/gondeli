//! Query, CWE/SARIF scan, and transactional edit RPC handlers for [`crate::Workbench`].

#![forbid(unsafe_code)]

use gndli_core::{Annotation, Provenance, ProvenanceKind, SymbolKind};
use gndli_query::sarif::{SarifLog, findings_to_sarif_log};
use gndli_query::{QueryBudget, run_cwe_suite, run_query};

use crate::engine::{
    DEFAULT_COMMENT_KEY, MAX_QUERY_RESULTS, WEB_PROVENANCE_NOTE, Workbench, default_space_id,
};
use crate::error::WebError;
use crate::format::{atom_to_json, format_address, parse_symbol_kind};
use crate::rpc_types::{
    CweSarifParams, CweScanParams, CweScanResponse, FindingItemDto, QueryAtomDto,
    QueryResultSetDto, RunGndqlParams, RunGndqlResponse, SetCommentParams, SetCommentResponse,
    SetSymbolParams, SetSymbolResponse,
};

/// Default result row limit when `limit` is omitted from `run_gndql`.
const DEFAULT_GNDQL_LIMIT: usize = 1_000;

impl Workbench {
    pub(crate) fn op_run_gndql(
        &mut self,
        params: &RunGndqlParams,
    ) -> Result<RunGndqlResponse, WebError> {
        let query = params
            .query
            .as_deref()
            .or(params.source.as_deref())
            .ok_or_else(|| WebError::invalid_param("query", "expected GNDQL query string"))?;
        if query.trim().is_empty() {
            return Err(WebError::invalid_param("query", "query string is empty"));
        }
        let limit = match params.limit {
            Some(raw) => usize::try_from(raw)
                .unwrap_or(MAX_QUERY_RESULTS)
                .clamp(1, MAX_QUERY_RESULTS),
            None => DEFAULT_GNDQL_LIMIT,
        };

        let isa_loaded = self.isa.is_some();
        let cached = self.ensure_fact_store()?;
        let functions_analyzed = cached.functions_analyzed;
        let budget = QueryBudget {
            max_results: limit,
            ..QueryBudget::default()
        };
        let raw_results = run_query(&cached.store, query, &budget)?;
        let serialized_results: Vec<QueryResultSetDto> = raw_results
            .iter()
            .map(|res| {
                let rows: Vec<Vec<QueryAtomDto>> = res
                    .rows
                    .iter()
                    .map(|row| row.iter().map(atom_to_json).collect())
                    .collect();
                let row_count = rows.len();
                QueryResultSetDto {
                    columns: res.columns.clone(),
                    rows,
                    row_count,
                }
            })
            .collect();

        let (columns, rows) = match raw_results.last() {
            Some(last) => {
                let rows: Vec<Vec<QueryAtomDto>> = last
                    .rows
                    .iter()
                    .map(|row| row.iter().map(atom_to_json).collect())
                    .collect();
                (last.columns.clone(), rows)
            }
            None => (Vec::new(), Vec::new()),
        };
        let row_count = rows.len();
        Ok(RunGndqlResponse {
            columns,
            rows,
            row_count,
            results: serialized_results,
            isa_loaded,
            functions_analyzed,
        })
    }

    pub(crate) fn op_cwe_scan(
        &mut self,
        params: &CweScanParams,
    ) -> Result<CweScanResponse, WebError> {
        let limit = params.limit.map(|raw| {
            usize::try_from(raw)
                .unwrap_or(MAX_QUERY_RESULTS)
                .clamp(1, MAX_QUERY_RESULTS)
        });

        let isa_loaded = self.isa.is_some();
        let cached = self.ensure_fact_store()?;
        let functions_analyzed = cached.functions_analyzed;
        let findings = run_cwe_suite(&cached.store, &QueryBudget::default())?;
        let total = findings.len();
        let take_n = limit.map_or(total, |l| l.min(total));
        let items: Vec<FindingItemDto> = findings[..take_n]
            .iter()
            .map(|f| FindingItemDto {
                id: f.id.clone(),
                rule_id: f.rule_id.clone(),
                cwe: f.cwe.clone(),
                title: f.title.clone(),
                severity: f.severity.to_string(),
                fidelity: f.fidelity.to_string(),
                func_addr: format_address(f.func_addr),
                func_offset: f.func_addr.offset,
                site_addr: format_address(f.site_addr),
                site_offset: f.site_addr.offset,
                message: f.message.clone(),
                evidence: f.evidence.clone(),
            })
            .collect();
        Ok(CweScanResponse {
            findings: items,
            total,
            truncated: take_n < total,
            isa_loaded,
            functions_analyzed,
        })
    }

    pub(crate) fn op_cwe_sarif(&mut self, params: &CweSarifParams) -> Result<SarifLog, WebError> {
        let binary_uri = params
            .binary_uri
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("binary");
        let cached = self.ensure_fact_store()?;
        let findings = run_cwe_suite(&cached.store, &QueryBudget::default())?;
        Ok(findings_to_sarif_log(
            crate::crate_version(),
            binary_uri,
            &findings,
        ))
    }

    pub(crate) fn op_set_comment(
        &mut self,
        params: &SetCommentParams,
    ) -> Result<SetCommentResponse, WebError> {
        let addr_val = params
            .addr
            .as_ref()
            .ok_or_else(|| WebError::invalid_param("addr", "missing required `addr`"))?;
        let text = params
            .text
            .as_deref()
            .or(params.comment.as_deref())
            .ok_or_else(|| WebError::invalid_param("text", "expected string"))?;
        let key = params.key.as_deref().unwrap_or(DEFAULT_COMMENT_KEY);
        if key.is_empty() {
            return Err(WebError::invalid_param("key", "key must not be empty"));
        }

        let db = self.db.as_mut().ok_or(WebError::NoBinaryLoaded)?;
        let space = default_space_id(db);
        let addr = addr_val.into_qualified(space, "addr")?;
        let mut tx = db.begin();
        if text.is_empty() {
            if tx
                .snapshot()
                .annotations
                .contains_key(&(addr, key.to_string()))
            {
                let _removed = tx.remove_annotation(addr, key)?;
            }
        } else {
            tx.put_annotation(Annotation {
                addr,
                key: key.to_string(),
                text: text.to_string(),
                provenance: Provenance::certain(ProvenanceKind::User, WEB_PROVENANCE_NOTE),
            })?;
        }
        let rev = tx.commit()?;
        let addr_str = format_address(addr);
        if key == DEFAULT_COMMENT_KEY {
            if text.is_empty() {
                let _removed = self.overlay_comments.remove(&addr_str);
            } else {
                let _prev = self
                    .overlay_comments
                    .insert(addr_str.clone(), text.to_string());
            }
        }
        self.cached_facts = None;
        Ok(SetCommentResponse {
            addr: addr_str,
            offset: addr.offset,
            key: key.to_string(),
            text: text.to_string(),
            revision: rev.seq,
            digest: rev.digest_hex(),
        })
    }

    pub(crate) fn op_set_symbol(
        &mut self,
        params: &SetSymbolParams,
    ) -> Result<SetSymbolResponse, WebError> {
        let addr_val = params
            .addr
            .as_ref()
            .ok_or_else(|| WebError::invalid_param("addr", "missing required `addr`"))?;
        let name = params
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| WebError::invalid_param("name", "expected non-empty string"))?;
        let explicit_kind = match params.kind.as_deref() {
            Some(s) if !s.trim().is_empty() => Some(parse_symbol_kind(s)?),
            _ => None,
        };

        let db = self.db.as_mut().ok_or(WebError::NoBinaryLoaded)?;
        let space = default_space_id(db);
        let addr = addr_val.into_qualified(space, "addr")?;
        let provenance = Provenance::certain(ProvenanceKind::User, WEB_PROVENANCE_NOTE);
        let mut tx = db.begin();

        let existing_func = tx
            .snapshot()
            .functions
            .values()
            .find(|f| f.entry == addr)
            .cloned();
        let existing_sym = tx
            .snapshot()
            .symbols
            .values()
            .find(|s| s.addr == addr && s.kind != SymbolKind::Mapping)
            .cloned();

        let resolved_kind = explicit_kind.unwrap_or_else(|| {
            if let Some(ref sym) = existing_sym {
                sym.kind
            } else if existing_func.is_some() {
                SymbolKind::Function
            } else {
                SymbolKind::Label
            }
        });

        let sym_id = if let Some(mut sym) = existing_sym {
            sym.name = name.to_string();
            sym.kind = resolved_kind;
            sym.provenance = provenance.clone();
            let id = sym.id;
            tx.put_symbol(sym)?;
            id
        } else {
            tx.add_symbol(name, addr, 0, resolved_kind, None, provenance.clone())?
        };

        if let Some(mut func) = existing_func {
            func.name = name.to_string();
            func.provenance = provenance;
            tx.put_function(func)?;
        } else if explicit_kind == Some(SymbolKind::Function) {
            let _fid = tx.add_function(addr, name, None, None, provenance)?;
        }

        let rev = tx.commit()?;
        self.cached_facts = None;
        Ok(SetSymbolResponse {
            id: sym_id.0,
            addr: format_address(addr),
            offset: addr.offset,
            name: name.to_string(),
            kind: resolved_kind.to_string(),
            revision: rev.seq,
            digest: rev.digest_hex(),
        })
    }
}
