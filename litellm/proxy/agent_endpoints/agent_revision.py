from base64 import b64decode, urlsafe_b64encode
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime
from hashlib import sha256
from ipaddress import IPv6Address, ip_address
from json import dumps
from math import isfinite
from os import urandom
from types import MappingProxyType
from typing import Final, TypeAlias
from urllib.parse import urlparse

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.litellm_core_utils.url_utils import is_local_host, is_url_destination_allowed_by_host
from litellm.proxy.a2a.agent_card import normalize_protocol_version
from litellm.proxy.common_utils import encrypt_decrypt_utils as _enc
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.types.agents import AgentCapabilities, AgentCard, AgentSkill

MAX_PROPOSAL_CONFIG_BYTES: Final[int] = 262_144
REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-gcm:"
FIPS_REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-fips-gcm:"
_FIPS_LABEL: Final[bytes] = b"litellm-agent-revision:aes-256-gcm:"
_MAP: Final = TypeAdapter(dict[object, object])
_SEQ: Final = TypeAdapter(list[object])
_JSON_OBJ: Final = TypeAdapter(dict[str, object])
_J: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = _J | tuple["FrozenJsonValue", ...] | Mapping[str, "FrozenJsonValue"]
REVISION_STATUSES: Final = frozenset({"proposed", "deployed", "rejected", "withdrawn"})
PROPOSAL_KINDS: Final = frozenset({"proposal_create", "proposal_edit"})
REVISION_KINDS: Final = PROPOSAL_KINDS | {"admin_create", "admin_edit", "admin_delete", "rollback", "legacy_baseline"}


@dataclass(frozen=True, slots=True)
class Refused:
    http_status: int
    code: str
    message: str
    field: str | None = None
    current_version: int | None = None


class HistoryKeyUnavailable(Exception):
    http_status: Final[int] = 500
    code: Final[str] = "history_key_unavailable"


class UnreadableRevision(Exception):
    http_status: Final[int] = 409
    code: Final[str] = "unreadable_version"


def _s(v: object) -> str:
    if not isinstance(v, str):
        raise TypeError("Expected a string.")
    return v.encode("utf-8").decode("utf-8")


def _i(v: object) -> int | None:
    if v is not None and type(v) is not int:
        raise TypeError("Expected an integer or None.")
    return v


def _freeze(root: object) -> FrozenJsonValue:
    work: Final = list[tuple[int, int, object]]([(0, 0, root)])
    done: Final = list[FrozenJsonValue]()
    while work:
        op, depth, item = work.pop()
        if op:
            ks = tuple(_s(k) for k in _SEQ.validate_python(item)) if op == 1 else ()
            vals = tuple(done.pop() for _ in range(len(ks) if op == 1 else int(str(item))))
            done.append(MappingProxyType(dict(zip(ks, vals, strict=True))) if op == 1 else vals)
        elif depth > 64:
            raise ValueError("Snapshot nesting exceeds maximum depth.")
        elif isinstance(item, Mapping):
            m = _MAP.validate_python(item)
            work.extend(((1, depth, tuple(_s(k) for k in m)), *((0, depth + 1, x) for x in m.values())))
        elif isinstance(item, (list, tuple)):
            work.extend(((2, depth, len(sq := _SEQ.validate_python(item))), *((0, depth + 1, x) for x in sq)))
        elif item is None or isinstance(item, (bool, int)):
            done.append(item)
        elif isinstance(item, str):
            done.append(_s(item))
        elif isinstance(item, float) and isfinite(item):
            done.append(item)
        else:
            raise ValueError(f"Unsupported snapshot value: {type(item).__name__}")
    return done[0]


@dataclass(frozen=True, slots=True)
class ManagedAgentSnapshot:
    agent_name: str
    agent_card_params: Mapping[str, FrozenJsonValue] | None = None
    litellm_params: Mapping[str, FrozenJsonValue] | None = None
    static_headers: Mapping[str, str] | None = None
    extra_headers: tuple[str, ...] | None = None
    kill_switch: Mapping[str, FrozenJsonValue] | None = None
    enabled: bool = True
    execution_mode: str = "autonomous"
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None

    @staticmethod
    def _fm(v: object) -> Mapping[str, FrozenJsonValue] | None:
        if v is not None and not isinstance(v, Mapping):
            raise TypeError("Expected a mapping.")
        return None if v is None else MappingProxyType({_s(k): _freeze(x) for k, x in _MAP.validate_python(v).items()})

    @staticmethod
    def _fs(v: object) -> tuple[str, ...] | None:
        if v is not None and (isinstance(v, (str, bytes)) or not isinstance(v, Sequence)):
            raise TypeError("extra_headers must be a sequence of strings.")
        return None if v is None else tuple(_s(x) for x in _SEQ.validate_python(v))

    def __post_init__(self) -> None:
        if not (_s(self.agent_name).strip() and _s(self.execution_mode).strip() and type(self.enabled) is bool):
            raise ValueError("agent_name, execution_mode, and enabled must be valid.")
        _ = tuple(_i(x) for x in (self.tpm_limit, self.rpm_limit, self.session_tpm_limit, self.session_rpm_limit))
        h: Final = self.static_headers
        sh: Final = None if h is None else MappingProxyType({_s(k): _s(x) for k, x in _MAP.validate_python(h).items()})
        object.__setattr__(self, "agent_card_params", self._fm(self.agent_card_params))
        object.__setattr__(self, "litellm_params", self._fm(self.litellm_params))
        object.__setattr__(self, "static_headers", sh)
        object.__setattr__(self, "extra_headers", self._fs(self.extra_headers))
        object.__setattr__(self, "kill_switch", self._fm(self.kill_switch))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "ManagedAgentSnapshot":
        g, en, sh_raw = raw.get, raw.get("enabled", True), raw.get("static_headers")
        if type(en) is not bool or (sh_raw is not None and not isinstance(sh_raw, Mapping)):
            raise TypeError("enabled must be bool and static_headers a mapping.")
        c: Final = None if sh_raw is None else {_s(k): _s(x) for k, x in _MAP.validate_python(sh_raw).items()}
        a, b = cls._fm(g("agent_card_params")), cls._fm(g("litellm_params"))
        d, e = cls._fs(g("extra_headers")), cls._fm(g("kill_switch"))
        t, r, st, sr = _i(g("tpm_limit")), _i(g("rpm_limit")), _i(g("session_tpm_limit")), _i(g("session_rpm_limit"))
        return cls(_s(g("agent_name")), a, b, c, d, e, en, _s(g("execution_mode", "autonomous")), t, r, st, sr)


def canonical_json_bytes(s: ManagedAgentSnapshot) -> bytes:
    def _d(o: object) -> object:
        if isinstance(o, MappingProxyType):
            return _MAP.validate_python(o)
        raise TypeError(f"Unsupported type: {type(o).__name__}")

    b: Final[Mapping[str, object]] = {f.name: getattr(s, f.name) for f in fields(ManagedAgentSnapshot)}
    return dumps(b, default=_d, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def check_proposal_size(payload: ManagedAgentSnapshot | bytes) -> Refused | None:
    b: Final = payload if isinstance(payload, bytes) else canonical_json_bytes(payload)
    return None if len(b) <= MAX_PROPOSAL_CONFIG_BYTES else Refused(413, "config_too_large", "Too large.", "change")


def _key(signing_key: str | None) -> str:
    r: Final = _enc.get_salt_key() if signing_key is None else signing_key
    if not isinstance(r, str) or not r.strip():
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    return r


def encrypt_snapshot(snapshot: ManagedAgentSnapshot, *, signing_key: str | None = None) -> str:
    key, pt = _key(signing_key), canonical_json_bytes(snapshot)
    if not fips_mode_active():
        n, p = urandom(12), REVISION_ENVELOPE_PREFIX
        return p + urlsafe_b64encode(n + AESGCM(sha256(key.encode()).digest()).encrypt(n, pt, p.encode())).decode()
    try:
        sf: Final = _enc.fips_seal_with_derived_key(key, _FIPS_LABEL, FIPS_REVISION_ENVELOPE_PREFIX.encode(), pt)
        if sf is None:
            raise ValueError("FIPS provider unavailable.")
    except ValueError:
        raise HistoryKeyUnavailable("Key fails FIPS requirements or provider unavailable.") from None
    return FIPS_REVISION_ENVELOPE_PREFIX + urlsafe_b64encode(sf).decode("ascii")


def decrypt_snapshot(envelope: str, *, signing_key: str | None = None) -> ManagedAgentSnapshot:
    key, is_fips = _key(signing_key), envelope.startswith(FIPS_REVISION_ENVELOPE_PREFIX)
    p: Final = FIPS_REVISION_ENVELOPE_PREFIX if is_fips else REVISION_ENVELOPE_PREFIX

    def _fips(s: bytes) -> bytes:
        try:
            return _enc.fips_open_with_derived_key(key, _FIPS_LABEL, p.encode(), s)
        except ValueError:
            raise HistoryKeyUnavailable("Key fails FIPS requirements.") from None

    try:
        enc: Final = envelope.removeprefix(p)
        s: Final = b"" if enc == envelope else b64decode(enc + "=" * (-len(enc) % 4), altchars=b"-_", validate=True)
        if len(s) < 28:
            raise ValueError("Invalid or truncated revision envelope.")
        pt: Final = _fips(s) if is_fips else AESGCM(sha256(key.encode()).digest()).decrypt(s[:12], s[12:], p.encode())
        if set(obj := _JSON_OBJ.validate_json(pt)) - {f.name for f in fields(ManagedAgentSnapshot)}:
            raise ValueError("Snapshot payload has unexpected fields.")
        return ManagedAgentSnapshot.from_mapping(obj)
    except (InvalidTag, UnicodeDecodeError, ValidationError, ValueError, TypeError, RecursionError):
        raise UnreadableRevision("Snapshot cannot be decrypted or parsed.") from None


@dataclass(frozen=True, slots=True)
class RevisionRow:
    resource_type: str
    resource_id: str
    kind: str
    status: str
    created_by: str
    team_id: str | None = None
    team_generation: int | None = None
    made_from: int | None = None
    version: int | None = None
    restored_from: int | None = None
    config: str | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    note: str | None = None


def validate_revision_row(row: RevisionRow) -> Refused | None:
    def _bad(msg: str, field: str) -> Refused:
        return Refused(400, "invalid_revision_row", msg, field=field)

    v, mf, rf, tg, dep = row.version, row.made_from, row.restored_from, row.team_generation, row.status == "deployed"
    if not (row.resource_type.strip() and row.resource_id.strip() and row.created_by.strip()):
        return _bad("identity fields are required.", "resource_id")
    if row.status not in REVISION_STATUSES or row.kind not in REVISION_KINDS:
        return _bad("invalid status or kind.", "status" if row.status not in REVISION_STATUSES else "kind")
    if any(x is not None and type(x) is not int for x in (v, mf, rf, tg)) or dep != (v is not None) or (v or 0) < 0:
        return _bad("deployed requires integer version >= 0; others null.", "version")
    if (row.config is not None) if row.kind == "admin_delete" else not (row.config and row.config.strip()):
        return _bad("admin_delete requires null config; others non-empty.", "config")
    if row.kind in PROPOSAL_KINDS:
        db, dec = (row.decided_by or "").strip(), bool((row.decided_by or "").strip()) and row.decided_at is not None
        if row.status == "proposed" and (row.decided_by is not None or row.decided_at is not None):
            return _bad("proposed rows require null decision fields.", "decided_by")
        if row.status != "proposed" and (not dec or (row.status == "withdrawn") != (db == row.created_by.strip())):
            return _bad("terminal proposal decision fields invalid.", "decided_by")
        if row.status == "rejected" and not (row.note and row.note.strip()):
            return _bad("rejected proposals require non-blank note.", "note")
        if not (row.team_id or "").strip() or (tg or 0) < 1 or rf is not None:
            return _bad("proposals require team_id, team_generation >= 1, null restored_from.", "team_id")
        if row.kind == "proposal_create":
            return _bad("invalid proposal_create.", "made_from") if mf is not None or (dep and v != 1) else None
        return _bad("invalid proposal_edit.", "made_from") if mf is None or mf < 0 or (dep and v != mf + 1) else None
    if not dep or any(x is not None for x in (row.decided_by, row.decided_at, row.team_id, tg, mf)):
        return _bad("non-proposal rows require deployed and null fields.", "status")
    if row.kind == "rollback":
        return None if rf is not None and 0 <= rf < (v or 0) else _bad("invalid rollback.", "restored_from")
    ok_v: Final = v == 0 if row.kind == "legacy_baseline" else (v == 1 if row.kind == "admin_create" else (v or 0) >= 1)
    return None if rf is None and ok_v else _bad(f"invalid {row.kind}.", "version" if rf is None else "restored_from")


_V: TypeAlias = Callable[[str], str | None] | None
_M: TypeAlias = Mapping[str, FrozenJsonValue]
_S: TypeAlias = ManagedAgentSnapshot
_UNSET, _STR_LIST, _CARD_TA, _MASKER = object(), TypeAdapter(list[str]), TypeAdapter(AgentCard), SensitiveDataMasker()
_ENV_PFX, _DEST_LP = ("os.environ/", "oidc/", "aws_kms/"), ("api_base", "base_url", "workspace_url", "cp4d_host")
FORBIDDEN_PROPOSAL_FIELDS: Final = frozenset(
    "kill_switch enabled execution_mode identity_managed identity access_group_ids agent_access_groups "
    "object_permission object_permission_id rpm_limit tpm_limit session_rpm_limit session_tpm_limit "
    "version spend agent_id created_by updated_by".split()
)
_EF: Final = frozenset({"agent_card_params", "litellm_params", "static_headers", "extra_headers"})
_CARD_EDIT, _CARD_ALL = frozenset({"description", "url", "skills"}), frozenset(AgentCard.__annotations__)
_LP_STR: Final = frozenset(
    "model custom_llm_provider api_base api_key api_version base_url client_id client_secret workspace_url scope "
    "aws_region_name aws_access_key_id aws_secret_access_key aws_session_token aws_role_name vertex_project "
    "vertex_location vertex_credentials cp4d_host instance_id wxo_agent_id username auth_mode thread_id "
    "agent_card_path a2a_protocol_version".split()
)
_LP_NUM: Final = frozenset(
    "cost_per_query cost_per_second input_cost_per_second output_cost_per_second input_cost_per_token "
    "output_cost_per_token input_cost_per_character output_cost_per_character input_cost_per_query "
    "cache_read_input_token_cost cache_creation_input_token_cost timeout temperature top_p".split()
)
_LP_BOOL: Final = frozenset({"drop_params", "stream", "require_trace_id_on_calls_to_agent"})
_LP_OAUTH: Final = frozenset({"client_id", "client_secret", "workspace_url", "scope"})
_LX: Final = frozenset("guardrails databricks_oauth extra_headers extra_body custom_inputs".split())
_LP_ALL: Final = _LP_STR | _LP_NUM | _LP_BOOL | _LX | {"max_tokens", "max_retries"}


class _Rej(Exception):
    def __init__(self, code: str, field: str, msg: str = "Field is not allowed.") -> None:
        self.refused: Final = Refused(400, code, msg, field=field)


def _str(v: object, f: str, base: object = None, *, empty: bool = True, ed: bool = False, sens: bool = True) -> str:
    try:
        out: Final = _s(v)
    except (TypeError, UnicodeError) as exc:
        raise _Rej("invalid_field", f, "Expected a valid UTF-8 string.") from exc
    if (not empty and not out.strip()) or out.strip().startswith(_ENV_PFX):
        raise _Rej("invalid_field", f, "Invalid string or environment reference.")
    if out != REDACTED_BY_LITELM_STRING:
        return out
    can_res: Final = ed and sens
    if can_res and isinstance(base, str) and base != out:
        return base
    raise _Rej("unresolved_redaction_marker", f, "Unresolved redaction marker.")


def _strs(v: object, f: str) -> tuple[str, ...]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise _Rej("invalid_field", f, "Expected a list of strings.")
    return tuple(_str(x, f"{f}[{i}]", empty=False) for i, x in enumerate(_SEQ.validate_python(v)))


def _scan(v: object, f: str, base: object, ed: bool, d: int = 0) -> FrozenJsonValue:
    if d > 64:
        raise _Rej("invalid_field", f, "Nesting exceeds maximum depth.")
    if isinstance(v, str):
        return _str(v, f, base, ed=ed)
    if isinstance(v, (bool, int, type(None))) or (isinstance(v, float) and isfinite(v)):
        return v
    if isinstance(v, Mapping):
        bm: Final = _MAP.validate_python(base) if isinstance(base, Mapping) else {}
        out: Final = dict[str, FrozenJsonValue]({str(k): _freeze(x) for k, x in bm.items()} if ed else {})
        for rk, rv in sorted(_MAP.validate_python(v).items(), key=lambda kv: str(kv[0])):
            k = _str(rk, f, empty=False)
            out.pop(k, None) if rv is None else out.__setitem__(k, _scan(rv, f"{f}.{k}", bm.get(k), ed, d + 1))
        return MappingProxyType(out)
    if isinstance(v, (list, tuple)):
        bs, sq = (_SEQ.validate_python(base) if isinstance(base, (list, tuple)) else []), _SEQ.validate_python(v)
        return tuple(_scan(x, f"{f}[{i}]", bs[i] if i < len(bs) else None, ed, d + 1) for i, x in enumerate(sq))
    raise _Rej("invalid_field", f, f"Unsupported value type: {type(v).__name__}.")


def _merge(raw: object, live: object, f: str, ed: bool, al: frozenset[str] | None, sn: bool) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        raise _Rej("invalid_field", f, f"{f} must be an object.")
    lm: Final = _MAP.validate_python(live) if (ed and isinstance(live, Mapping)) else {}
    out: Final = {str(k): x for k, x in lm.items() if isinstance(x, str)}
    for rk, v in sorted(_MAP.validate_python(raw).items(), key=lambda kv: str(kv[0])):
        k = _str(rk, f, empty=False)
        if al is not None and k not in al:
            raise _Rej("unknown_field", f"{f}.{k}", f"Unknown field '{k}'.")
        s_k = sn or _MASKER.is_sensitive_key(k)
        out.pop(k, None) if v is None else out.__setitem__(k, _str(v, f"{f}.{k}", out.get(k), ed=ed, sens=s_k))
    return MappingProxyType(out)


def _prep_card(raw: object, live: _M | None, ed: bool) -> _M | None:
    if raw is _UNSET or (raw is None and not ed):
        return live if raw is _UNSET else None
    if not isinstance(raw, Mapping) or (ed and not live):
        raise _Rej("invalid_field", "agent_card_params", "Invalid agent_card_params.")
    if ed and not raw:
        raise _Rej("empty_change", "agent_card_params", "Empty agent_card_params.")
    m, out = _MAP.validate_python(raw), dict[str, object](live if (ed and live) else {})
    for rk, rv in sorted(m.items(), key=lambda kv: str(kv[0])):
        if not isinstance(rk, str) or rk not in (_CARD_EDIT if ed else _CARD_ALL):
            raise _Rej("forbidden_field" if ed and rk in _CARD_ALL else "unknown_field", f"agent_card_params.{rk}")
        if rk == "supportsAuthenticatedExtendedCard" and rv is not None and type(rv) is not bool:
            raise _Rej("invalid_field", "agent_card_params.supportsAuthenticatedExtendedCard", "Expected a boolean.")
        if rk in ("skills", "capabilities") and rv is not None:
            ak = AgentSkill.__annotations__ if rk == "skills" else AgentCapabilities.__annotations__
            for item in _SEQ.validate_python(rv) if rk == "skills" and isinstance(rv, list) else (rv,):
                if isinstance(item, Mapping) and (b := set(_MAP.validate_python(item)) - set(ak)):
                    raise _Rej("unknown_field", f"agent_card_params.{rk}", f"Unknown field '{next(iter(b))}'.")
        out.pop(rk, None) if rv is None else out.__setitem__(rk, m[rk])
    try:
        _CARD_TA.validate_python(out)
    except ValidationError as exc:
        raise _Rej("invalid_field", "agent_card_params", "Invalid agent_card_params.") from exc
    if isinstance(pv := out.get("protocolVersion"), str) and normalize_protocol_version(pv) is None:
        raise _Rej("invalid_field", "agent_card_params.protocolVersion", "Unsupported protocolVersion.")
    return res if isinstance(res := _scan(out, "agent_card_params", None, False), Mapping) else MappingProxyType({})


def _prep_lp(raw: object, live: _M | None, ed: bool) -> _M | None:
    def _val(rk: str, v: object, lv: object, f: str) -> FrozenJsonValue:
        if rk in _LP_BOOL and type(v) is bool:
            return v
        if rk in _LP_STR:
            return _str(v, f, lv, ed=ed, sens=_MASKER.is_sensitive_key(rk))
        if rk in _LP_NUM and isinstance(v, (int, float)) and type(v) is not bool:
            if isfinite(v) and v >= 0:
                return v
        elif rk in ("max_tokens", "max_retries") and type(v) is int and v >= 0:
            return v
        elif rk == "guardrails":
            return _strs(v, f)
        elif rk in ("databricks_oauth", "extra_headers"):
            return _merge(v, lv, f, ed, _LP_OAUTH if rk == "databricks_oauth" else None, rk == "extra_headers")
        elif rk in ("extra_body", "custom_inputs") and isinstance(v, Mapping):
            return _scan(_MAP.validate_python(v), f, lv, ed)
        raise _Rej("invalid_field", f, f"Invalid {rk}.")

    if raw in (_UNSET, None):
        return live if raw is _UNSET else None
    if not isinstance(raw, Mapping):
        raise _Rej("invalid_field", "litellm_params", "litellm_params must be an object.")
    out: Final = dict[str, FrozenJsonValue](dict(live) if (ed and live) else {})
    for rk, v in sorted(_MAP.validate_python(raw).items(), key=lambda kv: str(kv[0])):
        f = f"litellm_params.{rk}"
        if not isinstance(rk, str) or rk not in _LP_ALL:
            raise _Rej("forbidden_field" if rk in ("identity", "make_public", "is_public") else "unknown_field", f)
        out.pop(rk, None) if v is None else out.__setitem__(rk, _val(rk, v, live.get(rk) if live else None, f))
    return MappingProxyType(out)


def _carries(cur: _M, prev: _M, raw: object, hdr: bool = False) -> bool:
    rm: Final = _MAP.validate_python(raw) if isinstance(raw, Mapping) else {}
    return any(
        _carries(v, pv, rm.get(k, _UNSET), hdr or k == "extra_headers")
        if isinstance(v, Mapping) and isinstance(pv := prev[k], Mapping)
        else (rm.get(k, _UNSET) in (_UNSET, REDACTED_BY_LITELM_STRING) and (hdr or _MASKER.is_sensitive_key(k)))
        for k, v in cur.items()
        if k in prev
    )


def _check_dests(s: _S, lv: _S | None, m: Mapping[object, object], val: _V) -> None:
    def _d(x: _S) -> Mapping[str, str]:
        lp, cp = x.litellm_params or {}, x.agent_card_params or {}
        ps: Final = [(f"litellm_params.{k}", lp.get(k)) for k in _DEST_LP] + [("agent_card_params.url", cp.get("url"))]
        if isinstance(oa := lp.get("databricks_oauth"), Mapping):
            ps.append(("litellm_params.databricks_oauth.workspace_url", oa.get("workspace_url")))
        return MappingProxyType({k: v for k, v in ps if isinstance(v, str)})

    def _orig(u: str) -> tuple[str, str, int] | None:
        try:
            p, port = urlparse(u), urlparse(u).port
        except ValueError:
            return None
        if p.scheme in ("http", "https") and p.hostname and (p.username, p.password) == (None, None):
            return (p.scheme.lower(), p.hostname.lower().rstrip("."), port or (443 if p.scheme == "https" else 80))
        return None

    old_d: Final[Mapping[str, str]] = _d(lv) if lv is not None else MappingProxyType({})
    old_o, rh = {_orig(u) for u in old_d.values()}, getattr(litellm, "user_url_allowed_hosts", None)
    hosts: Final = _STR_LIST.validate_python(rh) if isinstance(rh, (list, tuple)) else []
    lsh, llp = (lv.static_headers, lv.litellm_params) if lv is not None else (None, None)
    inh: Final = lv is not None and (
        bool(s.extra_headers and "extra_headers" not in m)
        or bool(s.static_headers and lsh and _carries(s.static_headers, lsh, m.get("static_headers", _UNSET), True))
        or bool(s.litellm_params and llp and _carries(s.litellm_params, llp, m.get("litellm_params", _UNSET)))
    )
    for f, url in _d(s).items():
        if url != (old_url := old_d.get(f)):
            if (orig := _orig(url)) is None:
                raise _Rej("invalid_destination", f, "Invalid http(s) URL.")
            if getattr(litellm, "user_url_validation", True) and not is_url_destination_allowed_by_host(url, hosts):
                if is_local_host(orig[1]):
                    raise _Rej("invalid_destination", f, "Destination host is not allowed.")
                try:
                    ip = ip_address(orig[1])
                    eff = (ip.ipv4_mapped or ip) if isinstance(ip, IPv6Address) else ip
                    if not eff.is_global or eff.is_multicast or str(eff) == "168.63.129.16":
                        raise _Rej("invalid_destination", f, "Destination address is not allowed.")
                except ValueError:
                    pass
            if val is not None and (err := val(url)) is not None:
                raise _Rej("invalid_destination", f, err)
            if inh and ((orig != _orig(old_url)) if old_url is not None else (bool(old_o) and orig not in old_o)):
                raise _Rej("destination_incompatible", f, "Incompatible destination for inherited secrets.")


def _prepare(raw: object, live: _S | None, val: _V) -> _S | Refused:
    try:
        ed: Final = live is not None
        if not isinstance(raw, Mapping) or not (m := _MAP.validate_python(raw)):
            raise _Rej("empty_change" if isinstance(raw, Mapping) else "invalid_change", "change", "Invalid change.")
        forb: Final = FORBIDDEN_PROPOSAL_FIELDS | {"agent_name"} if ed else FORBIDDEN_PROPOSAL_FIELDS
        for k in sorted(m, key=str):
            if not isinstance(k, str) or k not in (_EF if ed else _EF | {"agent_name"}):
                raise _Rej("forbidden_field" if k in forb else "unknown_field", k if isinstance(k, str) else "change")
        base: Final = live if ed else ManagedAgentSnapshot(_str(m.get("agent_name"), "agent_name", empty=False))
        card: Final = _prep_card(m.get("agent_card_params", _UNSET), live.agent_card_params if ed else None, ed)
        lp: Final = _prep_lp(m.get("litellm_params", _UNSET), live.litellm_params if ed else None, ed)
        sr, er = m.get("static_headers", _UNSET), m.get("extra_headers", _UNSET)
        lsh, leh = (live.static_headers, live.extra_headers) if ed else (None, None)
        sh: Final = lsh if sr is _UNSET else (None if sr is None else _merge(sr, lsh, "static_headers", ed, None, True))
        eh: Final = leh if er is _UNSET else (None if er is None else _strs(er, "extra_headers"))
        snap: Final = replace(base, agent_card_params=card, litellm_params=lp, static_headers=sh, extra_headers=eh)
        _check_dests(snap, live, m, val)
        return se if (se := check_proposal_size(snap)) is not None else snap
    except _Rej as exc:
        return exc.refused


def prepare_create(intent: Mapping[str, object], *, destination_validator: _V = None) -> _S | Refused:
    return _prepare(intent, None, destination_validator)


def prepare_edit(live_snapshot: _S, intent: Mapping[str, object], *, destination_validator: _V = None) -> _S | Refused:
    return _prepare(intent, live_snapshot, destination_validator)
