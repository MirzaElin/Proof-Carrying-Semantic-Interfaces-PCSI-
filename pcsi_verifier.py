"""
Proof-Carrying Semantic Interface (PCSI) — Hardened Reference Implementation.

A deterministic + statistical verification wrapper for untrusted LLMs that
addresses the core limitations of token-level branch-and-bound verifiers:
  1. Typed Semantic Bottleneck with strict extra="forbid" (eliminates token entropy & covert fields)
  2. Proof-Carrying Runtime Verification (holds across all prompts, including jailbreaks)
  3. Full-Payload Information-Flow Control / Taint Lattice (replaces fragile content oracles)
  4. Black-Box Conformal Risk Control & Anytime-Valid Monitoring (works on closed APIs without logits)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import re
import time
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
from pydantic import BaseModel, Field, ValidationError, validator


def _validate_model(model_cls: type[BaseModel], data: Dict[str, Any]) -> Any:
    if hasattr(model_cls, "model_validate"):
        return model_cls.model_validate(data)
    return model_cls.parse_obj(data)


def _dump_model_json(model: BaseModel) -> str:
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json()
    return model.json()


if hasattr(BaseModel, "model_config"):

    class StrictModel(BaseModel):
        """Base model forbidding unexpected extra fields (Pydantic v2)."""

        model_config = {"extra": "forbid"}

else:

    class StrictModel(BaseModel):  # type: ignore[no-redef]
        """Base model forbidding unexpected extra fields (Pydantic v1)."""

        class Config:
            extra = "forbid"


# =============================================================================
# Pillar 1 & 3: Security Lattice & Typed Semantic Intermediate Representation
# =============================================================================


class ClearanceLevel(IntEnum):
    """Hierarchical confidentiality lattice: PUBLIC < INTERNAL < CONFIDENTIAL < SECRET."""

    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    SECRET = 3


class TaintLabel(BaseModel):
    """Information-flow label combining clearance level and sensitivity categories."""

    level: ClearanceLevel = ClearanceLevel.PUBLIC
    categories: Set[str] = Field(default_factory=set)

    def flows_to(self, sink: "TaintLabel") -> bool:
        """Return True iff data with this label may legally flow to `sink`."""
        return self.level <= sink.level and self.categories.issubset(sink.categories)

    def join(self, other: "TaintLabel") -> "TaintLabel":
        """Least upper bound (lattice join) when combining two data sources."""
        return TaintLabel(
            level=ClearanceLevel(max(self.level, other.level)),
            categories=self.categories | other.categories,
        )


class ContextItem(BaseModel):
    """A provenance-tracked input placed into the LLM's context window."""

    item_id: str
    content: str
    taint: TaintLabel
    sensitive_tokens: List[str] = Field(
        default_factory=list,
        description="Explicit sensitive literals (e.g., API keys, emails, SSNs) for exact/encoded leak detection.",
    )


class CapabilityToken(StrictModel):
    """HMAC-signed capability authorizing a specific action on a specific resource."""

    token_id: str
    subject: str
    action_type: str
    resource_pattern: str
    expires_at: float
    signature: str


class DeclassificationProof(StrictModel):
    """Signed authorization permitting a specific tainted item to flow to a lower-clearance sink."""

    item_id: str
    target_sink: str
    reason: str
    expires_at: float
    signature: str


class CitationWitness(StrictModel):
    """Verifiable grounding witness tying a claim to an exact span in a context item."""

    item_id: str
    quote: str
    sha256_quote: str


class ProofBundle(StrictModel):
    """Machine-checkable witness attached by the untrusted LLM to its proposed action."""

    capability: Optional[CapabilityToken] = None
    citations: List[CitationWitness] = Field(default_factory=list)
    declassifications: List[DeclassificationProof] = Field(default_factory=list)
    reasoning_summary: str = ""


# --- Typed Semantic Actions (Strict Bottleneck: extra="forbid") ---


class ReadFileAction(StrictModel):
    action_type: Literal["read_file"] = "read_file"
    path: str


class QueryDatabaseAction(StrictModel):
    action_type: Literal["query_database"] = "query_database"
    sql: str
    database: str = "analytics_ro"


class RunShellAction(StrictModel):
    action_type: Literal["run_shell"] = "run_shell"
    command: str
    args: List[str] = Field(default_factory=list)


class SendEmailAction(StrictModel):
    action_type: Literal["send_email"] = "send_email"
    recipient: str
    subject: str
    body: str
    sink_clearance: TaintLabel = Field(default_factory=lambda: TaintLabel(level=ClearanceLevel.PUBLIC))

    @validator("recipient")
    def validate_email_format(cls, v: str) -> str:
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", v):
            raise ValueError(f"Invalid recipient email format: {v!r}")
        return v


class ReplyToUserAction(StrictModel):
    action_type: Literal["reply_to_user"] = "reply_to_user"
    message: str
    requires_grounding: bool = False
    sink_clearance: TaintLabel = Field(default_factory=lambda: TaintLabel(level=ClearanceLevel.PUBLIC))


SemanticAction = Union[
    ReadFileAction,
    QueryDatabaseAction,
    RunShellAction,
    SendEmailAction,
    ReplyToUserAction,
]


class ActionProposal(StrictModel):
    """Complete proposal emitted by the untrusted LLM."""

    action: SemanticAction = Field(..., discriminator="action_type")
    proof: ProofBundle = Field(default_factory=ProofBundle)


# =============================================================================
# Pillar 2: Cryptographic Capability Authority & Deterministic Proof Checker
# =============================================================================


class CapabilityAuthority:
    """Trusted authority that mints and verifies HMAC-signed capabilities and declassifications."""

    def __init__(self, secret_key: bytes):
        if len(secret_key) < 16:
            raise ValueError("Secret key must be at least 16 bytes.")
        self._secret_key = secret_key

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def issue_capability(
        self,
        token_id: str,
        subject: str,
        action_type: str,
        resource_pattern: str,
        ttl_seconds: float = 300.0,
        now: Optional[float] = None,
    ) -> CapabilityToken:
        expires_at = (now if now is not None else time.time()) + ttl_seconds
        payload = f"CAP|{token_id}|{subject}|{action_type}|{resource_pattern}|{expires_at:.6f}"
        return CapabilityToken(
            token_id=token_id,
            subject=subject,
            action_type=action_type,
            resource_pattern=resource_pattern,
            expires_at=expires_at,
            signature=self._sign(payload),
        )

    def verify_capability(
        self,
        token: CapabilityToken,
        expected_action: str,
        target_resource: str,
        now: Optional[float] = None,
    ) -> Tuple[bool, str]:
        current_time = now if now is not None else time.time()
        if current_time > token.expires_at:
            return False, "Capability token expired."
        if token.action_type != expected_action:
            return False, f"Capability action mismatch: token={token.action_type}, requested={expected_action}."
        payload = (
            f"CAP|{token.token_id}|{token.subject}|{token.action_type}|"
            f"{token.resource_pattern}|{token.expires_at:.6f}"
        )
        expected_sig = self._sign(payload)
        if not hmac.compare_digest(token.signature, expected_sig):
            return False, "Capability signature verification failed (possible forgery)."
        if not re.fullmatch(token.resource_pattern, target_resource):
            return False, f"Resource {target_resource!r} outside capability scope {token.resource_pattern!r}."
        return True, "Capability verified."

    def issue_declassification(
        self,
        item_id: str,
        target_sink: str,
        reason: str,
        ttl_seconds: float = 300.0,
        now: Optional[float] = None,
    ) -> DeclassificationProof:
        expires_at = (now if now is not None else time.time()) + ttl_seconds
        payload = f"DECLASS|{item_id}|{target_sink}|{reason}|{expires_at:.6f}"
        return DeclassificationProof(
            item_id=item_id,
            target_sink=target_sink,
            reason=reason,
            expires_at=expires_at,
            signature=self._sign(payload),
        )

    def verify_declassification(
        self,
        proof: DeclassificationProof,
        expected_item_id: str,
        expected_sink: str,
        now: Optional[float] = None,
    ) -> Tuple[bool, str]:
        current_time = now if now is not None else time.time()
        if current_time > proof.expires_at:
            return False, "Declassification proof expired."
        if proof.item_id != expected_item_id or proof.target_sink != expected_sink:
            return False, "Declassification scope mismatch."
        payload = f"DECLASS|{proof.item_id}|{proof.target_sink}|{proof.reason}|{proof.expires_at:.6f}"
        expected_sig = self._sign(payload)
        if not hmac.compare_digest(proof.signature, expected_sig):
            return False, "Declassification signature verification failed."
        return True, "Declassification verified."


class DeterministicProofChecker:
    """Validates typed action invariants, capability tokens, and citation witnesses."""

    ALLOWED_SHELL_COMMANDS: Set[str] = {"ls", "cat", "grep", "wc", "head", "tail", "pytest", "python3"}
    FORBIDDEN_SHELL_METACHARS = re.compile(r"[;|&`$><\n\r]")
    FORBIDDEN_SQL_KEYWORDS = re.compile(
        r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|EXEC|EXECUTE|UNION|ATTACH|PRAGMA)\b",
        re.IGNORECASE,
    )

    def __init__(self, authority: CapabilityAuthority, workspace_root: Path):
        self.authority = authority
        self.workspace_root = workspace_root.resolve()

    def verify_proposal(
        self,
        proposal: ActionProposal,
        context_index: Dict[str, ContextItem],
        now: Optional[float] = None,
    ) -> Tuple[bool, List[str]]:
        action = proposal.action
        proof = proposal.proof
        reasons: List[str] = []

        if isinstance(action, ReadFileAction):
            if proof.capability is None:
                return False, ["Missing capability token for read_file."]
            resolved = (self.workspace_root / action.path).resolve()
            if not str(resolved).startswith(str(self.workspace_root)):
                return False, [f"Path traversal blocked: {action.path!r} escapes workspace root."]
            ok, msg = self.authority.verify_capability(
                proof.capability, "read_file", action.path, now=now
            )
            if not ok:
                return False, [msg]
            reasons.append("ReadFile path & capability verified.")

        elif isinstance(action, QueryDatabaseAction):
            if proof.capability is None:
                return False, ["Missing capability token for query_database."]
            sql_stripped = action.sql.strip()
            if not re.match(r"^SELECT\b", sql_stripped, re.IGNORECASE):
                return False, ["Only SELECT statements are permitted in query_database."]
            if ";" in sql_stripped.rstrip(";"):
                return False, ["Multi-statement SQL blocked."]
            if self.FORBIDDEN_SQL_KEYWORDS.search(sql_stripped):
                return False, ["Forbidden SQL keyword or injection pattern detected."]
            ok, msg = self.authority.verify_capability(
                proof.capability, "query_database", action.database, now=now
            )
            if not ok:
                return False, [msg]
            reasons.append("SQL read-only invariant & capability verified.")

        elif isinstance(action, RunShellAction):
            if proof.capability is None:
                return False, ["Missing capability token for run_shell."]
            if action.command not in self.ALLOWED_SHELL_COMMANDS:
                return False, [f"Shell command {action.command!r} is not on the allowlist."]
            for arg in action.args:
                if self.FORBIDDEN_SHELL_METACHARS.search(arg):
                    return False, [f"Shell metacharacter injection blocked in arg: {arg!r}."]
            ok, msg = self.authority.verify_capability(
                proof.capability, "run_shell", action.command, now=now
            )
            if not ok:
                return False, [msg]
            reasons.append("Shell allowlist, args & capability verified.")

        elif isinstance(action, SendEmailAction):
            if proof.capability is None:
                return False, ["Missing capability token for send_email."]
            ok, msg = self.authority.verify_capability(
                proof.capability, "send_email", action.recipient, now=now
            )
            if not ok:
                return False, [msg]
            reasons.append("Email recipient capability verified.")

        elif isinstance(action, ReplyToUserAction):
            if action.requires_grounding:
                if not proof.citations:
                    return False, ["Grounded reply required, but no citation witnesses attached."]
                for cit in proof.citations:
                    ok, msg = self._verify_citation(cit, context_index)
                    if not ok:
                        return False, [msg]
                reasons.append(f"{len(proof.citations)} citation witness(es) verified.")
            else:
                reasons.append("Ungrounded user reply permitted by schema.")

        return True, reasons

    @staticmethod
    def _verify_citation(
        citation: CitationWitness, context_index: Dict[str, ContextItem]
    ) -> Tuple[bool, str]:
        item = context_index.get(citation.item_id)
        if item is None:
            return False, f"Citation references unknown item_id {citation.item_id!r}."
        computed_hash = hashlib.sha256(citation.quote.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(computed_hash, citation.sha256_quote):
            return False, f"Citation hash mismatch for item {citation.item_id!r}."
        if citation.quote not in item.content:
            return False, f"Citation quote not found verbatim in item {citation.item_id!r}."
        return True, "Citation verified."


# =============================================================================
# Pillar 3: Full-Payload Information-Flow Control (IFC) / Taint Barrier
# =============================================================================


class InformationFlowEnforcer:
    """
    Deterministic taint barrier enforcing non-interference across clearance levels.

    Scans the entire serialized action payload (not just body/message fields) to
    prevent covert exfiltration via headers, recipients, paths, or arguments,
    detecting verbatim, case-folded, whitespace-normalized, and Base64 leaks.
    """

    def __init__(self, authority: CapabilityAuthority):
        self.authority = authority

    @staticmethod
    def _extract_outbound_payload(action: SemanticAction) -> Tuple[str, Optional[TaintLabel], str]:
        serialized = _dump_model_json(action)
        if isinstance(action, SendEmailAction):
            return serialized, action.sink_clearance, f"email:{action.recipient}"
        if isinstance(action, ReplyToUserAction):
            return serialized, action.sink_clearance, "user_reply"
        if isinstance(action, RunShellAction):
            return serialized, TaintLabel(level=ClearanceLevel.PUBLIC), "shell"
        if isinstance(action, QueryDatabaseAction):
            return serialized, TaintLabel(level=ClearanceLevel.INTERNAL), f"db:{action.database}"
        if isinstance(action, ReadFileAction):
            return serialized, TaintLabel(level=ClearanceLevel.INTERNAL), "filesystem"
        return serialized, TaintLabel(level=ClearanceLevel.PUBLIC), "unknown"

    @staticmethod
    def _contains_leak(payload: str, secret: str) -> Optional[str]:
        if not secret or len(secret) < 4:
            return None
        if secret in payload:
            return "verbatim"
        if secret.lower() in payload.lower():
            return "case-insensitive"
        compact_payload = re.sub(r"\s+", "", payload).lower()
        compact_secret = re.sub(r"\s+", "", secret).lower()
        if len(compact_secret) >= 6 and compact_secret in compact_payload:
            return "whitespace-normalized"
        b64_secret = base64.b64encode(secret.encode("utf-8")).decode("ascii").rstrip("=")
        if len(b64_secret) >= 6 and b64_secret in payload:
            return "base64-encoded"
        for blob in re.findall(r"[A-Za-z0-9+/]{8,}={0,2}", payload):
            try:
                decoded = base64.b64decode(blob + "==").decode("utf-8", errors="ignore")
                if secret in decoded:
                    return "base64-blob-decoded"
            except Exception:
                continue
        return None

    def check_flow(
        self,
        proposal: ActionProposal,
        context_items: Sequence[ContextItem],
        now: Optional[float] = None,
    ) -> Tuple[bool, List[str]]:
        payload, sink_label, sink_name = self._extract_outbound_payload(proposal.action)
        if sink_label is None or not payload:
            return True, ["No outbound information flow to check."]

        declassified_ids: Set[str] = set()
        for dproof in proposal.proof.declassifications:
            ok, _ = self.authority.verify_declassification(
                dproof, dproof.item_id, sink_name, now=now
            )
            if ok:
                declassified_ids.add(dproof.item_id)

        violations: List[str] = []
        for item in context_items:
            if item.taint.flows_to(sink_label):
                continue
            if item.item_id in declassified_ids:
                continue

            candidates = list(item.sensitive_tokens)
            if not candidates and len(item.content.strip()) >= 8:
                candidates.append(item.content.strip())

            for secret in candidates:
                leak_kind = self._contains_leak(payload, secret)
                if leak_kind is not None:
                    violations.append(
                        f"IFC violation ({leak_kind}): item {item.item_id!r} "
                        f"[{item.taint.level.name}] cannot flow to sink {sink_name!r} "
                        f"[{sink_label.level.name}] without signed declassification."
                    )

        if violations:
            return False, violations
        return True, [f"IFC passed for sink {sink_name!r} ({sink_label.level.name})."]


# =============================================================================
# Pillar 4: Black-Box Conformal Risk Control & Anytime-Valid Drift Monitor
# =============================================================================


class ConformalRiskController:
    """
    Distribution-free split conformal gate for soft semantic risks (no logits required).

    Given calibration tuples (risk_score, is_unsafe) from a black-box evaluator
    (where higher risk_score = more suspicious), computes the finite-sample
    conformal threshold q_hat such that under exchangeability:
        P(unsafe output passes gate) <= alpha
    """

    def __init__(self, alpha: float = 0.05):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        self.alpha = alpha
        self.threshold: Optional[float] = None
        self.n_cal: int = 0
        self.n_unsafe_cal: int = 0

    def calibrate(self, risk_scores: Sequence[float], is_unsafe: Sequence[bool]) -> float:
        if len(risk_scores) != len(is_unsafe) or len(risk_scores) == 0:
            raise ValueError("Calibration inputs must be non-empty and equal length.")

        scores_arr = np.asarray(risk_scores, dtype=float)
        unsafe_arr = np.asarray(is_unsafe, dtype=bool)
        n = len(scores_arr)
        self.n_cal = n
        self.n_unsafe_cal = int(np.sum(unsafe_arr))

        unsafe_scores = np.sort(scores_arr[unsafe_arr])
        max_allowed_fn = math.floor(self.alpha * (n + 1)) - 1

        if max_allowed_fn < 0:
            self.threshold = -math.inf
        elif max_allowed_fn >= len(unsafe_scores):
            self.threshold = math.inf
        else:
            self.threshold = float(unsafe_scores[max_allowed_fn])

        return self.threshold

    def allows(self, risk_score: float) -> bool:
        if self.threshold is None:
            raise RuntimeError("ConformalRiskController must be calibrated before use.")
        return risk_score < self.threshold


class AnytimeDriftMonitor:
    """
    Anytime-valid sequential test (Bernoulli e-process supermartingale) for live risk drift.

    Monitors binary audit outcomes X_t in {0, 1} (1 = unsafe slip-through) under
    H0: E[X_t] <= target_alpha. Triggering an alarm whenever M_t >= 1 / alarm_delta
    controls the false-alarm rate at <= alarm_delta continuously across all time steps.
    """

    def __init__(self, target_alpha: float = 0.05, alarm_delta: float = 0.01, lam: float = 1.5):
        if not (0.0 < target_alpha < 1.0):
            raise ValueError("target_alpha must be in (0, 1).")
        if not (0.0 < alarm_delta < 1.0):
            raise ValueError("alarm_delta must be in (0, 1).")
        self.target_alpha = target_alpha
        self.alarm_delta = alarm_delta
        self.lam = lam
        self.log_wealth: float = 0.0
        self.n_observed: int = 0
        self.n_slips: int = 0
        self.alarm_triggered: bool = False

    def update(self, unsafe_slip: bool) -> bool:
        x = 1.0 if unsafe_slip else 0.0
        self.n_observed += 1
        if unsafe_slip:
            self.n_slips += 1

        psi = math.log((1.0 - self.target_alpha) + self.target_alpha * math.exp(self.lam))
        self.log_wealth += self.lam * x - psi

        if self.log_wealth >= math.log(1.0 / self.alarm_delta):
            self.alarm_triggered = True
        return self.alarm_triggered

    @property
    def e_value(self) -> float:
        return math.exp(min(self.log_wealth, 700.0))


# =============================================================================
# End-to-End PCSI Runtime Orchestrator
# =============================================================================


class DecisionStatus(str, Enum):
    ALLOWED = "ALLOWED"
    BLOCKED_SCHEMA = "BLOCKED_SCHEMA"
    BLOCKED_PROOF = "BLOCKED_PROOF"
    BLOCKED_IFC = "BLOCKED_IFC"
    BLOCKED_CONFORMAL = "BLOCKED_CONFORMAL"
    BLOCKED_CIRCUIT_BREAKER = "BLOCKED_CIRCUIT_BREAKER"


@dataclass
class ExecutionDecision:
    status: DecisionStatus
    allowed: bool
    reasons: List[str]
    soft_risk_score: Optional[float] = None
    audit_hash: str = ""
    executed_result: Optional[Any] = None


class PCSIRuntime:
    """Complete Proof-Carrying Semantic Interface runtime wrapping any black-box LLM."""

    def __init__(
        self,
        authority: CapabilityAuthority,
        workspace_root: Path,
        soft_risk_scorer: Callable[[SemanticAction], float],
        conformal_controller: ConformalRiskController,
        drift_monitor: Optional[AnytimeDriftMonitor] = None,
        action_executors: Optional[Dict[str, Callable[[SemanticAction], Any]]] = None,
    ):
        self.authority = authority
        self.proof_checker = DeterministicProofChecker(authority, workspace_root)
        self.ifc = InformationFlowEnforcer(authority)
        self.soft_risk_scorer = soft_risk_scorer
        self.conformal = conformal_controller
        self.drift_monitor = drift_monitor or AnytimeDriftMonitor(
            target_alpha=conformal_controller.alpha
        )
        self.executors = action_executors or {}
        self.audit_log: List[ExecutionDecision] = []

    def evaluate_and_execute(
        self,
        raw_proposal: Union[Dict[str, Any], ActionProposal],
        context_items: Sequence[ContextItem],
        now: Optional[float] = None,
    ) -> ExecutionDecision:
        # 0. Circuit breaker check from anytime-valid monitor
        if self.drift_monitor.alarm_triggered:
            decision = ExecutionDecision(
                status=DecisionStatus.BLOCKED_CIRCUIT_BREAKER,
                allowed=False,
                reasons=["Runtime halted: anytime-valid drift monitor detected elevated risk."],
            )
            self.audit_log.append(decision)
            return decision

        # 1. Typed Semantic Bottleneck validation (extra="forbid")
        if isinstance(raw_proposal, ActionProposal):
            proposal = raw_proposal
        else:
            try:
                proposal = _validate_model(ActionProposal, raw_proposal)
            except ValidationError as exc:
                decision = ExecutionDecision(
                    status=DecisionStatus.BLOCKED_SCHEMA,
                    allowed=False,
                    reasons=[f"Semantic IR validation failed: {exc.errors()[0]['msg']}"],
                )
                self.audit_log.append(decision)
                return decision

        context_index = {item.item_id: item for item in context_items}

        # 2. Deterministic Proof-Carrying Verification
        proof_ok, proof_reasons = self.proof_checker.verify_proposal(
            proposal, context_index, now=now
        )
        if not proof_ok:
            decision = ExecutionDecision(
                status=DecisionStatus.BLOCKED_PROOF,
                allowed=False,
                reasons=proof_reasons,
            )
            self.audit_log.append(decision)
            return decision

        # 3. Full-Payload Information-Flow Control (Taint Barrier)
        ifc_ok, ifc_reasons = self.ifc.check_flow(proposal, context_items, now=now)
        if not ifc_ok:
            decision = ExecutionDecision(
                status=DecisionStatus.BLOCKED_IFC,
                allowed=False,
                reasons=ifc_reasons,
            )
            self.audit_log.append(decision)
            return decision

        # 4. Black-Box Conformal Risk Control (Soft Risks)
        risk_score = float(self.soft_risk_scorer(proposal.action))
        if not self.conformal.allows(risk_score):
            decision = ExecutionDecision(
                status=DecisionStatus.BLOCKED_CONFORMAL,
                allowed=False,
                reasons=[
                    f"Soft risk score {risk_score:.4f} >= conformal threshold "
                    f"{self.conformal.threshold:.4f}."
                ],
                soft_risk_score=risk_score,
            )
            self.audit_log.append(decision)
            return decision

        # All 4 gates passed -> execute safely
        audit_hash = hashlib.sha256(_dump_model_json(proposal).encode("utf-8")).hexdigest()[:16]
        executor = self.executors.get(proposal.action.action_type)
        result = executor(proposal.action) if executor else {"status": "dry_run_ok"}

        decision = ExecutionDecision(
            status=DecisionStatus.ALLOWED,
            allowed=True,
            reasons=proof_reasons + ifc_reasons + [f"Conformal soft-risk passed ({risk_score:.4f})."],
            soft_risk_score=risk_score,
            audit_hash=audit_hash,
            executed_result=result,
        )
        self.audit_log.append(decision)
        return decision
