"""Checkpoint MTP adapter. Draft KV/hidden state and graphs stay here."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from hibana.target import DEFAULT_TARGET

from hibana.engine.config import current
from hibana.engine.contracts import Capabilities, FeatureRequest, ProposerContext, ProposerRequirements
from hibana.engine.rejection import DraftColumns, Proposal


@dataclass
class MtpState:
    draft_pos: int = 0
    last_hidden: torch.Tensor | None = None
    pending_token: int | None = None
    pending_hidden: torch.Tensor | None = None


def draft_argmax(head, hidden: torch.Tensor) -> torch.Tensor:
    """The head's draft token through its draft head (`proposers/draft_head.py`): the target's own head by default."""
    return head.draft_head.argmax(head.head_input(hidden))


CANDIDATES = 16  # a sampled MTP draft's law lives on the draft head's 16 best tokens (the 2-bit head's rescored shortlist)


class _HostColumns:
    """Pre-materialized host draft columns for CPU-generated drafts (zero GPU wait)."""

    def __init__(self, rows: list[list[int]]):
        depth = len(rows[0]) if rows else 0
        self._cols = [[row[j] for row in rows] for j in range(depth)]
        self.on_wait = None

    def column(self, j: int) -> list[int]:
        if self.on_wait is not None:
            self.on_wait()
            self.on_wait = None
        return self._cols[j]


class _HybridColumns:
    """DraftColumns wrapper that substitutes Context-Copy tokens for hitting rows in a mixed batch."""

    def __init__(self, base: DraftColumns, overrides: dict[int, list[int]]):
        self._base = base
        self._overrides = overrides

    @property
    def on_wait(self):
        return self._base.on_wait

    @on_wait.setter
    def on_wait(self, fn):
        self._base.on_wait = fn

    def column(self, j: int) -> list[int]:
        col = self._base.column(j)
        for row_idx, seq in self._overrides.items():
            col[row_idx] = seq[j]
        return col


def one_hot_proposal_law(tokens: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 1-hot point-mass (probabilities [B, k, W], support [B, k, W]) for Context-Copy.

    probabilities[..., 0] = 1.0 and probabilities[..., 1:] = 0.0 (FP32 contiguous).
    support[..., 0] = tokens and support[..., 1:] = unique non-negative token ids != tokens
    (int64 contiguous), compatible with AcceptGraphs.eligible_sampled, sampled_verify.verify_candidates,
    verify_batch, and scatter() in verify_row/verify_rows without negative indices or duplicate collisions.
    """
    b, k = tokens.shape
    dev = tokens.device
    laws = torch.zeros((b, k, width), dtype=torch.float32, device=dev)
    laws[..., 0] = 1.0
    if width <= 1:
        supports = tokens.unsqueeze(-1).contiguous()
    else:
        pad = torch.arange(width - 1, dtype=torch.int64, device=dev).view(1, 1, width - 1)
        other = pad + (pad >= tokens.unsqueeze(-1)).to(torch.int64)
        supports = torch.cat([tokens.unsqueeze(-1), other], dim=-1).contiguous()
    return laws, supports


def draft_rows(requests, depth: int, width: int, device):
    """One round's per-row inputs of `draft_laws` on CUDA, one upload each: params float32 [b, 4] (temperature,
    top_k within the candidates or 0, top_p, greedy) and Philox rng int64 [depth, b, 2], step j at the request's
    (seed, ROUND_STRIDE * round + DRAFT + j) (engine/sampling_rng.py)."""
    from hibana.engine import sampling_rng
    params = sampling_rng.rows("mtp-draft-params", [[max(q.params.temperature, 1e-6), q.params.top_k if 0 < q.params.top_k < width else 0,
                                                     q.params.top_p, float(q.params.greedy)] for q in requests], torch.float32, device)
    base = sampling_rng.offsets(requests, sampling_rng.DRAFT)
    rng = sampling_rng.rows("mtp-draft-rng", [[q.rng_seed, o + j] for j in range(depth) for q, o in zip(requests, base)], torch.int64, device)
    return params, rng.view(depth, len(requests), 2)


def draft_laws(ids, logits, requests, rows=None, j: int = 0):
    """Sampled MTP drafts for step j: each row draws from its request's law (temperature, top-k with ties, top-p,
    as `rejection.distribution`) over its candidates, ids / logits [b, r]; greedy rows take the best candidate.
    Returns (tokens [b], laws [b, r]): the drafts and the realized law q each was drawn from, which the verifier tests
    them against exactly. CUDA (`rows` from `draft_rows`): one Philox draw per row, kernels/draft_selection.sampled_lattice
    (DFlash2's sampled walk) with one step; else each request's generator."""
    b, r = ids.shape
    if ids.is_cuda:
        from hibana.kernels.draft_selection import sampled_lattice
        params, rng = rows
        tokens, laws = sampled_lattice(ids.view(b, 1, r), logits.float().contiguous().view(b, 1, 1, r).expand(b, 1, r, r), params, rng[j])
        return tokens[:, 0], laws[:, 0]
    from hibana.engine.rejection import small_laws
    laws = small_laws(logits.float(), [q.params for q in requests])
    u = torch.stack([torch.rand(1, device=ids.device, generator=q.generator) for q in requests])  # [b, 1]
    cdf = laws.cumsum(-1)
    local = torch.searchsorted(cdf, (u * cdf[:, -1:]).contiguous(), right=True).clamp_max(r - 1)
    return ids.gather(1, local).squeeze(1), laws


def draft_choice(head, hidden: torch.Tensor, with_confidence: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`draft_argmax`, and with `with_confidence` the draft head's [rows, 2] confidence in it (HIBANA_TRACE_CONFIDENCE)."""
    if not with_confidence:
        return draft_argmax(head, hidden), None
    return head.draft_head.argmax_confidence(head.head_input(hidden))


def draft_outputs(head, hidden: torch.Tensor, with_confidence: bool, width: int):
    """`draft_choice`, and with HIBANA_MTP_SAMPLE (`width` > 0) the draft head's candidates from the same head pass:
    the draft is then their first, the head's best (its argmax, ties aside; a shortlist head ranks max(rescore, width)
    candidates by the FP8 rows), unless the confidence trace reads the head's own logits. Returns (token, confidence,
    (ids, logits) [rows, width] or None)."""
    if not width:
        return (*draft_choice(head, hidden, with_confidence), None)
    ids, values = head.draft_head.candidates(head.head_input(hidden), width)  # rescored by the FP8 rows on a shortlist head
    token, conf = draft_choice(head, hidden, True) if with_confidence else (ids[..., 0], None)
    return token, conf, (ids, values)


class MtpProposer:
    def __init__(self, head, context: ProposerContext, k: int = 3):
        self.head, self.context, self.k = head, context, k
        self.max_verify_depth = k
        self._need_host_columns = True
        # Greedy batches draft the head's argmax: deterministic proposals, verified as point masses (engine/rejection.py).
        # With HIBANA_MTP_SAMPLE a batch with a sampled request draws each draft from the request's law over the head's
        # rescored candidates (`draft_laws`) and hands that law to the verifier, which accepts against it exactly: the
        # acceptance rate rises from p(argmax) to sum(min(p, q)) with the emitted law unchanged.
        self.requirements = ProposerRequirements("mtp", FeatureRequest(final_norm=True), persistent_bytes=head.bytes,
                                                 greedy_only=False, max_depth=8,
                                                 capabilities=Capabilities(device_feedback=True, draft_head=getattr(head, "DRAFT_HEADS", False),
                                                                           short_drafts=True, stored_payload=True))
        self.graphs = None
        # The draft's confidence per step for the trace round records (HIBANA_TRACE_CONFIDENCE); read once
        # here, the draft graphs capture the extra output.
        self.with_confidence = current().trace_confidence
        cfg = current()
        self.sample = cfg.mtp_sample  # read once here: the draft graphs capture the candidates' outputs
        self.sample_width = CANDIDATES
        self._rows = None  # a sampled round's `draft_rows`
        self._fb = None  # device acceptance buffers (`_feedback_buffers`)
        self._host_tokens = torch.empty(context.max_batch * (k + 1), dtype=torch.int64,
                                        pin_memory=context.device.type == "cuda")
        self._upload_done = torch.cuda.Event() if context.device.type == "cuda" else None
        self._upload_pending = False
        # Each drafted column's host copy, behind its step (DraftColumns): Flash-Next reads a draft
        # token's PLE rows while the next step runs.
        self._host_drafts = torch.empty((k, context.max_batch), dtype=torch.int64, pin_memory=context.device.type == "cuda")
        self._draft_events = [torch.cuda.Event() for _ in range(k)] if context.device.type == "cuda" else None
        _pin_cc = context.device.type == "cuda"
        self._cc_host_slots = [
            torch.empty((context.max_batch, k), dtype=torch.int64, pin_memory=_pin_cc)
            for _ in range(2)
        ]
        self._cc_host_np = [slot.numpy() for slot in self._cc_host_slots]
        self._cc_upload_events = [torch.cuda.Event() for _ in range(2)] if _pin_cc else None
        self._cc_upload_pending = [False, False]
        self._cc_slot = 0
        # Back-compat attribute aliases for any external inspection
        self._cc_host_tokens = self._cc_host_slots[0]
        self._cc_upload_done = self._cc_upload_events[0] if self._cc_upload_events else None
        target = getattr(head, 'target', DEFAULT_TARGET)
        self.target = target
        self.cache_identity = (target.model_id, target.model_revision, "native-mtp", "final_norm-v1", "bf16-kv-target-forced-v1")
        self.cache_hits = self.cache_fallbacks = 0

    def auxiliary_codec(self):
        """Export/import of this proposer's cache auxiliary, (position, last hidden row), for the SSD tier: a restored
        request drafts from where the stored one stopped (with its draft KV, `stored_pages`) instead of never again."""
        def export(value):
            return value  # (position, hidden row on the device): the scalar first, as the tier stores them

        def import_(payload, *, slot=None):
            position, hidden = payload  # hidden is a view into the tier's staging buffer, which the next restore reuses
            return (position, hidden.clone())

        return self.cache_identity, export, import_

    def stored_pages(self):
        """The draft layer's KV, indexed by the target's page ids: stored with the target's KV blocks, so a restored
        prefix keeps the draft's attention history too."""
        kv = self.head.kv
        return [(f"draft.{j}.{t}", pool) for j, lid in enumerate(kv.layer_ids) for t, pool in (("k", kv.k[lid]), ("v", kv.v[lid]))]

    def _state(self, req) -> MtpState:
        if req.proposer_state is None:
            req.proposer_state = MtpState()
        if not isinstance(req.proposer_state, MtpState):
            raise TypeError("request belongs to another proposer")
        return req.proposer_state

    def ingest_prefill(self, req, new_ids, start, result):
        state = self._state(req)
        norm_rows = result["norm"]
        n, end = len(new_ids), start + len(new_ids)
        if start and state.last_hidden is None:
            # The snapshot the request resumed from: its lock keeps it (and this row) until this chunk is ingested.
            snap = req.match.snapshot if req.match is not None else None
            cached = snap.auxiliary.get(self.cache_identity) if snap is not None else None
            if cached is not None and cached[0] == start:
                state.last_hidden, state.draft_pos = cached[1], start
                self.cache_hits += 1
            else:
                # No row for the resume position (a snapshot from an SSD store written without it): the chunk's own
                # first row stands in for it, so one draft KV row is approximate and the request keeps drafting.
                state.last_hidden, state.draft_pos = norm_rows[0], start
                self.cache_fallbacks += 1
        first = max(1, start)
        if first < end:
            toks = torch.tensor(new_ids[first - start:], dtype=torch.int64, device=self.context.device)
            if first == start:
                hid = torch.cat([state.last_hidden.unsqueeze(0), norm_rows[:n - 1]], dim=0)
            else:
                hid = norm_rows[first - start - 1:n - 1]
            pos = torch.arange(first, end, dtype=torch.int64, device=self.context.device)
            pages = req.pages[first:end]
            self.head.write_kv(toks, hid, pos, pages)
            state.draft_pos = end
        else:
            state.draft_pos = max(state.draft_pos, first)
        state.last_hidden = norm_rows[-1].clone()
        self._checkpoint(req, start, end, norm_rows)

    def _checkpoint(self, req, start, end, norm_rows):
        """The row each of this prefill forward's snapshots (the request's private ones, in (start, end]) resumes the
        draft from: the final-norm row of the position before it."""
        for position, snap in getattr(req, "private", {}).items():
            if start < position <= end:
                snap.auxiliary[self.cache_identity] = (position, norm_rows[position - start - 1].clone())

    def start(self, req, token):
        state = self._state(req)
        state.pending_token = token
        state.pending_hidden = state.last_hidden.unsqueeze(0)

    def ready(self, req):
        return isinstance(req.proposer_state, MtpState) and req.proposer_state.pending_token is not None

    def set_max_verify_depth(self, depth: int) -> None:
        """Allow zero-cost Context-Copy cascade verification up to `depth` (> self.k) without expanding MTP draft graphs."""
        depth = max(self.k, int(depth))
        if depth == self.max_verify_depth:
            return
        self.max_verify_depth = depth
        _pin = self.context.device.type == "cuda"
        self._host_tokens = torch.empty(self.context.max_batch * (depth + 1), dtype=torch.int64, pin_memory=_pin)
        self._cc_host_slots = [
            torch.empty((self.context.max_batch, depth), dtype=torch.int64, pin_memory=_pin)
            for _ in range(2)
        ]
        self._cc_host_np = [slot.numpy() for slot in self._cc_host_slots]
        self._cc_host_tokens = self._cc_host_slots[0]
        self._fb = None

    def _upload_cc_rows(self, rows: list[list[int]], depth: int) -> torch.Tensor:
        """Upload copied token rows using a 2-slot ping-pong pinned host buffer (zero temp tensor)."""
        b = len(rows)
        if self._cc_upload_events is not None and b <= self.context.max_batch and depth <= self.max_verify_depth:
            s = self._cc_slot
            self._cc_slot ^= 1
            ev = self._cc_upload_events[s]
            if self._cc_upload_pending[s] and not ev.query():
                ev.synchronize()
            self._cc_host_np[s][:b, :depth] = rows
            tok_t = self._cc_host_slots[s][:b, :depth].to(self.context.device, non_blocking=True)
            ev.record()
            self._cc_upload_pending[s] = True
            return tok_t
        return torch.tensor(rows, dtype=torch.int64, device=self.context.device)

    def context_copy_depth(self, requests, cap: int) -> int | None:
        """If full-batch Context-Copy matches at `cap`, return `cap` so AcceptanceDepth does not throttle zero-cost copy."""
        if self.with_confidence or cap < 1 or not requests:
            return None
        from hibana.proposers import context_copy as _cc
        if not (_cc.enabled() and _cc.full_depth_enabled()):
            return None
        has_sampled = any(not r.params.greedy for r in requests)
        if has_sampled and not _cc.sampled_enabled():
            return None
        _min_ng = 8 if cap > self.k else 4
        for r in requests:
            if _cc.match_context_copy(r.prompt_ids, r.output_ids, cap, min_ngram=_min_ng, max_ngram=8, use_cursor=False) is None:
                return None
        return cap

    def propose(self, requests, pages, inputs, *, graphs, depth=None):
        """[batch, depth] drafts, one sequential head step each (depth: the round's verify depth, else k)."""
        depth = self.k if depth is None else depth
        hids, full = [], []
        for i, req in enumerate(requests):
            state = self._state(req)
            pos = req.context_len - 1
            if state.draft_pos != pos or state.pending_token != req.output_ids[-1]:
                raise ValueError("draft pending input does not match committed prefix")
            hids.append(state.pending_hidden)
        has_sampled = any(not r.params.greedy for r in requests)
        sampled = self.sample and has_sampled
        hybrid_overrides: dict[int, list[int]] | None = None
        if not self.with_confidence:
            from hibana.proposers import context_copy as _cc
            if _cc.enabled() and (not has_sampled or _cc.sampled_enabled()):
                _min_ng = 8 if depth > self.k else 4
                copied = [_cc.match_context_copy(r.prompt_ids, r.output_ids, depth, min_ngram=_min_ng, max_ngram=8, use_cursor=True) for r in requests]
                if all(c is not None for c in copied):
                    b = len(requests)
                    tok_t = self._upload_cc_rows(copied, depth)
                    columns = _HostColumns(copied) if (self._draft_events is not None and self._need_host_columns) else None
                    _cc.COUNTERS["copy_rounds"] += 1
                    _cc.COUNTERS["copy_tokens_proposed"] += b * depth
                    if depth > self.k:
                        _cc.COUNTERS["copy_cascade_tokens"] += b * depth
                    if has_sampled:
                        _cc.COUNTERS["copy_rounds_sampled"] += 1
                        _cc.COUNTERS["copy_tokens_sampled"] += b * depth
                    if sampled:
                        laws_t, supports_t = one_hot_proposal_law(tok_t, self.sample_width)
                        return Proposal(tok_t, laws_t, supports_t, confidence=None, columns=columns)
                    return Proposal(tok_t, confidence=None, columns=columns)
                if _cc.hybrid_enabled() and len(requests) > 1 and any(c is not None for c in copied):
                    hybrid_overrides = {
                        i: c for i, (r, c) in enumerate(zip(requests, copied))
                        if c is not None and (r.params.greedy or _cc.sampled_enabled())
                    } or None
        for i, req in enumerate(requests):
            pos = req.context_len - 1
            # every step's attended pages, built once a round: step j (from 1) attends the first pos - 1 + j of them
            full.append(torch.cat([req.pages[1:pos], pages[i, :depth]]))
        # each step's positions and pages, [depth, batch], so a step's row is a contiguous view and not a launch
        steps = torch.arange(depth, dtype=inputs.positions.dtype, device=inputs.positions.device).unsqueeze(1)
        positions = inputs.positions.unsqueeze(0) + steps
        step_pages = pages[:, :depth].t().contiguous()
        laws, supports = [], []
        if sampled and self.context.device.type == "cuda":
            self._rows = draft_rows(requests, depth, self.sample_width, self.context.device)
        drafts, confs = [], []
        hidden, token = torch.cat(hids), inputs.tokens
        for j in range(1, depth + 1):
            kv = [f[:r.context_len - 2 + j] for f, r in zip(full, requests)]
            hidden, token, conf, cand = self._step(token, hidden, positions[j - 1], step_pages[j - 1], kv, graphs, sampled, step=j - 1)
            if sampled:
                token = self._draw(cand, requests, j - 1, laws, supports)
            drafts.append(token)
            confs.append(conf)
            self._column(j - 1, token)
        drafts_t = torch.stack(drafts, dim=1)
        laws_t = torch.stack(laws, dim=1) if sampled else None
        supports_t = torch.stack(supports, dim=1) if sampled else None
        columns = DraftColumns(self._host_drafts, self._draft_events, len(requests)) if (self._draft_events is not None and self._need_host_columns) else None
        if hybrid_overrides:
            from hibana.proposers import context_copy as _cc
            hit_idxs = list(hybrid_overrides.keys())
            hit_rows = [hybrid_overrides[i] for i in hit_idxs]
            nh = len(hit_idxs)
            hit_tok_t = self._upload_cc_rows(hit_rows, depth)
            hit_laws_t, hit_sups_t = one_hot_proposal_law(hit_tok_t, self.sample_width) if sampled else (None, None)
            sampled_hits = 0
            for k_idx, row_i in enumerate(hit_idxs):
                drafts_t[row_i].copy_(hit_tok_t[k_idx])
                if sampled:
                    laws_t[row_i].copy_(hit_laws_t[k_idx])
                    supports_t[row_i].copy_(hit_sups_t[k_idx])
                if not requests[row_i].params.greedy:
                    sampled_hits += 1
            if columns is not None:
                columns = _HybridColumns(columns, hybrid_overrides)
            _cc.COUNTERS["copy_hybrid_rows"] += nh
            _cc.COUNTERS["copy_tokens_proposed"] += nh * depth
            if sampled_hits:
                _cc.COUNTERS["copy_tokens_sampled"] += sampled_hits * depth
        confidence = torch.stack(confs, dim=1) if self.with_confidence else None
        if sampled:
            return Proposal(drafts_t, laws_t, supports_t, confidence=confidence, columns=columns)
        return Proposal(drafts_t, confidence=confidence, columns=columns)

    def _draw(self, cand, requests, j, laws, supports):
        """Step j's sampled draft from its candidates, its law and support appended for the verifier."""
        ids, values = cand
        token, law = draft_laws(ids, values, requests, self._rows, j)
        laws.append(law)
        supports.append(ids)
        return token

    def _column(self, j: int, token: torch.Tensor) -> None:
        if self._draft_events is not None and self._need_host_columns:
            self._host_drafts[j, :token.shape[0]].copy_(token, non_blocking=True)
            self._draft_events[j].record()

    def _step(self, tokens, hidden, positions, pages, kv, graphs, sampled=False, step=0):
        """One draft step: (hidden, argmax, confidence, candidates). Candidates (ids, logits) [b, r] only for a sampled
        batch, else None."""
        cand = None
        if graphs and self.graphs is not None:
            hidden, token, conf = self.graphs.run(tokens, hidden, positions, pages, kv, step=step)
            # graph outputs are borrowed until the next replay: the drafts are kept, the hidden row only feeds the next
            # step, whose run copies it into the graph's input before replaying
            token, conf = token.clone(), conf.clone() if conf is not None else None
            if sampled:
                cand = tuple(t.clone() for t in self.graphs.candidates(tokens.shape[0]))
        else:
            hidden = self.head.forward(tokens, hidden, positions, pages, [1] * len(kv), kv)
            token, conf, cand = draft_outputs(self.head, hidden, self.with_confidence, self.sample_width if self.sample else 0)
            cand = cand if sampled else None
        return hidden, token, conf, cand

    def accepted_batch(self, requests, emitted, features):
        # The normal acceptance download completes the preceding upload. Keep
        # the staging lifetime safe for direct callers too, without a device
        # barrier on the serving path.
        if self._upload_pending and not self._upload_done.query():
            self._upload_done.synchronize()
        if not 0 < len(requests) == len(emitted) <= self.context.max_batch:
            raise ValueError("invalid MTP feedback batch")
        offset = 0
        for row, (req, tokens) in enumerate(zip(requests, emitted)):
            state = self._state(req)
            count = len(tokens)
            if (not 1 <= count <= self.max_verify_depth + 1 or state.pending_token is None
                    or state.pending_hidden is None
                    or state.draft_pos != req.committed_len - count
                    or features.norm is None or features.norm.shape[0] <= row
                    or features.norm.shape[1] < count):
                raise ValueError("MTP feedback does not follow the pending input")
            self._host_tokens[offset] = state.pending_token
            for j, token in enumerate(tokens[:-1], 1):
                self._host_tokens[offset + j] = token
            offset += count
        device_tokens = self._host_tokens[:offset].to(self.context.device, non_blocking=True)
        if self._upload_done is not None:
            self._upload_done.record()
            self._upload_pending = True
        offset = 0
        for row, (req, tokens) in enumerate(zip(requests, emitted)):
            self._accepted(req, tokens, features, row, device_tokens[offset:offset + len(tokens)])
            offset += len(tokens)

    def _accepted(self, req, emitted, features, row, inputs):
        state = self._state(req)
        count = len(emitted)
        start, end = req.committed_len - count, req.committed_len
        norm = features.norm[row, :count]
        hidden = torch.cat([state.pending_hidden, norm[:count - 1]])
        positions = torch.arange(start, end, dtype=torch.int64, device=self.context.device)
        # Preserve each row's projection shape/rounding. Accepted draft KV must
        # be target-conditioned, including the fully accepted bonus input.
        self.head.write_kv(inputs, hidden, positions, req.pages[start:end])
        state.last_hidden = norm[-1].clone()
        state.pending_token = None if req.finished else int(emitted[-1])
        state.pending_hidden = None if req.finished else features.norm[row, len(emitted) - 1:len(emitted)]
        state.draft_pos = req.committed_len

    # ---- device-resident acceptance (engine/accept_graphs.py, HIBANA_DEVICE_ACCEPT=1) ----
    def _feedback_buffers(self) -> dict:
        """Static rows a captured acceptance pass reads and writes: each request's pending hidden (staged
        by accepted_prepare), its verify rows and the row its accepted block ends on."""
        if self._fb is None:
            b, w, d = self.context.max_batch, self.head.hidden_width, self.context.device
            self._fb = {"pending": torch.zeros((b, w), dtype=torch.bfloat16, device=d),
                        "rows": torch.zeros((b, self.max_verify_depth + 1, w), dtype=torch.bfloat16, device=d),
                        "last": torch.zeros((b, w), dtype=torch.bfloat16, device=d)}
        return self._fb

    def accepted_prepare(self, requests):
        """Validate the batch and stage its pending hidden rows before a captured feedback pass.
        Returns (starts, ring slots): the committed prefix each block continues; MTP has no rings."""
        if not 1 <= len(requests) <= self.context.max_batch:
            raise ValueError("invalid MTP feedback batch")
        states = [self._state(req) for req in requests]
        if any(s.pending_token is None or s.pending_hidden is None or s.draft_pos != req.committed_len
               for s, req in zip(states, requests)):
            raise ValueError("MTP feedback does not follow the pending input")
        self._feedback_buffers()["pending"][:len(requests)].copy_(torch.cat([s.pending_hidden for s in states]))
        return [req.committed_len for req in requests], [0] * len(requests)

    def feedback_device(self, features, starts, ring_slots, counts, steps, *, norm=None, tokens=None, pages=None):
        """`_accepted` for every request of a bucket in one pass, on the device.

        Static shapes for graph capture: norm [b*steps, W] the verify rows, tokens and pages [b*steps] the
        verify block's inputs (the pending token, then the drafts) and pages, starts/counts [b] int64.
        Every row's draft KV is projected and rows past a request's count land on the draft cache's padding
        pages, one each: written together to page 0, a duplicate-index write kept an arbitrary row, the padded
        draft rows that attend to page 0 changed from run to run and Flash-Next's per-tensor activation scale
        carried it into the real rows' drafts. The projection sees all b*steps rows, the host path only a
        request's accepted rows, so with an FP8 draft layer (one dynamic activation scale per call) the committed
        KV matches the host's to FP8 rounding, not bitwise; drafts, and so round boundaries, can drift."""
        fb = self._feedback_buffers()
        b = starts.shape[0]
        rows = norm[:b * steps].view(b, steps, -1)
        hidden = torch.cat([fb["pending"][:b].unsqueeze(1), rows[:, :steps - 1]], dim=1).reshape(b * steps, -1)
        offsets = torch.arange(steps, device=starts.device)
        positions = (starts[:, None] + offsets[None, :]).reshape(-1)
        valid = (offsets[None, :] < counts[:, None]).reshape(-1)
        spare = self.head.kv.padding_pages
        dummy = spare[:b * steps].to(pages.dtype) if spare.numel() >= b * steps else torch.zeros_like(pages[:b * steps])
        write = torch.where(valid, pages[:b * steps], dummy)
        self.head.write_kv(tokens[:b * steps], hidden, positions, write)
        fb["rows"][:b, :steps].copy_(rows)
        fb["last"][:b].copy_(rows[torch.arange(b, device=starts.device), (counts - 1).clamp(min=0)])

    def accepted_publish(self, requests, emitted):
        """The host half of `_accepted` after the device feedback pass landed: the pending input."""
        fb = self._feedback_buffers()
        last = fb["last"][:len(requests)].clone()  # the buffers belong to the next round's pass
        for i, (req, tokens) in enumerate(zip(requests, emitted)):
            state = self._state(req)
            count = len(tokens)
            if not 1 <= count <= self.max_verify_depth + 1 or state.draft_pos != req.committed_len - count:
                raise ValueError("MTP feedback does not follow the pending input")
            state.last_hidden = last[i]
            state.pending_token = None if req.finished else int(tokens[-1])
            state.pending_hidden = None if req.finished else last[i:i + 1]
            state.draft_pos = req.committed_len

    def release(self, req):
        from hibana.proposers import context_copy as _cc
        _cc.evict_prompt(getattr(req, 'prompt_ids', None))
        req.proposer_state = None

    def prepare_release(self, req, snapshot):
        """The row the reply end (`snapshot`, the request's own slot at its committed length) resumes the draft from:
        the final-norm row of the position before it, the last one the request committed."""
        state = req.proposer_state
        if isinstance(state, MtpState) and state.last_hidden is not None and state.draft_pos == snapshot.position:
            # its own copy: last_hidden can be a row of a round's [batch, hidden] buffer, which the snapshot would pin
            snapshot.auxiliary[self.cache_identity] = (snapshot.position, state.last_hidden.clone())

    def capture_graphs(self, log=None, depths=None):
        """One draft step's graphs serve every depth (`depths`, the verify graphs' pairs, needs nothing more)."""
        from hibana.proposers.mtp_graphs import DraftGraphs
        self.graphs = DraftGraphs(self)
        self.graphs.capture(log=log)
