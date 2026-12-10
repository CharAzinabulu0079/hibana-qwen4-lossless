"""Fixed-batch MTP graphs, including the first pending-token draft step."""

from __future__ import annotations

import torch

from hibana.proposers.mtp import draft_outputs

from hibana.target import DEFAULT_TARGET
from hibana.engine import graph_set
from hibana.engine.graphs import capture_sizes, check_context_capacity
from hibana.engine.spec_graphs import _prefill_wrapper


class DraftGraphs:
    """One-row-per-request graphs for every step, including the pending input."""

    def __init__(self, proposer):
        self.proposer = proposer
        self.mtp = proposer.head
        self.target = getattr(proposer, 'target', DEFAULT_TARGET)
        self.device = proposer.context.device
        self.k = proposer.k
        self.max_context = proposer.context.max_context + proposer.k
        self.sizes = capture_sizes(proposer.context.max_batch)
        self._pool = torch.cuda.graph_pool_handle()
        self._ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        self._st: dict[int, dict] = {}
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        # plan() writes its schedule into the wrapper's pinned buffer and queues the copy to the device behind the
        # previous step's replay; the host plans every step of a round before the GPU reaches those copies, so with one
        # buffer a step could read a later step's schedule (it changes with the attended length). One pinned buffer per
        # step of a round (`run(step=)`), each reused only by the next round's same step, after the round's drafts ran.
        self._pinned: list[torch.Tensor] = []
        self._host_qo: dict[int, torch.Tensor] = {}
        self._host_last: dict[int, torch.Tensor] = {}
        self._host_indptr: dict[int, torch.Tensor] = {}

    def _static(self, b: int) -> dict:
        d = self.device
        st = {
            "tokens": torch.zeros(b, dtype=torch.int64, device=d),
            "hidden": torch.zeros(b, self.mtp.hidden_width, dtype=torch.bfloat16, device=d),
            "positions": torch.zeros(b, dtype=torch.int64, device=d),
            "pages": torch.zeros(b, dtype=torch.int32, device=d),
            "qo_indptr": torch.arange(0, b + 1, dtype=torch.int32, device=d),
            "kv_indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
            "kv_indices": torch.zeros(b * self.max_context, dtype=torch.int32, device=d),
            "last_page_len": torch.ones(b, dtype=torch.int32, device=d),
        }
        st["wrapper"] = _prefill_wrapper(self._ws, st)
        return st

    def _plan(self, st: dict, kv_all: list[torch.Tensor], step: int = 0) -> None:
        check_context_capacity([p.shape[0] for p in kv_all], self.max_context)
        wrapper = st["wrapper"]
        if not self._pinned:
            self._pinned.append(wrapper._pin_memory_int_workspace_buffer)
        while len(self._pinned) <= step:
            self._pinned.append(torch.empty_like(self._pinned[0], pin_memory=True))
        wrapper._pin_memory_int_workspace_buffer = self._pinned[step]
        b = len(kv_all)
        indptr = self._host_indptr.get(b)
        if indptr is None:
            indptr = torch.zeros(b + 1, dtype=torch.int32)
            self._host_indptr[b] = indptr
            self._host_qo[b] = torch.arange(0, b + 1, dtype=torch.int32)
            self._host_last[b] = torch.ones(b, dtype=torch.int32)
        acc = 0
        indptr[0] = 0
        for i, p in enumerate(kv_all):
            acc += p.shape[0]
            indptr[i + 1] = acc
        pages = kv_all[0] if b == 1 else torch.cat(kv_all)  # plan() copies the pages into the graph's buffer itself
        self.mtp.attention.paged_prefill(st["wrapper"], self._host_qo[b], indptr, pages,
                                         self._host_last[b], causal=True, guard=False)  # graph-bound buffers

    def _forward(self, st: dict):
        """(hidden, argmax, confidence, candidates): with HIBANA_MTP_SAMPLE one head pass gives the candidates and the
        argmax their first, so greedy batches replay the same graph at the same cost."""
        mtp = self.mtp
        saved = mtp._attn
        mtp._attn = st["wrapper"]
        try:
            d = mtp.forward_static(st["tokens"], st["hidden"], st["positions"], st["pages"])
        finally:
            mtp._attn = saved
        p = self.proposer
        return d, *draft_outputs(mtp, d, p.with_confidence, p.sample_width if p.sample else 0)

    def capture(self, log=None) -> None:
        for b in self.sizes:
            st = self._static(b)
            self._plan(st, [torch.zeros(2, dtype=torch.int32, device=self.device) for _ in range(b)])

            def body():
                st["out_hidden"], st["out_argmax"], st["out_confidence"], cand = self._forward(st)
                if cand is not None:  # one graph for both: greedy batches leave the candidates unread
                    st["out_ids"], st["out_values"] = cand
            self._graphs[b] = graph_set.capture(self._pool, body, warmup=lambda: self._forward(st))
            self._st[b] = st
            if log:
                log(f"  captured draft graph for batch {b}")

    def pick(self, b: int) -> int:
        return graph_set.pick(self.sizes, b)

    def run(self, tokens: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, pages: torch.Tensor, kv_all: list[torch.Tensor],
            step: int = 0):
        """One draft step (`step`: its index in the round, for the plan's pinned buffer)."""
        b = tokens.shape[0]
        size = self.pick(b)
        st = self._st[size]
        st["tokens"][:b].copy_(tokens)
        st["hidden"][:b].copy_(hidden)
        st["positions"][:b].copy_(positions)
        st["pages"][:b].copy_(pages)
        if size > b:
            st["tokens"][b:].zero_()
            st["positions"][b:].zero_()
            st["pages"][b:].copy_(self.mtp.kv.pad_pages(size - b))  # distinct pages: rows writing one page race
        pad = [torch.zeros(2, dtype=torch.int32, device=self.device) for _ in range(size - b)]
        self._plan(st, list(kv_all) + pad, step)
        self._graphs[size].replay()
        self._last = size
        conf = st["out_confidence"]
        return st["out_hidden"][:b], st["out_argmax"][:b], conf[:b] if conf is not None else None

    def candidates(self, b: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The last replay's candidates (ids, logits) [b, r], borrowed until the next replay (HIBANA_MTP_SAMPLE)."""
        st = self._st[self._last]
        return st["out_ids"][:b], st["out_values"][:b]
