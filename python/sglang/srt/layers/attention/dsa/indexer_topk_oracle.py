# SPDX-License-Identifier: Apache-2.0
"""Debug-only exact mathematical oracle for ragged indexer topk.

All effective valid scores are inspected. No tolerance for score changes or
non-boundary membership differences. Logits are dead after topk; invalid
columns may be replaced in place to bound validation scratch memory.
"""
import torch


BAD_KEYS = ('invalid_indices', 'wrong_valid_count', 'duplicates', 'nonfinite_scores',
            'selected_below_kth', 'missing_above_kth', 'unequal_selected_scores',
            'unequal_thresholds', 'nonboundary_replacements')


def raw_columns(indices, starts, offsets):
    return torch.where(indices >= 0, indices.long() - offsets[:, None] + starts[:, None], -1)


class TopkOracle:
    def __init__(self, *, starts, lengths, offsets, topk, num_init_tokens=0, num_local_tokens=0):
        self.starts, self.lengths, self.offsets = starts, lengths, offsets
        self.topk = topk
        self.num_init_tokens, self.num_local_tokens = num_init_tokens, num_local_tokens
        self.stats = {k: 0 for k in BAD_KEYS}
        self.stats.update(rows=0, valid_scores=0, compared_scores=0, order_different_rows=0,
                          set_different_rows=0, replacements=0)

    def inspect(self, logits, selected, start, stop, *, comparisons=()):
        starts, lengths, offsets = self.starts[start:stop], self.lengths[start:stop], self.offsets[start:stop]
        count, columns = logits.shape
        assert count == stop-start and selected.shape == (count, self.topk)
        raw = raw_columns(selected, starts, offsets)
        valid_ids = selected >= 0
        invalid = valid_ids & ((raw < starts[:, None]) | (raw >= (starts+lengths)[:, None]))
        self.stats['invalid_indices'] += int((invalid | (selected < -1)).sum().item())
        self.stats['wrong_valid_count'] += int((valid_ids.sum(1) != lengths.clamp_max(self.topk)).sum().item())
        sorted_ids = selected.sort(-1).values
        self.stats['duplicates'] += int(((sorted_ids[:, 1:] == sorted_ids[:, :-1]) & (sorted_ids[:, 1:] >= 0)).sum().item())
        values = logits.gather(1, raw.clamp(0, columns-1))
        values = values.masked_fill(~valid_ids, -torch.inf)
        # Keep peak scratch <= rows*4096, not a second full fp32 matrix.
        for c in range(0, columns, 4096):
            col = torch.arange(c, min(c+4096, columns), device=logits.device)[None, :]
            valid = (col >= starts[:, None]) & (col < (starts+lengths)[:, None])
            part = logits[:, c:c+4096]
            # Original init/local token mask intentionally writes +inf.
            forced = ((col < (starts+self.num_init_tokens)[:, None]) if self.num_init_tokens else torch.zeros_like(valid))
            if self.num_local_tokens:
                forced |= col >= (starts+lengths-self.num_local_tokens)[:, None]
            legal_inf = forced & torch.isposinf(part)
            self.stats['nonfinite_scores'] += int((valid & ~torch.isfinite(part) & ~legal_inf).sum().item())
            part.masked_fill_(~valid, -torch.inf)
        kmax = min(self.topk, columns)
        topvalues = torch.topk(logits, kmax, dim=-1, sorted=True).values
        effective = lengths.clamp(min=1, max=self.topk).long()-1
        kth = topvalues.gather(1, effective[:, None]).squeeze(1)
        self.stats['selected_below_kth'] += int((valid_ids & (values < kth[:, None])).sum().item())
        strict_total = torch.zeros(count, dtype=torch.int64, device=logits.device)
        for c in range(0, columns, 4096):
            strict_total += (logits[:, c:c+4096] > kth[:, None]).sum(-1)
        strict_selected = (valid_ids & (values > kth[:, None])).sum(-1)
        self.stats['missing_above_kth'] += int((strict_total-strict_selected).abs().sum().item())
        for prior_ids, prior_values, prior_kth in comparisons:
            prior_valid = prior_ids >= 0
            prior_raw = raw_columns(prior_ids, starts, offsets)
            current_prior_values = logits.gather(1, prior_raw.clamp(0, columns-1)).masked_fill(~prior_valid, -torch.inf)
            self.stats['unequal_selected_scores'] += int(((current_prior_values != prior_values) & prior_valid).sum().item())
            self.stats['compared_scores'] += int(prior_valid.sum().item())
            self.stats['unequal_thresholds'] += int((kth != prior_kth).sum().item())
            prior_sorted = prior_ids.sort(-1).values
            self.stats['order_different_rows'] += int((selected != prior_ids).any(1).sum().item())
            self.stats['set_different_rows'] += int((sorted_ids != prior_sorted).any(1).sum().item())
            # Both directional set differences must be exactly at the same kth.
            pos = torch.searchsorted(prior_sorted, selected.contiguous()).clamp_max(self.topk-1)
            only_current = valid_ids & (prior_sorted.gather(1, pos) != selected)
            pos = torch.searchsorted(sorted_ids, prior_ids.contiguous()).clamp_max(self.topk-1)
            only_prior = prior_valid & (sorted_ids.gather(1, pos) != prior_ids)
            self.stats['replacements'] += int(only_current.sum().item())
            self.stats['nonboundary_replacements'] += int(((only_current & (values != kth[:, None])) |
                (only_prior & (current_prior_values != kth[:, None]))).sum().item())
        self.stats['rows'] += count
        self.stats['valid_scores'] += int(lengths.sum().item())
        return values, kth

    @property
    def passed(self):
        return all(self.stats[key] == 0 for key in BAD_KEYS)
