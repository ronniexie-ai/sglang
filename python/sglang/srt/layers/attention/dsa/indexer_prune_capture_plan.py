"""Pure stdlib deterministic sparse sampling; no Torch/GPU imports."""


def plan(num_rows, num_keys, minimum_keys=131072):
    if num_rows < 16 or num_keys < minimum_keys:
        return None
    # Exactly 16 consecutive rows, both groups aligned to chunk-local 8 rows.
    # This follows the parent's latest contiguous-16 request, rather than the
    # older optional early+middle pair in CAPTURE_AVAILABILITY.md.
    first = min((num_rows // 2 // 8) * 8, ((num_rows - 16) // 8) * 8)
    seed_count = min(max(num_keys // 128, 2048), 8192, num_keys)
    positions = lambda count: [(2 * j + 1) * num_keys // (2 * count) for j in range(count)]
    seed = positions(seed_count)
    planner = positions(256)
    columns = sorted(set(seed + planner))
    inverse = {column: index for index, column in enumerate(columns)}
    return dict(row_indices=list(range(first, first + 16)), groups=[[i for i in range(8)], [i for i in range(8, 16)]],
                key_columns=columns, seed_to_union=[inverse[x] for x in seed],
                planner_to_union=[inverse[x] for x in planner], seed_count=seed_count,
                planner_count=256, chunk_local_first=first)


def long_window_plan(num_rows, num_keys, global_row_start, seq_lens, extend_lens,
                     minimum_window=65536):
    """Reconstruct non-CP eager ragged window coordinates from existing CPU metadata.

    Never accepts absolute ke alone: a large concat offset is not long context.
    Selects 16 consecutive same-request rows using geometry, never score values.
    """
    selected = plan(num_rows, num_keys)
    if selected is None or len(seq_lens) != len(extend_lens):
        return None
    if sum(seq_lens) != num_keys or global_row_start < 0 or global_row_start + num_rows > sum(extend_lens):
        return None
    if any(ext < 0 or seq < ext for seq, ext in zip(seq_lens, extend_lens)):
        return None
    midpoint = (num_rows // 2 // 8) * 8
    q_origin = k_origin = 0
    candidates = []
    for request, (seq, ext) in enumerate(zip(seq_lens, extend_lens)):
        prefix = seq - ext
        first_valid_global = q_origin + max(0, minimum_window - (prefix + 1))
        left = max(first_valid_global, global_row_start)
        right = min(q_origin + ext, global_row_start + num_rows)
        first_aligned = ((left - global_row_start + 7) // 8) * 8
        last_aligned = ((right - global_row_start - 16) // 8) * 8
        if first_aligned <= last_aligned:
            first = max(first_aligned, min(midpoint, last_aligned))
            window_first = prefix + (global_row_start + first - q_origin) + 1
            candidates.append((abs(first - midpoint), first, request, k_origin, window_first))
        q_origin += ext
        k_origin += seq
    if not candidates:
        return None
    _, first, request, ks, window_first = min(candidates)
    selected.update(row_indices=list(range(first, first + 16)), chunk_local_first=first,
                    predicted_ks=[ks] * 16,
                    predicted_ke=[ks + window_first + i for i in range(16)],
                    predicted_row_to_batch=[request] * 16,
                    predicted_window_lengths=[window_first + i for i in range(16)],
                    minimum_window=minimum_window,
                    selection_reason="Nearest chunk midpoint 8-aligned 16 consecutive same-request rows with long effective window")
    return selected
