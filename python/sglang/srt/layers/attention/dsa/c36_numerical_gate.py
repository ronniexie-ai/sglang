"""C11/C22 unchanged numerical comparison functions; CPU tensors only in C36."""
import math

GATE = dict(atol=.002, rtol=.02, normalized_rmse_limit=.005, finite_required=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gate_pass(result):
    return (result['finite'] and result['out_of_tolerance_elements'] == 0
            and result['normalized_rmse'] is not None
            and result['normalized_rmse'] <= GATE['normalized_rmse_limit'])


def compare(torch, actual, reference):
    """Full rank gate; chunk statistics only to bound temporary memory."""
    require(actual.shape == reference.shape, 'Output shape differs')
    energy = ref_energy = max_abs = 0.
    bad = nonfinite = unequal = 0
    examples = []
    for start in range(0, len(actual), 128):
        a, b = actual[start:start+128].float(), reference[start:start+128].float()
        diff = (a-b).abs()
        finite = torch.isfinite(a) & torch.isfinite(b)
        outside = diff > GATE['atol'] + GATE['rtol'] * b.abs()
        nonfinite += int((~finite).sum())
        bad += int(outside.sum())
        unequal += int((a != b).sum())
        if bool(finite.all()):
            energy += float(diff.double().square().sum())
            ref_energy += float(b.double().square().sum())
            max_abs = max(max_abs, float(diff.max()))
        for row, head, dim in (outside | ~finite).nonzero()[:max(0, 8-len(examples))].tolist():
            av, bv = float(a[row, head, dim]), float(b[row, head, dim])
            examples.append(dict(token=start+row, head=head, dim=dim,
                                 actual=av if math.isfinite(av) else None,
                                 reference=bv if math.isfinite(bv) else None))
    result = dict(finite=nonfinite == 0, nonfinite_elements=nonfinite,
                  out_of_tolerance_elements=bad, unequal_elements=unequal,
                  max_abs=max_abs if nonfinite == 0 else None,
                  error_energy=energy if nonfinite == 0 else None,
                  reference_energy=ref_energy if nonfinite == 0 else None,
                  normalized_rmse=math.sqrt(energy/max(ref_energy, 1e-24)) if nonfinite == 0 else None,
                  failure_examples=examples, elements=actual.numel())
    result['passed'] = gate_pass(result)
    return result
