"""Strict, local compatibility for the guitar checkpoint's mask MLP.

Some audio-separator MelBandRoformer versions accept mlp_expansion_factor
but do not propagate it to MaskEstimator, constructing 4x instead of 2x.
Only rebuild the known Linear layers; never slice, pad or skip weights.
"""


def match_mask_width(model, state, nn, *, dim, expansion, bands, stems):
    """Return number of rebuilt Linear layers (0 for a matching model).

    Validate every affected layer before changing the model. Refuse unknown
    topology or width; the caller must still strictly load the full state.
    """
    hidden = dim * expansion
    legacy = dim * 4
    current = model.state_dict()
    plan = []
    for stem in range(stems):
        for band in range(bands):
            prefix = f'mask_estimators.{stem}.to_freqs.{band}.0'
            names = [f'{prefix}.{i}' for i in (0, 2, 4)]
            keys = [name + suffix for name in names for suffix in ('.weight', '.bias')]
            if any(k not in current or k not in state for k in keys):
                raise RuntimeError(f'RoFormer: struttura mask MLP incompatibile ({prefix}).')
            target = [tuple(state[k].shape) for k in keys]
            actual = [tuple(current[k].shape) for k in keys]
            # Output width depends on frequency band, and is never changed.
            if len(target[4]) != 2 or target[4][0] <= 0:
                raise RuntimeError(f'RoFormer: forma checkpoint non valida ({prefix}).')
            out = target[4][0]
            def shapes(width):
                return [(width, dim), (width,), (width, width), (width,),
                        (out, width), (out,)]
            if target != shapes(hidden):
                raise RuntimeError(f'RoFormer: larghezza mask checkpoint inattesa ({prefix}).')
            if actual == target:
                continue
            if actual != shapes(legacy) or hidden == legacy:
                raise RuntimeError(f'RoFormer: forme mask non compatibili ({prefix}).')
            for name, weight in zip(names, target[::2]):
                parent_name, index = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
                old = model.get_submodule(name)
                if type(old) is not nn.Linear or old.bias is None:
                    raise RuntimeError(f'RoFormer: strato non standard ({name}).')
                plan.append((parent, index, weight))
    # Refuse other incompatibilities before modifying the network.
    permitted = {f'mask_estimators.{s}.to_freqs.{b}.0.{i}.{p}'
                 for s in range(stems) for b in range(bands)
                 for i in (0, 2, 4) for p in ('weight', 'bias')}
    missing = sorted(current.keys() - state.keys())
    extra = sorted(state.keys() - current.keys())
    other = sorted(k for k in current.keys() & state.keys()
                   if k not in permitted and tuple(current[k].shape) != tuple(state[k].shape))
    if missing or extra or other:
        raise RuntimeError('RoFormer: checkpoint incompatibile con questa implementazione. '
                           f'Chiavi mancanti ({len(missing)}): {missing[:3]}; '
                           f'chiavi inattese ({len(extra)}): {extra[:3]}; '
                           f'altre forme diverse ({len(other)}): {other[:3]}.')
    del current
    for parent, index, (out_features, in_features) in plan:
        setattr(parent, index, nn.Linear(in_features, out_features, bias=True))
    return len(plan)
