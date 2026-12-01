"""Explicit stochastic overrides; unspecified values retain the loaded defaults.

Experiment C: strength_overrides(s) is the single source of the override values
for strength s; check_strength() reads the effective values back from the built model and requires them
to equal expected_readback(s).
"""
def apply(model, overrides):
    if not overrides:return
    hf=model.frontend.upstream.upstream.model
    values=overrides.get('hf',{})
    allowed={'mask_time_prob','mask_time_length','mask_time_min_masks','mask_feature_prob','mask_feature_length','mask_feature_min_masks','apply_spec_augment','layerdrop','hidden_dropout','attention_dropout','activation_dropout','feat_proj_dropout'}
    if set(values)-allowed:raise ValueError('Unknown HF stochastic override')
    for key,val in values.items():setattr(hf.config,key,val)
    # These module fields are constructed from HF config; update their actual runtime values.
    if 'feat_proj_dropout' in values:hf.feature_projection.dropout.p=values['feat_proj_dropout']
    if 'hidden_dropout' in values:hf.encoder.dropout.p=values['hidden_dropout']
    for layer in hf.encoder.layers:
        if 'hidden_dropout' in values:
            layer.dropout.p=values['hidden_dropout'];layer.feed_forward.output_dropout.p=values['hidden_dropout']
        if 'attention_dropout' in values:layer.attention.dropout=values['attention_dropout']
        if 'activation_dropout' in values:layer.feed_forward.intermediate_dropout.p=values['activation_dropout']


def validate_overrides(overrides):
    if set(overrides) - {'hf', 'asr'}:raise ValueError('Unknown randomness section')
    hf_allowed={'mask_time_prob','mask_time_length','mask_time_min_masks','mask_feature_prob','mask_feature_length','mask_feature_min_masks','apply_spec_augment','layerdrop','hidden_dropout','attention_dropout','activation_dropout','feat_proj_dropout'}
    if set(overrides.get('hf',{}))-hf_allowed:raise ValueError('Unknown HF stochastic override')
    allowed={'specaug_conf':{'apply_freq_mask','apply_time_mask','apply_time_warp','freq_mask_width_range','num_freq_mask','num_time_mask','time_mask_width_ratio_range','time_mask_width_range','time_warp_mode','time_warp_window'},'encoder_conf':{'attention_dropout_rate','dropout_rate','positional_dropout_rate','stochastic_depth_rate','layer_drop_rate'},'ctc_conf':{'dropout_rate'}}
    for section,values in overrides.get('asr',{}).items():
        if section=='specaug':
            # Only removal of the SpecAugment module is allowed here (s=0: all three of its parts off).
            if values is not None:raise ValueError('asr.specaug may only be null')
            continue
        if section not in allowed or not isinstance(values,dict) or set(values)-allowed[section]:raise ValueError('Unknown ASR stochastic override')


# ---------------------------------------------------------------- experiment C: strength s
# Defaults read off both ASR yamls and the HF configs (same for MMS and XLS-R).
DEFAULTS = dict(
    hf=dict(mask_time_prob=0.075, mask_feature_prob=0.0, layerdrop=0.1, hidden_dropout=0.1,
            attention_dropout=0.1, activation_dropout=0.0, feat_proj_dropout=0.1),
    encoder_conf=dict(dropout_rate=0.1, attention_dropout_rate=0.1, positional_dropout_rate=0.1),
    specaug_conf=dict(num_time_mask=10, num_freq_mask=2))
FIXED = dict(mask_time_length=10, mask_time_min_masks=2, freq_mask_width_range=[0, 27],
             time_mask_width_ratio_range=[0.0, 0.05], time_warp_window=5, time_warp_mode='bicubic')
PROBABILITY_CAP = 0.5


def _scaled(value, s):
    return min(PROBABILITY_CAP, round(value * s, 12))


def strength_overrides(s):
    """Override object for strength s (probabilities x s capped at 0.5; mask counts x s rounded; widths
    unchanged; s=0 removes SpecAugment entirely (also time warp) and turns HF masking off)."""
    s = float(s)
    if not (s >= 0):
        raise ValueError('strength must be >= 0')
    hf = {k: _scaled(v, s) for k, v in DEFAULTS['hf'].items()}
    asr = dict(encoder_conf={k: _scaled(v, s) for k, v in DEFAULTS['encoder_conf'].items()})
    if s == 0:
        hf['apply_spec_augment'] = False
        asr['specaug'] = None
    else:
        asr['specaug_conf'] = {k: int(round(v * s)) for k, v in DEFAULTS['specaug_conf'].items()}
    return dict(hf=hf, asr=asr)


def readback(model):
    """Effective stochastic settings read from the live module objects (not from configs)."""
    import torch
    hf = model.frontend.upstream.upstream.model; c = hf.config; layers = list(hf.encoder.layers)
    ps = lambda mods: sorted({float(m.p) for m in mods})
    out = dict(hf=dict(
        mask_time_prob=float(c.mask_time_prob), mask_feature_prob=float(c.mask_feature_prob),
        apply_spec_augment=bool(getattr(c, 'apply_spec_augment', True)), layerdrop=float(c.layerdrop),
        encoder_reads_same_config=hf.encoder.config is c,
        mask_time_length=int(c.mask_time_length), mask_time_min_masks=int(c.mask_time_min_masks),
        feat_proj_dropout=ps([hf.feature_projection.dropout]), encoder_dropout=ps([hf.encoder.dropout]),
        layer_hidden_dropout=ps([l.dropout for l in layers] + [l.feed_forward.output_dropout for l in layers]),
        layer_attention_dropout=sorted({float(l.attention.dropout) for l in layers}),
        layer_activation_dropout=ps([l.feed_forward.intermediate_dropout for l in layers])))
    enc = dict(attention=set(), positional=set(), dropout=set())
    for name, m in model.encoder.named_modules():
        if isinstance(m, torch.nn.Dropout):
            key = 'attention' if name.endswith('self_attn.dropout') else 'positional' if name.startswith('embed.') else 'dropout'
            enc[key].add(float(m.p))
    out['encoder'] = {k: sorted(v) for k, v in enc.items()}
    sa = getattr(model, 'specaug', None)
    out['specaug'] = None if sa is None else dict(
        time_warp=sa.time_warp is not None,
        time_warp_window=None if sa.time_warp is None else sa.time_warp.window,
        num_freq_mask=None if sa.freq_mask is None else sa.freq_mask.num_mask,
        freq_mask_width_range=None if sa.freq_mask is None else list(sa.freq_mask.mask_width_range),
        num_time_mask=None if sa.time_mask is None else sa.time_mask.num_mask,
        time_mask_width_ratio_range=None if sa.time_mask is None else list(getattr(sa.time_mask, 'mask_width_ratio_range', [])))
    out['other_dropout'] = {n: float(m.p) for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout)
                            and not n.startswith('frontend.') and not n.startswith('encoder.')}
    return out


def expected_readback(s):
    o = strength_overrides(s); h = o['hf']; e = o['asr']['encoder_conf']
    return dict(
        hf=dict(mask_time_prob=h['mask_time_prob'], mask_feature_prob=h['mask_feature_prob'], apply_spec_augment=s != 0,
                layerdrop=h['layerdrop'], encoder_reads_same_config=True,
                mask_time_length=FIXED['mask_time_length'], mask_time_min_masks=FIXED['mask_time_min_masks'],
                feat_proj_dropout=[h['feat_proj_dropout']], encoder_dropout=[h['hidden_dropout']],
                layer_hidden_dropout=[h['hidden_dropout']], layer_attention_dropout=[h['attention_dropout']],
                layer_activation_dropout=[h['activation_dropout']]),
        encoder=dict(attention=[e['attention_dropout_rate']], positional=[e['positional_dropout_rate']], dropout=[e['dropout_rate']]),
        specaug=None if s == 0 else dict(time_warp=True, time_warp_window=FIXED['time_warp_window'],
                                         num_freq_mask=o['asr']['specaug_conf']['num_freq_mask'],
                                         freq_mask_width_range=FIXED['freq_mask_width_range'],
                                         num_time_mask=o['asr']['specaug_conf']['num_time_mask'],
                                         time_mask_width_ratio_range=FIXED['time_mask_width_ratio_range']),
        other_dropout={'preencoder.dropout': 0.0})


def check_strength(model, cfg):
    """Required for every config with randomness_strength: the override object is exactly the one of
    strength s, and the live model carries exactly the expected values. Returns the readback."""
    s = cfg['randomness_strength']
    if cfg.get('randomness') != strength_overrides(s):
        raise ValueError('randomness differs from strength_overrides(randomness_strength)')
    got, want = readback(model), expected_readback(s)
    if got != want:
        raise AssertionError(f'Effective stochastic settings differ for s={s}: got {got}, expected {want}')
    return got
