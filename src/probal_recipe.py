"""Fixed auxiliary upstream LID-CTC recipe for the MMS Set1 comparison.

This module does not construct/load an ASR model. Restore the shared base model
first, then augment it; restore an R-on resume checkpoint into the whole wrapper.
The original encode/CTC decode path stays available without auxiliary forwards.
"""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


NAME = 'aux_lid_ctc_v1'
LAYERS = (14, 15, 17, 18)  # One-based Transformer depth; HF hidden_states indices.
LANGUAGES = ('ces', 'cmn', 'nan', 'pol', 'ron', 'spa')
BETA = 0.3
HIDDEN_SIZE = 1024
LOSS_DIVISOR = 4.0
EXTRA_PARAMETERS = len(LAYERS) * (HIDDEN_SIZE + 1) * (len(LANGUAGES) + 1)


def head_seed(seed):
    """Same extra initialization for ERM/PI/PC at a given base seed."""
    if type(seed) is not int or seed not in (0, 1):
        raise ValueError('The fixed recipe comparison uses seed 0 or 1')
    digest = hashlib.sha256(f'probal_recipe/{NAME}/head/seed{seed}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % (2**63 - 1)


def validate_config(cfg):
    recipe = cfg.get('recipe')
    expected = dict(name=NAME, beta=BETA, layers=list(LAYERS))
    if recipe != expected:
        raise ValueError(f'Expected the frozen recipe definition {expected!r}')
    if cfg.get('loss_divisor', LOSS_DIVISOR) != LOSS_DIVISOR:
        raise ValueError('Recipe must retain the inherited loss divisor 4')
    head_seed(cfg['seed'])


def _prefix_ids(tokens):
    if not tokens or tokens[0] != '<blank>' or len(set(tokens)) != len(tokens):
        raise ValueError('Expected unique ASR tokens and blank at index 0')
    try:
        return tuple(tokens.index(f'[{language}]') for language in LANGUAGES)
    except ValueError as error:
        raise ValueError('All six existing Set1 language tokens are required') from error


def _check_frontend(model):
    frontend = model.frontend
    config = frontend.upstream.upstream.model.config
    if (config.num_hidden_layers != 24 or config.hidden_size != HIDDEN_SIZE
            or config.add_adapter or list(config.conv_stride) != [5, 2, 2, 2, 2, 2, 2]):
        raise ValueError('Recipe is defined for the frozen 24-layer MMS-300M frontend')
    if (frontend.layer != -1 or not frontend.multilayer_feature
            or frontend.tile_factor != 1 or frontend.upstream.num_layers != 25):
        raise ValueError('Expected the inherited 25-state, untiled layer mixture')


def validate_lid_alignment(frame_lengths, target_lengths, utterance_ids=None):
    """Repeated identical CTC labels require S labels plus S-1 blanks."""
    if (frame_lengths.ndim != 1 or target_lengths.shape != frame_lengths.shape
            or not bool((target_lengths > 0).all())):
        raise ValueError('LID frame/target lengths must be matching nonempty vectors')
    slack = frame_lengths - (2 * target_lengths - 1)
    if not bool((slack >= 0).all()):
        raise ValueError(f'Unalignable repeated LID CTC: frames={frame_lengths.tolist()}, '
                         f'targets={target_lengths.tolist()}, ids={utterance_ids}')
    return slack


class LidCtcRecipe(nn.Module):
    """Own extra heads, while delegating pure ASR encoding and decoding to base."""

    def __init__(self, base, cfg, tokens):
        super().__init__()
        validate_config(cfg)
        _check_frontend(base)
        self.base = base
        self.seed = cfg['seed']
        self.prefix_ids = _prefix_ids(tokens)
        # Only the CPU default generator is seeded. In particular torch.manual_seed
        # is not used: it may also seed CUDA generators. The old CPU RNG is restored.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(head_seed(self.seed))
            self.lid_heads = nn.ModuleDict({
                str(layer): nn.Linear(HIDDEN_SIZE, len(LANGUAGES) + 1, device='cpu')
                for layer in LAYERS
            })
            for head in self.lid_heads.values():
                nn.init.xavier_uniform_(head.weight)
                nn.init.zeros_(head.bias)
        parameter = next(base.parameters())
        if parameter.dtype != torch.float32:
            raise ValueError('The frozen recipe is an FP32 training recipe')
        self.lid_heads.to(device=parameter.device, dtype=parameter.dtype)
        self.train(base.training)

    @property
    def frontend(self):
        return self.base.frontend

    @property
    def ctc(self):
        return self.base.ctc

    def encode(self, *args, **kwargs):
        # No persistent hooks or hidden-state cache: clean decoding is unchanged.
        return self.base.encode(*args, **kwargs)

    def forward(self, batch):
        return _composite_loss(self, batch)


def augment_model(model, cfg, tokens):
    """Called only for R-on, after strict restoration of the original base state."""
    if isinstance(model, LidCtcRecipe):
        raise ValueError('Refusing to apply the auxiliary recipe twice')
    return LidCtcRecipe(model, cfg, tokens)


def metadata(model):
    if not isinstance(model, LidCtcRecipe):
        raise TypeError('Recipe metadata requires an augmented model')
    return dict(name=NAME, beta=BETA, layers=list(LAYERS), layer_numbering='one_based',
                hidden_state_indices=list(LAYERS), hidden_state_count=25,
                hidden_size=HIDDEN_SIZE, languages=list(LANGUAGES), lid_blank_id=0,
                lid_label_ids={language: i + 1 for i, language in enumerate(LANGUAGES)},
                asr_prefix_ids=list(model.prefix_ids), target_length='full_ASR_target_including_LID_prefix',
                loss_reduction='sum_utterances_then_divide_4', zero_infinity=False,
                head_seed=head_seed(model.seed), head_initialization='CPU_Xavier_uniform_zero_bias',
                added_parameters=sum(p.numel() for p in model.lid_heads.parameters()),
                state_dict_layout='base.* and lid_heads.{one_based_layer}.*',
                inference='base.encode and base.ctc; no auxiliary head execution')


def _composite_loss(model, batch):
    from gaptune_pilot import raw_forward

    _, sample_lengths, targets, target_lengths, original_info = batch
    expected_frames = (sample_lengths - 1) // 320 + 1
    slack = validate_lid_alignment(expected_frames, target_lengths,
                                   original_info.get('utterance_ids'))
    if targets.ndim != 2 or targets.shape[0] != len(target_lengths):
        raise ValueError('Expected padded ASR targets [batch, tokens]')
    if targets.shape[1] < int(target_lengths.max()):
        raise ValueError('ASR target lengths exceed padded target size')
    label_ids = torch.zeros_like(target_lengths)
    for i, prefix in enumerate(model.prefix_ids, start=1):
        label_ids[targets[:, 0] == prefix] = i
    if bool((label_ids == 0).any()):
        raise ValueError('Every ASR target must start with one of the six LID tokens')
    repeated_targets = label_ids[:, None].expand(-1, targets.shape[1]).contiguous()
    captured = []

    def capture(_module, inputs):
        if captured:
            raise RuntimeError('Expected exactly one upstream layer-mixture call')
        states, lengths = inputs
        if len(states) != 25 or len(lengths) != 25:
            raise ValueError('MMS feature list must contain embedding plus 24 layers')
        # This boundary is AFTER inherited per-utterance ceil-frame repair and
        # BEFORE the layer mixture and downstream SpecAugment. No extra forward.
        captured.append([(states[layer], lengths[layer]) for layer in LAYERS])

    handle = model.frontend.featurizer.register_forward_pre_hook(capture)
    try:
        asr, encoded, encoder_lengths, info = raw_forward(model.base, batch)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError('The inherited frontend did not expose its layer mixture')
    auxiliary = []
    for layer, (states, lengths) in zip(LAYERS, captured[0]):
        if (states.ndim != 3 or states.shape[0] != len(target_lengths)
                or states.shape[2] != HIDDEN_SIZE
                or not torch.equal(lengths, expected_frames)
                or not bool((lengths <= states.shape[1]).all())):
            raise ValueError(f'Unexpected hidden-state layout/lengths at layer {layer}')
        lp = model.lid_heads[str(layer)](states).float().log_softmax(-1)
        value = F.ctc_loss(lp.transpose(0, 1), repeated_targets, lengths, target_lengths,
                           blank=0, reduction='none', zero_infinity=False)
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f'Non-finite auxiliary LID CTC at layer {layer}')
        auxiliary.append(value)
    lid = torch.stack(auxiliary).mean(0)
    per_utterance = (1 - BETA) * asr + BETA * lid
    if not bool(torch.isfinite(per_utterance).all()):
        raise FloatingPointError('Non-finite composite loss')
    info = dict(info, recipe_name=NAME, recipe_beta=BETA,
                recipe_asr_ctc_sum=float(asr.detach().sum()),
                recipe_lid_ctc_sums=[float(value.detach().sum()) for value in auxiliary],
                recipe_lid_ctc_mean_sum=float(lid.detach().sum()),
                recipe_composite_sum=float(per_utterance.detach().sum()),
                recipe_lid_alignment_slack=slack.tolist())
    del encoded, encoder_lengths
    return per_utterance.sum() / LOSS_DIVISOR, info


def loss_one(model, batch, cfg):
    """Use this SAME loss for ERM, P-C/P-I before, and P-C/P-I after forwards."""
    validate_config(cfg)
    if not isinstance(model, LidCtcRecipe) or model.seed != cfg['seed']:
        raise ValueError('Recipe loss requires the matching augmented model')
    return model(batch)


def audit_manifest(path, tokens):
    """Read text/length metadata only; no audio, ASR forward, or checkpoint load."""
    from gaptune_runtime import target_ids

    path = Path(path)
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    if not rows or len({row['utt_id'] for row in rows}) != len(rows):
        raise ValueError('Manifest must be nonempty with unique utterance IDs')
    prefix_ids = _prefix_ids(tokens)
    repaired_slacks, native_slacks, counts = [], [], {}
    for row in rows:
        if row['original_sample_rate'] != 16000 or row['num_samples'] <= 0:
            raise ValueError(f'Unsupported audio length metadata: {row["utt_id"]}')
        ids, _, _ = target_ids(row, tokens, 'research')
        if row['language'] not in LANGUAGES or ids[0] != prefix_ids[LANGUAGES.index(row['language'])]:
            raise ValueError(f'LID prefix/metadata mismatch: {row["utt_id"]}')
        count = int(row['num_samples'])
        repaired = (count - 1) // 320 + 1
        native = count
        for kernel, stride in zip([10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]):
            native = (native - kernel) // stride + 1
        slack = repaired - (2 * len(ids) - 1)
        if slack < 0:
            raise ValueError(f'Unalignable LID manifest row: {row["utt_id"]}, slack={slack}')
        repaired_slacks.append(slack)
        native_slacks.append(native - (2 * len(ids) - 1))
        counts[row['language']] = counts.get(row['language'], 0) + 1
    return dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest(), rows=len(rows),
                language_counts=counts, unalignable=0,
                min_repaired_slack=min(repaired_slacks), min_native_slack=min(native_slacks),
                boundary='metadata_and_existing_research_tokenizer_only')
