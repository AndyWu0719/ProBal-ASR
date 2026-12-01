"""Explicit protocol admission without changing the numerical update body."""
import math
from pathlib import Path
from probal_paths import ROOT, read_json, output_path

PARENT_KEYS={'path','sha256','receipt','run_id','config_sha256','updates_log','updates_log_sha256'}

def validate_extension(cfg,ext):
    """Explicit continuation of a completed fixed-update endpoint (protocol 'extension' section)."""
    if cfg['method'] not in ext['methods']:raise ValueError('Extension method outside explicit protocol')
    if cfg.get('start_step')!=ext['start_step'] or cfg['steps']!=ext['steps']:raise ValueError('Extension steps outside explicit protocol')
    if cfg.get('training_budget_seconds') is not None or cfg.get('keep_state_steps'):raise ValueError('Extension is fixed-update only')
    parent=cfg.get('parent_full_state')
    if not isinstance(parent,dict) or set(parent)!=PARENT_KEYS:raise ValueError('parent_full_state must name the parent endpoint, receipt and log')
    for key in ('sha256','config_sha256','updates_log_sha256'):
        if not (isinstance(parent[key],str) and len(parent[key])==64):raise ValueError(f'parent_full_state.{key} must be a sha256')
    if parent['run_id']==cfg['run_id']:raise ValueError('Extension must be a new run')

def _finite_number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def validate_mechanism(cfg,p):
    """run-v11 (prereg 2026-11-16, mechanism experiments): fresh paired feedback (arm FP), zero-mean noise on the paired
    progress (arm NI) and fixed non-uniform ERM weights (arm SW) are admitted only under a protocol with a `mechanism`
    section, on the MMS-Set1 kernel. A configuration without these keys is validated exactly as in run-v10."""
    mech=p.get('mechanism')
    op=p.get('op_features') or {}
    if op.get('stretched_steps') and cfg['steps']!=4000 and cfg.get('schedule_variant')!='standard_stretched':
        raise ValueError('run-v12: under a protocol with stretched_steps, a step count other than 4000 requires lr_schedule standard_stretched')
    if cfg['method']=='S5' and cfg.get('feedback_mode')=='fresh_paired':
        if not (mech and mech.get('fresh_paired')):raise ValueError('fresh_paired requires a protocol whose mechanism section admits it')
        if cfg.get('kernel')!='mms':raise ValueError('fresh_paired is implemented for the MMS-Set1 kernel only')
    spec=cfg.get('feedback_noise')
    if spec is not None:
        if not mech or spec.get('version') not in mech.get('feedback_noise_versions',[]):raise ValueError('feedback_noise requires a protocol whose mechanism section lists its version')
        if cfg['method']!='S5' or cfg.get('feedback_mode')!='coupled' or cfg.get('kernel')!='mms':raise ValueError('feedback_noise is defined for S5 coupled feedback on the MMS-Set1 kernel only')
        if set(spec)!={'version','namespace','window','groups','variance','source'}:raise ValueError('feedback_noise keys outside explicit protocol')
        if not isinstance(spec['namespace'],str) or not spec['namespace']:raise ValueError('feedback_noise.namespace must be a non-empty string')
        if isinstance(spec['window'],bool) or not isinstance(spec['window'],int) or spec['window']<=0:raise ValueError('feedback_noise.window must be a positive integer')
        if sorted(spec['groups'])!=sorted(mech['groups']) or len(set(spec['groups']))!=6:raise ValueError('feedback_noise.groups must name the six groups')
        V=spec['variance']
        if not isinstance(V,list) or not V or any(not isinstance(r,list) or len(r)!=6 or any(not _finite_number(v) or v<0 for v in r) for r in V):raise ValueError('feedback_noise.variance must be a list of six nonnegative finite values per window')
    q=cfg.get('static_q')
    if q is not None:
        if not (mech and mech.get('static_q')):raise ValueError('static_q requires a protocol whose mechanism section admits it')
        if cfg['method']!='M0' or cfg.get('kernel')!='mms':raise ValueError('static_q is defined for M0 on the MMS-Set1 kernel only')
        if not isinstance(q,list) or len(q)!=6 or any(not _finite_number(v) or v<=0 for v in q) or abs(sum(q)-1)>1e-9:raise ValueError('static_q must be six positive finite weights that sum to one')

def validate(cfg):
    from gaptune_stage06c_protocol import configure_schedule
    configure_schedule(cfg['lr_schedule'])
    output_path(cfg['output_dir'])
    path=cfg.get('protocol_file')
    if not path:raise ValueError('An explicit protocol_file is required')
    p=read_json(path)
    if cfg.get('randomness'):
        if p.get('randomness') != 'explicit_overrides':raise ValueError('Randomness overrides require explicit_overrides protocol')
        from probal_randomness import validate_overrides
        validate_overrides(cfg['randomness'])
    if 'randomness_strength' in cfg or p.get('randomness_strengths'):
        # Experiment C: only the protocol's listed strengths, and only their canonical override objects.
        from probal_randomness import strength_overrides
        s=cfg.get('randomness_strength')
        if s is None:
            if cfg.get('randomness'):raise ValueError('Overrides under a strength protocol need randomness_strength')
        elif s not in p.get('randomness_strengths',[]):raise ValueError('randomness_strength outside explicit protocol')
        elif cfg.get('randomness')!=strength_overrides(s):raise ValueError('randomness differs from strength_overrides(randomness_strength)')
    rules=dict(p['constraints']);rules.update(p.get('method_constraints',{}).get(cfg['method'],{}))
    for key,rule in rules.items():
        val=cfg
        for part in key.split('.'):
            if not isinstance(val,dict) or part not in val:
                if 'default' in rule:val=rule['default'];break
                raise ValueError(f'Missing protocol field {key}')
            val=val[part]
        if 'equals' in rule and val!=rule['equals']:raise ValueError(f'{key} differs from protocol')
        if 'one_of' in rule and val not in rule['one_of']:raise ValueError(f'{key} is outside protocol')
        if any(k in rule for k in ['min','max','min_exclusive','max_exclusive']) and not math.isfinite(val):raise ValueError(f'{key} must be finite')
        if 'min' in rule and val<rule['min']:raise ValueError(f'{key} below protocol range')
        if 'max' in rule and val>rule['max']:raise ValueError(f'{key} above protocol range')
        if 'min_exclusive' in rule and val<=rule['min_exclusive']:raise ValueError(f'{key} below exclusive range')
        if 'max_exclusive' in rule and val>=rule['max_exclusive']:raise ValueError(f'{key} above exclusive range')
    if cfg.get('max_steps',p['max_steps']) > p['max_steps']:raise ValueError('max_steps exceeds explicit protocol')
    if cfg.get('training_budget_seconds') is not None and (not math.isfinite(cfg['training_budget_seconds']) or cfg['training_budget_seconds']<=0):raise ValueError('Nonpositive time budget')
    ext=p.get('extension')
    if cfg.get('start_step',0)!=0 or cfg.get('parent_full_state'):
        if not ext:raise ValueError('Use seed initialization or explicit resume')
        validate_extension(cfg,ext)
    elif ext and cfg['steps']==ext['steps']:raise ValueError('Extended step count requires parent_full_state')
    if cfg['method']=='S5' and cfg['feedback_mode'] not in ('coupled','independent','eval','independent_k','fresh_paired'):raise ValueError('Unknown feedback mode')
    if cfg['method']=='S5' and cfg['feedback_mode']=='eval' and 'eval' not in p.get('feedback_modes',[]):raise ValueError('FAMO-Eval requires a protocol that lists feedback_modes: eval')
    if cfg['method']=='S5' and cfg['feedback_mode']=='independent_k':
        # FAMO-K (prereg 2026-10-26 §4, 2d): K independent train-mode after measurements, Set1 MMS kernel only.
        if 'independent_k' not in p.get('feedback_modes',[]):raise ValueError('FAMO-K requires a protocol that lists feedback_modes: independent_k')
        k=cfg.get('feedback_k')
        if not isinstance(k,int) or isinstance(k,bool) or k<1:raise ValueError('feedback_k must be a positive integer')
        if cfg.get('kernel')!='mms':raise ValueError('FAMO-K is implemented for the MMS-Set1 kernel only')
    elif cfg.get('feedback_k') is not None:raise ValueError('feedback_k is only defined for feedback_mode independent_k')
    if cfg.get('shadow_every') is not None or cfg.get('shadow_k') is not None:
        # D3 (prereg 2026-10-26 addendum D3): record-only shadow reads; MMS-Set1 kernel, S5 coupled/independent only.
        sh=p.get('shadow')
        if not sh:raise ValueError('Shadow measurement requires a protocol with a shadow section')
        for name,allowed in (('shadow_every',sh['every']),('shadow_k',sh['k'])):
            v=cfg.get(name)
            if not isinstance(v,int) or isinstance(v,bool) or v not in allowed:raise ValueError(f'{name} outside explicit protocol')
        if cfg['method']!='S5' or cfg.get('feedback_mode') not in sh['modes']:raise ValueError('Shadow measurement is defined for S5 coupled/independent only')
        if cfg.get('kernel')!='mms':raise ValueError('Shadow measurement is implemented for the MMS-Set1 kernel only')
    if cfg.get('coefficient_rule') is not None:
        # run-v8 (second-controller experiment): 'inverse_loss' is the historical rule (also the default when the key is absent);
        # 'direct' replaces the inverse-loss vector by ones. Defined for S5 on the MMS-Set1 kernel only.
        if cfg['coefficient_rule'] not in ('inverse_loss','direct'):raise ValueError('Unknown coefficient_rule')
        if cfg['coefficient_rule']=='direct' and (cfg['method']!='S5' or cfg.get('kernel')!='mms'):raise ValueError('coefficient_rule direct is defined for S5 on the MMS-Set1 kernel only')
    validate_mechanism(cfg,p)
    if any(k in cfg for k in ('schedule_variant','devloss_interval','save_weights_steps')):
        # run-v9 (OP-v1, prereg 2026-11-11): original-paper-protocol features; only protocols with an op_features section admit them.
        op=p.get('op_features')
        if not op:raise ValueError('lr_schedule/devloss_interval/save_weights_steps require a protocol with an op_features section')
        if cfg.get('schedule_variant','standard') not in op['lr_schedule']:raise ValueError('lr_schedule outside explicit protocol')
        if cfg.get('schedule_variant')=='standard_stretched':
            # run-v12 (prereg 2026-11-16, baseline extension 4b): the standard schedule stretched to cfg['steps'] updates; only the protocol's step counts
            if cfg['steps'] not in op.get('stretched_steps',[]):raise ValueError('stretched schedule: steps outside explicit protocol')
            if cfg['method'] not in op.get('stretched_methods',[]) or cfg.get('kernel')!='mms':raise ValueError('stretched schedule is defined for the protocol methods on the MMS-Set1 kernel only')
        elif cfg['steps']!=4000 and not p.get('accum'):raise ValueError('A step count other than 4000 requires the stretched schedule')
        di=cfg.get('devloss_interval')
        if di is not None and (isinstance(di,bool) or not isinstance(di,int) or di not in op['devloss_interval']):raise ValueError('devloss_interval outside explicit protocol')
        sw=cfg.get('save_weights_steps',[])
        if not isinstance(sw,list) or any(isinstance(x,bool) or not isinstance(x,int) for x in sw) or len(set(sw))!=len(sw):raise ValueError('save_weights_steps must be a list of distinct integers')
        if any(x<op['save_weights_steps_min'] or x>cfg['steps'] or x%op['save_weights_steps_multiple_of'] for x in sw) or len(sw)>op['save_weights_steps_max_count']:raise ValueError('save_weights_steps outside explicit protocol')
        if sw and not di:raise ValueError('save_weights_steps needs devloss_interval (the snapshot rows record the development loss)')
        if cfg.get('training_budget_seconds') is not None or cfg.get('parent_full_state'):raise ValueError('OP features are fixed-update, non-extension only')
    if any(k in cfg for k in ('sampler','accum_batches','lr_warmup_updates')):
        # run-v10 (OP-v1 stage 3, prereg appendix 2026-11-12): 16-batch accumulation over single-group batches; only protocols with an `accum` section admit it.
        ac=p.get('accum')
        if not ac:raise ValueError('sampler/accum_batches/lr_warmup_updates require a protocol with an accum section')
        if cfg.get('sampler') not in ac['sampler']:raise ValueError('sampler outside explicit protocol')
        if cfg.get('accum_batches') not in ac['accum_batches'] or isinstance(cfg.get('accum_batches'),bool):raise ValueError('accum_batches outside explicit protocol')
        if cfg.get('lr_warmup_updates') not in ac['lr_warmup_updates'] or isinstance(cfg.get('lr_warmup_updates'),bool):raise ValueError('lr_warmup_updates outside explicit protocol')
        if cfg['method'] not in ac['methods']:raise ValueError('Accumulation protocol is defined for ERM and CTC-DRO only')
        if cfg.get('kernel')!='set5' or cfg.get('algorithm','legacy')!='legacy' or cfg.get('recipe') or cfg.get('randomness'):raise ValueError('Accumulation protocol: set5 kernel, legacy algorithm, no recipe, no randomness override')
        if cfg.get('schedule_variant')!='constant_after_warmup':raise ValueError('Accumulation protocol requires lr_schedule constant_after_warmup')
        if cfg['steps']!=ac['steps_for_family'].get(cfg['supplement_family']):raise ValueError('steps differ from the protocol (40 epochs) for this family')
        if cfg.get('save_weights_steps'):raise ValueError('Accumulation protocol has no snapshot readings')
        if cfg.get('logical_batches_per_update')!=6:raise ValueError('logical_batches_per_update is kept at its frozen value; the update size is accum_batches')
    elif p.get('accum') and cfg['steps']!=4000:raise ValueError('A step count other than 4000 requires the accumulation sampler')
    if cfg.get('recipe',{}):
        import probal_recipe
        probal_recipe.validate_config(cfg)
    if cfg.get('encoder') and cfg.get('set'):
        if cfg['supplement_family'] != cfg['encoder'] + '_' + cfg['set']:raise ValueError('Encoder/set/family mismatch')
        expected = 'set5' if cfg['set']!='set1' else 'xlsr_set1' if cfg['encoder']=='xlsr' else 'mms'
        if cfg['kernel'] != expected:raise ValueError('Encoder/set/kernel mismatch')
    expected_algorithm = {'CAGrad':'cagrad','MAFA':'mafa'}.get(cfg['method'],'legacy')
    if cfg.get('algorithm','legacy') != expected_algorithm:raise ValueError('Method/algorithm mismatch')
    return p
