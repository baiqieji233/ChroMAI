"""Release defaults shared by the CLI and main-workbench adapters.

Checkpoint configuration remains authoritative for loading and exact resume.
"""

import math

from maichart.levare.family import LEVARE_FAMILIES, LEVARE_V1_FAMILY, LEVARE_V2_FAMILY, MUSIC_MODULES, PHRASE_SCOPES

PROFILE = 'composer_v2_phrase_music_20261109'
DEFAULT_TEMPO_DETECTION = 'auto_local'
TEMPO_DETECTION_CHOICES = (DEFAULT_TEMPO_DETECTION, 'auto', 'constant', 'legacy')
LR_SCHEDULES = ('cosine', 'linear', 'quadratic', 'exponential', 'constant')
TRAIN_DEFAULTS = dict(epochs=50, batch_size=8, grad_accumulation=8, lr=.0002,
    lr_schedule='cosine', warmup_steps=200, min_lr_ratio=.1, d_model=384, layers=8,
    nhead=8, dim_feedforward=1536, dropout=.1, window_beats=16, history_beats=16,
    future_beats=4, ticks_per_beat=48, max_tokens=2048, audio_backend='mert',
    prepare_device='auto', device='auto', precision='auto', validation_max_batches=0,
    checkpoint_interval_steps=500, save_every=5, early_stopping_patience=5, log_interval=20, seed=0, max_steps=0,
    limit_charts=0, cpu_threads=2, cuda_memory_budget_gb=0., audio_cache_gb=.25,
    activation_checkpointing='auto', attention_projection_packing='auto', decoder_flash_attention='off')
ENCODER_DEFAULTS = dict(audio_layers=4,song_layers=2)
MUSICAL_CONTEXT_POLICY = 'music_context_views_v1'
MUSICAL_CONTEXT_CHOICES = ('auto', 'off', MUSICAL_CONTEXT_POLICY)
MUSICAL_CONTEXT_PROBABILITY = .25
MUSICAL_RELATION_POLICY = 'musical_relations_v1'
MUSICAL_RELATION_CHOICES = ('auto', 'off', MUSICAL_RELATION_POLICY)
MUSICAL_RELATION_FRACTION = .3
BOUNDARY_WRITING = 'audio_writing_v4'
GRID_WRITING = 'audio_grid_v4'
GRID_WRITING_POLICIES = (GRID_WRITING, BOUNDARY_WRITING)
MOTION_WRITING_POLICIES = ('audio_writing_v3', *GRID_WRITING_POLICIES)
AUDIO_WRITING_POLICIES = ('audio_writing_v2', *MOTION_WRITING_POLICIES)
FUTURE_CONFIGURATION_POLICY = 'audio_writing_v3'
# Existing CLI callers also use the final choice as the recommended policy.
FUTURE_CONFIGURATION_CHOICES = ('auto', 'off', 'ordered_future_v1', 'audio_writing_v2',
                                *GRID_WRITING_POLICIES, FUTURE_CONFIGURATION_POLICY)
FUTURE_CONFIGURATION_WEIGHT = .05
FUTURE_CONFIGURATION_TRAIN_VIEW_FRACTION = .25
FINETUNE_SCOPE_CHOICES = ('auto', 'all', 'music_reading', 'intent_only', 'levare_selection', *PHRASE_SCOPES)


def resolve_music_learning(requested, family, mode, saved, scope, field):
    """Existing checkpoints acquire no new feedback without an explicit upgrade."""
    label = MUSIC_MODULES[field.removeprefix('levare_')]
    if field == 'levare_phrasing' and requested == 'interval':
        requested = 'on'
    if field == 'levare_interval':
        requested = {'interval': 'on', 'on': 'off'}.get(requested, requested)
    if field == 'levare_reprise' and requested in ('motion', 'rhythm', 'full', 'paired'):
        requested = 'on'
    if field == 'levare_motion_reprise':
        requested = {'motion': 'on', 'full': 'on', 'paired': 'on', 'rhythm': 'off', 'on': 'off'}.get(requested, requested)
    if requested not in ('auto', 'on', 'off'):
        raise ValueError(f'未知的{label}选项')
    inherited = (saved or {}).get(field, False)
    enabled = inherited if requested == 'auto' else requested == 'on'
    if enabled and family != LEVARE_V2_FAMILY:
        raise ValueError(f'{label}仅用于 Levare v2')
    if mode == 'resume' and enabled != inherited:
        raise ValueError(f'断点续训须沿用原{label}设置。升级请在新目录微调。')
    if inherited and not enabled:
        raise ValueError(f'已有{label}权重须保留。')
    if enabled and not inherited and scope != 'all':
        raise ValueError(f'首次启用{label}时请将微调范围设为「全部参数」。')
    return enabled


def music_learning_options(values, family, mode, saved, scope):
    """Each enhanced reader is selected with its base reader."""
    sources = {'levare_motion_reprise': 'levare_reprise', 'levare_interval': 'levare_phrasing'}
    result = {key: resolve_music_learning(values.get(sources.get(key, key), 'auto'),
                                           family, mode, saved, scope, key)
              for key in ('levare_reprise', 'levare_phrasing', *sources)}
    # Joint readers always included temporal recall. It can now be trained
    # without running the dense acoustic forecast, on the same event clock.
    previous = dict(saved or {})
    if previous.get('levare_reprise') and previous.get('levare_interval'):
        previous['levare_response'] = True
    option = values.get('levare_reprise', 'auto')
    request = 'auto' if option == 'auto' else 'off'
    if option in ('rhythm', 'full', 'paired') or result['levare_interval'] and result['levare_reprise']:
        request = 'on'
    result['levare_response'] = resolve_music_learning(request, family, mode, previous, scope, 'levare_response')
    pairs = 'auto' if option == 'auto' else 'on' if option == 'paired' else 'off'
    result['levare_partner'] = resolve_music_learning(pairs, family, mode, previous, scope, 'levare_partner')
    result['levare_alignment'] = resolve_music_learning(pairs, family, mode, previous, scope, 'levare_alignment')
    return result


def check_token_only_readers(saved, preparation, music):
    """Do not install readers that need a separate warm-up or their own supervision."""
    if saved.get('family') == LEVARE_V1_FAMILY:
        raise ValueError('从 Levare v1 首次升级到 v2 需要训练配置组。请先使用非零辅助任务比重，再从 v2 检查点微调。')
    if ((preparation and not saved.get('levare_preparation'))
            or (music['levare_phrasing'] and not saved.get('levare_phrasing'))
            or (music['levare_interval'] and not saved.get('levare_interval'))):
        raise ValueError('辅助任务比重为 0 时无法首次训练局部压力、采音或间隔预判。请设为自动沿用检查点，或使用非零比重升级。')


def resolve_preparation(requested, family, mode, saved, scope):
    """Fresh v2 opts in. An exact resume cannot change the acoustic grid."""
    if requested not in ('auto', 'on', 'off'):
        raise ValueError('未知的局部压力与铺垫学习选项')
    inherited = (saved or {}).get('levare_preparation', False)
    enabled = requested == 'on'
    if requested == 'auto':
        enabled = family == LEVARE_V2_FAMILY and (mode == 'fresh' or inherited)
    if enabled and family != LEVARE_V2_FAMILY:
        raise ValueError('局部压力与铺垫学习仅用于 Levare v2')
    if mode == 'resume' and enabled != inherited:
        raise ValueError('断点续训须沿用原局部压力与铺垫设置。升级请在新目录微调。')
    if inherited and not enabled:
        raise ValueError('已有铺垫权重须保留。生成时可以在编排构思中关闭引导。')
    if enabled and not inherited and scope != 'all':
        raise ValueError('首次启用局部压力与铺垫学习时请将微调范围设为「全部参数」。')
    return enabled


def resolve_levare_options(payload, family, mode):
    """Resolve the same learning switches in the workbench, preflight and trainer."""
    if family not in LEVARE_FAMILIES:
        return payload
    if payload.get('intent_policy', 'auto') not in ('auto', 'off'):
        raise ValueError('Levare 已集成全曲构思学习')
    scope = payload.get('finetune_scope', 'auto')
    if scope == 'intent_only':
        raise ValueError('Levare 请使用全参数、音乐读取连接或分段构思微调')
    if family == LEVARE_V2_FAMILY and scope in PHRASE_SCOPES:
        raise ValueError('Levare v2 联合学习配置组，请选择全部参数。旧构思专项适用于 Levare v1。')
    resolved = dict(payload, intent_policy='off', timing_recovery='off')
    # Exact resume and frozen scopes must inherit every supported parent option.
    if mode != 'fresh' and not (family == LEVARE_V2_FAMILY and mode == 'finetune' and scope in ('auto', 'all')):
        return resolved
    if mode == 'finetune' and str(resolved.get('levare_auxiliary_scale')) in ('0', '0.0'):
        # Keep the writer we loaded, including its ordinary token weighting.
        if resolved.get('musical_relation_policy', 'auto') == 'auto':
            resolved['musical_relation_policy'] = MUSICAL_RELATION_POLICY
        return resolved
    policies = dict(
        future_configuration_policy=BOUNDARY_WRITING,
        spatial_policy='disk_geometry_v1',
        hand_plan_policy='contact_memory_v2',
        music_context='song_paired_v2',
        rhythm_structure='aligned_rhythm_v2',
        onset_readout='phase_audio_v1',
    )
    if family == LEVARE_V2_FAMILY:
        policies.update(intensity_curve='rate_curve_enhanced_v1',
                        slide_route_learning='route_mix_v1',
                        musical_relation_policy=MUSICAL_RELATION_POLICY)
        if resolved.get('future_configuration_policy', 'auto') not in ('auto', *MOTION_WRITING_POLICIES):
            policies['spatial_policy'] = 'off'
    for key, value in policies.items():
        if resolved.get(key, 'auto') == 'auto':
            resolved[key] = value
    return resolved


def configuration_view_fraction(policy):
    if policy in AUDIO_WRITING_POLICIES:
        return 1.
    if policy == 'ordered_future_v1':
        return FUTURE_CONFIGURATION_TRAIN_VIEW_FRACTION
    return 0.


def resolve_musical_context(requested, probability=None, *, sequence_policy,
                            parent_contract=None, resume=False, family='chart_composer_v2'):
    """Resolve the training-only policy before preparing data or caches."""
    if requested not in MUSICAL_CONTEXT_CHOICES:
        raise ValueError('未知的按音乐组织配置策略')
    saved = parent_contract or {}
    saved_policy = saved.get('musical_context_policy', 'off')
    saved_probability = saved.get('musical_context_probability', MUSICAL_CONTEXT_PROBABILITY)
    continuous = sequence_policy == 'continuous_events_v1'
    policy = requested
    if requested == 'auto':
        policy = saved_policy if resume else MUSICAL_CONTEXT_POLICY if continuous else 'off'
    if policy not in ('off', MUSICAL_CONTEXT_POLICY):
        raise ValueError('未知的按音乐组织配置策略')
    if probability is None:
        probability = saved_probability if resume else MUSICAL_CONTEXT_PROBABILITY
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise ValueError('音乐独立练习比例须在 0 至 1 之间')
    if family in LEVARE_FAMILIES:
        # Levare uses its integrated planner. Disabled Composer augmentation
        # is omitted from the saved contract, but its effective CLI value is 0.
        if resume and (saved_policy != 'off' or policy != saved_policy):
            raise ValueError('Levare 断点续训需要沿用已关闭的音乐独立练习策略')
        return 'off', 0.
    if resume and (policy != saved_policy or probability != saved_probability):
        raise ValueError('更改按音乐组织配置或音乐独立练习比例需要使用新目录微调')
    if policy != 'off' and not continuous:
        raise ValueError('按音乐组织配置仅适用于 Composer v2 连续事件训练')
    return policy, float(probability)


def resolve_auxiliary_policy(requested, value, *, feature, choices, default,
                             sequence_policy, saved_config, resume, scope=None):
    """Resolve an optional continuous-event training feature."""
    if requested not in choices:
        raise ValueError(f'Unknown {feature} policy')
    value_key = 'fraction' if feature == 'musical_relation' else 'weight'
    saved_policy = saved_config.get(f'{feature}_policy', 'off')
    saved_value = saved_config.get(f'{feature}_{value_key}', default)
    continuous = sequence_policy == 'continuous_events_v1'
    policy = requested
    if policy == 'auto':
        policy = saved_policy if resume else choices[-1] if continuous else 'off'
        # Reading-only fine-tuning of an old ordered head must not silently
        # replace it with a larger writer in the estimator or the trainer.
        if feature == 'future_configuration' and (saved_policy in MOTION_WRITING_POLICIES or
                (scope == 'music_reading' and saved_policy == 'ordered_future_v1')):
            policy = saved_policy
    if policy not in choices[1:]:
        raise ValueError(f'Unknown saved {feature} policy')
    if value is None:
        value = saved_value if resume else default
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{feature}_{value_key} must be finite and nonnegative')
    if value_key == 'fraction' and value >= 1:
        raise ValueError(f'{feature}_{value_key} must be less than 1')
    if value_key == 'weight' and value > 1:
        raise ValueError(f'{feature}_{value_key} must be at most 1')
    if policy == 'off':
        value = default
    if resume and (policy != saved_policy or value != saved_value):
        raise ValueError(f'Changing {feature} requires --init-checkpoint in a new directory')
    if policy != 'off' and not continuous:
        raise ValueError(f'{feature} requires continuous event training')
    return policy, float(value)


def resolve_finetune_scope(requested, parent_contract, *, resume, initialized,
                           intent_policy='off', previous_intent='off', family='chart_composer_v2'):
    if requested not in FINETUNE_SCOPE_CHOICES:
        raise ValueError('Unknown fine-tuning scope')
    saved = parent_contract.get('finetune_scope', 'all')
    scope = (saved if resume else 'all') if requested == 'auto' else requested
    if (requested == 'auto' and initialized and not resume and intent_policy != 'off'
            and (previous_intent == 'off' or saved == 'intent_only')):
        scope = 'intent_only'
    if scope not in FINETUNE_SCOPE_CHOICES[1:]:
        raise ValueError('Unknown saved fine-tuning scope')
    if scope in ('levare_selection', *PHRASE_SCOPES) and (family not in LEVARE_FAMILIES or not (initialized or resume)):
        raise ValueError('仅训练构思选择需要从 Levare 检查点微调或续训')
    if resume and scope != saved:
        raise ValueError('Changing fine-tuning scope requires --init-checkpoint in a new directory')
    if scope == 'music_reading' and not (initialized or resume):
        raise ValueError('Music-reading fine-tuning requires --init-checkpoint')
    if scope == 'intent_only' and (intent_policy == 'off' or not (initialized or resume)):
        raise ValueError('仅训练编排构思需要在微调时启用编排构思，或沿用该实验的断点续训')
    return scope


GENERATION_DEFAULTS = dict(temperature=.9, top_p=.95, action_temperature=.9,
    action_top_p=.95, candidates=2, intercept_tap_on_slide=True,
    tap_on_slide_threshold_ms=200., intercept_slide_head_tap=False,
    touch_reachability_policy='palm_span_v1', touch_cohold_radius=180.,
    forward_feasibility='balanced_v1', forward_tap_on_slide_ms=150.,
    self_refine='off',configuration_recovery=False,
    count=1,parallel=1,cpu_threads=0,phrase_search='layout',phrase_rank_policy='music_flow_v1',phrase_beats=4.,phrase_commit_beats=2.,tempo_octave_policy='off',downbeat_alignment='off',record_candidate_probabilities=False)
EVALUATION_DEFAULTS=dict(limit_charts=2,max_batches=8,timing_rollouts=2,cpu_threads=2,
    window_sampling='spread',check_training_overlap=False)
MAX_BATCH_COUNT = 32
