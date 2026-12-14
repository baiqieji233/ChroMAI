"""Independent Composer v2 checkpoints with atomic writes and safe CPU reads."""
from __future__ import annotations
import math
import os
import logging
import shutil
from pathlib import Path
import tempfile
import time
import torch
from maichart.levare.family import (
    CONTINUOUS_FAMILIES, LEVARE_FAMILIES, LEVARE_SCHEMAS, LEVARE_V2_FAMILY, PHRASE_SCOPES,
    MUSIC_MODULES, music_policies,
)
from .codec import ComponentCodec
from . import hand_plan, intent_policy, spatial_policy
from .conditions import LEVEL_ONLY,RADAR_STYLE,condition_contract,policy_from_config
from .defaults import (
    FINETUNE_SCOPE_CHOICES, FUTURE_CONFIGURATION_CHOICES, configuration_view_fraction,
    FUTURE_CONFIGURATION_WEIGHT, AUDIO_WRITING_POLICIES, MOTION_WRITING_POLICIES,
    MUSICAL_RELATION_FRACTION, MUSICAL_RELATION_POLICY,
)

FAMILY="chart_composer_v2"
SCHEMA="maichart-composer-v2-checkpoint-v1"

def schema_for(family):
    if family in LEVARE_FAMILIES:
        return LEVARE_SCHEMAS[family]
    if family == FAMILY:
        return SCHEMA
    raise ValueError('Unknown checkpoint family')


def _replace_checkpoint(temporary, path):
    """Keep atomic publication while tolerating short Windows file locks."""
    delays = (.05, .1, .2, .4, .8, 1.6, 2., 2.)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(temporary, path)
            return
        except OSError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == len(delays):
                raise
            if attempt == 0:
                logging.getLogger(__name__).warning(
                    'Checkpoint temporarily locked (WinError %s); retrying atomic replacement: %s',
                    exc.winerror, path)
            time.sleep(delays[attempt])


def read(path):
    path=Path(path)
    try:
        payload=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower(): raise
        payload=torch.load(path,map_location="cpu",weights_only=True)
    if not isinstance(payload,dict): raise ValueError("Composer v2 checkpoint must be a dictionary")
    return payload

def save(path,payload):
    if payload.get("schema")!=schema_for(payload.get("family")):
        raise ValueError("Refusing to save a foreign Composer v2 checkpoint")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(descriptor,"wb") as stream:
            torch.save(payload,stream)
            stream.flush();os.fsync(stream.fileno())
        _replace_checkpoint(temporary,path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)

def save_epoch_snapshot(last_path, epoch, interval):
    """Archive a completed epoch without serializing GPU tensors a second time."""
    if interval <= 0 or epoch <= 0 or epoch % interval:
        return None
    last_path = Path(last_path)
    prefix = next((f for f in LEVARE_FAMILIES if last_path.name == f"{f}_last.pt"), "composer_v2")
    target = last_path.with_name(f"{prefix}_epoch_{epoch:03d}.pt")
    return copy_checkpoint(last_path, target)


def copy_checkpoint(last_path, target):
    """Publish an independent copy of an already committed checkpoint."""
    last_path, target = Path(last_path), Path(target)
    descriptor, temporary = tempfile.mkstemp(prefix=target.name+".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as destination, last_path.open("rb") as source:
            shutil.copyfileobj(source, destination, length=1024*1024)
            destination.flush()
            os.fsync(destination.fileno())
        _replace_checkpoint(temporary, target)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return target


def _group_updates(family, model_fields, weights, errors):
    """Reject a renamed v1 payload or an incomplete v2 export before generation."""
    supplied = {k.removeprefix('levare_group.'): v for k, v in weights.items()
                if isinstance(k, str) and k.startswith('levare_group.')}
    if family != LEVARE_V2_FAMILY:
        if supplied:
            errors.append('配置组权重与所声明的模型族不符')
        return 0
    width = model_fields.get('d_model')
    if type(width) is not int or width <= 0 or not supplied:
        errors.append('Levare v2 缺少配置组权重或模型宽度无效')
        return 0
    from maichart.levare.groups import ConfigurationGroups
    parallel = model_fields.get('levare_parallel_sweeps', False)
    author = model_fields.get('levare_author_context', False)
    preparation = model_fields.get('levare_preparation', False)
    reprise = model_fields.get('levare_reprise', False)
    phrasing = model_fields.get('levare_phrasing', False)
    motion = model_fields.get('levare_motion_reprise', False)
    interval = model_fields.get('levare_interval', False)
    response = model_fields.get('levare_response', bool(interval and reprise))
    if type(response) is not bool or response and not reprise or interval and reprise and not response:
        errors.append('Levare v2 节奏与时长呼应配置无效')
        return 0
    partner = model_fields.get('levare_partner', False)
    alignment = model_fields.get('levare_alignment', False)
    if type(alignment) is not bool or alignment and not partner:
        errors.append('Levare v2 整组走向配置无效')
        return 0
    if type(partner) is not bool or partner and not (motion and response):
        errors.append('Levare v2 双押配对配置无效')
        return 0
    if type(interval) is not bool or interval and not phrasing:
        errors.append('Levare v2 落音间隔预判配置无效')
        return 0
    if type(motion) is not bool or motion and not reprise:
        errors.append('Levare v2 相对走向配置无效')
        return 0
    if type(phrasing) is not bool or phrasing and not author:
        errors.append('Levare v2 采音与动作衔接配置无效')
        return 0
    if type(reprise) is not bool or reprise and not author:
        errors.append('Levare v2 乐句呼应配置无效')
        return 0
    if type(preparation) is not bool or preparation and not author:
        errors.append('Levare v2 局部压力与铺垫配置无效')
        return 0
    if type(author) is not bool or author and not (parallel and model_fields.get('levare_action_selection')):
        errors.append('Levare v2 分段成稿记忆设置无效')
        return 0
    if type(parallel) is not bool:
        errors.append('Levare v2 并行扫键设置无效')
        return 0
    with torch.device('meta'):
        expected = ConfigurationGroups(width, parallel_sweeps=parallel, author_context=author,
                                       preparation=preparation, reprise=reprise, phrasing=phrasing,
                                       motion_reprise=motion, interval=interval, response=response,
                                       partner=partner, alignment=alignment).state_dict()
    if supplied.keys() != expected.keys() or any(
        not isinstance(supplied[k], torch.Tensor) or supplied[k].shape != v.shape
        for k, v in expected.items()
    ):
        errors.append('Levare v2 配置组权重缺失或尺寸不符')
        return 0
    counter = supplied['updates']
    if counter.dtype != torch.long or counter.device.type == 'meta' or int(counter) < 0:
        errors.append('Levare v2 配置组更新计数无效')
        return 0
    if preparation:
        count = supplied['preparation.updates']
        if count.dtype != torch.long or count.device.type == 'meta' or int(count) < 0:
            errors.append('Levare v2 铺垫更新计数无效')
            return 0
    if phrasing:
        count = supplied['phrasing.updates']
        if count.dtype != torch.long or count.device.type == 'meta' or int(count) < 0:
            errors.append('Levare v2 采音与动作衔接更新计数无效')
            return 0
    if reprise:
        slopes = supplied['reprise.slopes']
        if (slopes.device.type == 'meta' or not slopes.is_floating_point()
                or not torch.isfinite(slopes).all()):
            errors.append('Levare v2 乐句呼应权重无效')
            return 0
    for active, module, label in ((motion, 'motion_reprise', '相对走向'), (interval, 'interval', '落音间隔预判'),
                                  (partner, 'partner', '双押配对'), (alignment, 'alignment', '整组走向')):
        if not active:
            continue
        gain = supplied[module + '.gain']
        if gain.device.type == 'meta' or not gain.is_floating_point() or not torch.isfinite(gain).all():
            errors.append(f'Levare v2 {label}权重无效')
            return 0
    if response:
        gain = supplied['response.gain']
        if gain.device.type == 'meta' or not gain.is_floating_point() or not torch.isfinite(gain).all():
            errors.append('Levare v2 节奏与时长呼应权重无效')
            return 0
    return int(counter)


def inspect_payload(payload):
    errors=[]
    family = payload.get('family')
    if family not in CONTINUOUS_FAMILIES or payload.get("schema")!=schema_for(family):
        errors.append("检查点格式与模型族不匹配，请选择 Composer v2、Levare v1 或 Levare v2 权重")
    config=payload.get("model_config") or payload.get("config")
    if not isinstance(config,dict): errors.append("缺少模型配置")
    training = payload.get('training_contract')
    saved_training = training if isinstance(training, dict) else {}
    from .intensity import POLICIES as CURVE_POLICIES, ENHANCED as ENHANCED_CURVE
    model_fields = config if isinstance(config, dict) else {}
    if model_fields.get('family', FAMILY) != family:
        errors.append('模型权重与配置的模型族不一致')
    if family in LEVARE_FAMILIES and (not {'levare_codes.weight','levare_preference_score.weight','levare_human_evidence'}.issubset(
            payload.get('model_state_dict') or {}) or model_fields.get('sequence_policy') != 'continuous_events_v1'):
        errors.append('缺少 Levare 构思权重或连续事件配置')
    continuous = model_fields.get('sequence_policy') == 'continuous_events_v1'
    intent = model_fields.get('intent_policy', 'off')
    if (intent not in intent_policy.CHOICES[1:] or (intent != 'off' and not continuous)
            or isinstance(training, dict) and saved_training.get('intent_policy', 'off') != intent):
        errors.append('编排构思设置与模型或训练合同不一致')
    weights = payload.get('model_state_dict')
    group_updates = _group_updates(family, model_fields, weights if isinstance(weights, dict) else {}, errors)
    local_norm = model_fields.get('levare_local_norm', False)
    levare_contract = saved_training.get('levare')
    preparation = model_fields.get('levare_preparation', False)
    reprise = model_fields.get('levare_reprise', False)
    motion_reprise = model_fields.get('levare_motion_reprise', False)
    phrasing = model_fields.get('levare_phrasing', False)
    interval = model_fields.get('levare_interval', False)
    response = model_fields.get('levare_response', bool(interval and reprise))
    partner = model_fields.get('levare_partner', False)
    alignment = model_fields.get('levare_alignment', False)
    # _group_updates checks dependencies and actual tensor shapes. Also
    # reject a missing, stale or unclaimed version for any active reader.
    saved_readers = levare_contract if isinstance(levare_contract, dict) else {}
    active = dict(reprise=reprise, motion_reprise=motion_reprise, phrasing=phrasing,
                  interval=interval, response=response, partner=partner, alignment=alignment)
    if any(active.values()) or saved_readers.keys() & MUSIC_MODULES.keys():
        for name, policy in music_policies().items():
            if not active[name] and name not in saved_readers:
                continue
            if family != LEVARE_V2_FAMILY or active[name] is not True or saved_readers.get(name) != policy:
                errors.append(MUSIC_MODULES[name] + '和检查点版本不匹配')
    if preparation or isinstance(levare_contract, dict) and 'preparation' in levare_contract:
        from maichart.levare.pressure import POLICY, VERSION
        from maichart.levare.landmarks import VERSION as MUSIC_VERSION
        if (family != LEVARE_V2_FAMILY or preparation is not True or not isinstance(levare_contract, dict)
                or levare_contract.get('preparation') != POLICY or levare_contract.get('pressure_teacher') != VERSION
                or levare_contract.get('audio_evidence') != MUSIC_VERSION):
            errors.append('局部压力、铺垫学习与音乐参考版本不匹配')
    if (type(local_norm) is not bool
            or local_norm and (family != LEVARE_V2_FAMILY or not model_fields.get('levare_author_context'))
            or isinstance(levare_contract, dict) and levare_contract.get('local_audio_normalization') != (
                'layer_norm_v1' if local_norm else None)):
        errors.append('局部音乐输出归一化与模型或训练合同不一致')
    phrase_writer = phrase_selector = False
    if isinstance(weights, dict) and family in LEVARE_FAMILIES:
        grounded = model_fields.get('levare_action_grounding', False)
        selection = model_fields.get('levare_action_selection', False)
        if (type(selection) is not bool or selection and not grounded or
                selection != any(k.startswith('levare_selector.') for k in weights)):
            errors.append('Levare 分段构思选择器与检查点配置不符')
        if selection is True:
            from maichart.levare.selection import ActionSelector
            with torch.device('meta'):
                expected = ActionSelector().state_dict()
            supplied = {k.removeprefix('levare_selector.'): v for k,v in weights.items() if k.startswith('levare_selector.')}
            if (expected.keys() != supplied.keys() or any(not isinstance(supplied[k], torch.Tensor)
                    or expected[k].shape != supplied[k].shape for k in expected)):
                errors.append('Levare 分段构思权重缺失或尺寸不符')
        local = weights.get('levare_local_action.weight')
        if (type(grounded) is not bool or grounded != (local is not None) or
                grounded and (not isinstance(local, torch.Tensor) or tuple(local.shape) != (32, model_fields.get('d_model')))):
            errors.append('Levare 局部动作编码权重与构思配置不符')
        free_codes = model_fields.get('levare_phrase_codes', False)
        free_weights = {k.removeprefix('levare_phrase.'): v for k, v in weights.items() if k.startswith('levare_phrase.')}
        if type(free_codes) is not bool or free_codes != bool(free_weights):
            errors.append('Levare 新构思的权重和配置不符')
        elif free_codes:
            from maichart.levare.phrase_codes import PhraseCodes
            width = model_fields.get('d_model')
            if type(width) is int and width > 0:
                with torch.device('meta'):
                    expected = PhraseCodes(width).state_dict()
                if expected.keys() == free_weights.keys() and all(isinstance(free_weights[k], torch.Tensor)
                        and expected[k].shape == free_weights[k].shape for k in expected):
                    writer, selector = (free_weights[k] for k in ('writer_updates', 'selector_updates'))
                    phrase_writer = writer.device.type != 'meta' and writer.dtype == torch.long and bool(writer > 0)
                    phrase_selector = phrase_writer and selector.dtype == torch.long and bool(selector > 0)
                else:
                    errors.append('Levare 新构思的权重缺失或尺寸不符')
            else:
                errors.append('Levare 新构思的模型宽度无效')
    plan=model_fields.get('hand_plan_policy','off')
    if (plan not in hand_plan.CHOICES[1:] or (plan!='off' and not continuous) or
            isinstance(training,dict) and saved_training.get('hand_plan_policy','off')!=plan):
        errors.append('手顺预判设置与训练合同不一致')
    if isinstance(weights,dict) and plan in hand_plan.CHOICES[2:]:
        width=model_fields.get('d_model')
        fields=len(hand_plan.FIELDS)
        classes=len(hand_plan.KINDS)+len(hand_plan.POSITIONS)
        required={'observe.weight': (fields,width), 'observe.bias': (fields,),
                  'predict.weight': (fields,width+fields if isinstance(width,int) else None),
                  'predict.bias': (fields,), 'execute.weight': (classes,fields*2)}
        for key,shape in required.items():
            value=weights.get('hand_plan.'+key)
            if not isinstance(value,torch.Tensor) or tuple(value.shape)!=shape:
                errors.append('手顺预判权重缺失或尺寸不符：'+key)
    if isinstance(weights,dict) and plan=='off' and any(key.startswith('hand_plan.') for key in weights):
        errors.append('检查点含手顺预判权重但未声明手顺预判策略')
    if isinstance(weights,dict):
        if plan in hand_plan.hand_memory.POLICIES:
            fields=len(hand_plan.hand_memory.FIELDS)*3
            qualified=payload.get('hand_memory_qualified',[])
            categories={f'{field}/{family}' for field in hand_plan.hand_memory.FIELDS for family in hand_plan.hand_memory.FAMILIES}
            if not isinstance(qualified,list) or any(not isinstance(field,str) or field not in categories for field in qualified):
                errors.append('手顺置信度留出验证字段不完整')
            for name,shape in (('readout.weight',(fields,width)),('readout.bias',(fields,)),
                               ('execute.weight',(classes,hand_plan.hand_memory.FEATURES))):
                tensor=weights.get('hand_memory.'+name)
                if not isinstance(tensor,torch.Tensor) or tuple(tensor.shape)!=shape:
                    errors.append('手顺记忆权重缺失或尺寸不符：'+name)
        elif any(k.startswith('hand_memory.') for k in weights):
            errors.append('检查点含未声明的手顺记忆权重')
    if isinstance(weights, dict) and intent == intent_policy.POLICY:
        from .intent import VARIANTS, WIDTH
        for name, shape in (('intent.codebook', (VARIANTS, WIDTH)),
                            ('intent.execute.weight', (model_fields.get('d_model'), WIDTH))):
            if not isinstance(weights.get(name), torch.Tensor) or tuple(weights[name].shape) != shape:
                errors.append('编排构思权重缺失或形状不匹配：' + name)
    relation_policy = saved_training.get('musical_relation_policy', 'off')
    relation_fraction = saved_training.get('musical_relation_fraction', MUSICAL_RELATION_FRACTION)
    future_policy = model_fields.get('future_configuration_policy', 'off')
    spatial = model_fields.get('spatial_policy', 'off')
    try:
        spatial_policy.resolve(spatial, saved=None, resume=False,
                               sequence=model_fields.get('sequence_policy'), writing=future_policy)
        if spatial == 'auto' or (isinstance(training,dict) and saved_training.get('spatial_policy','off') != spatial):
            errors.append('盘面几何训练合同与模型不一致')
    except ValueError as exc:
        errors.append(str(exc))
    future_weight = model_fields.get('future_configuration_weight', FUTURE_CONFIGURATION_WEIGHT)
    future_train_view_fraction = configuration_view_fraction(future_policy)
    scope = saved_training.get('finetune_scope', 'all')
    if (relation_policy not in ('off', MUSICAL_RELATION_POLICY) or (relation_policy != 'off' and not continuous)
            or type(relation_fraction) not in (int, float) or not math.isfinite(relation_fraction)
            or not 0 <= relation_fraction < 1):
        errors.append('Invalid Composer v2 musical relation training contract')
    if (future_policy not in FUTURE_CONFIGURATION_CHOICES[1:] or (future_policy != 'off' and not continuous)
            or type(future_weight) not in (int, float) or not math.isfinite(future_weight)
            or not 0 <= future_weight <= 1):
        errors.append('Invalid Composer v2 ordered future configuration')
    if isinstance(training, dict) and (
            saved_training.get('future_configuration_policy', 'off') != future_policy
            or saved_training.get('future_configuration_weight', FUTURE_CONFIGURATION_WEIGHT) != future_weight
            or saved_training.get('future_configuration_train_view_fraction', future_train_view_fraction)
            != future_train_view_fraction):
        errors.append('Ordered future training contract does not match model configuration')
    if (scope not in FINETUNE_SCOPE_CHOICES[1:] or (scope == 'music_reading' and not continuous)
            or (scope == 'intent_only' and intent == 'off')
            or (scope == 'levare_selection' and not model_fields.get('levare_action_selection'))
            or (scope in PHRASE_SCOPES and not model_fields.get('levare_phrase_codes'))):
        errors.append('Invalid Composer v2 fine-tuning scope')
    if isinstance(config,dict):
        if config.get('attention_normalization', 'off') not in ('off', 'qk_rms_v1'):
            errors.append('Unknown attention normalization policy')
        from .music_policy import POLICIES as MUSIC_POLICIES
        if config.get('music_context_policy','off') not in MUSIC_POLICIES:
            errors.append('Unknown Composer v2 music context policy')
        if config.get('music_context_policy')=='song_paired_v2' and config.get('sequence_policy')!='continuous_events_v1':
            errors.append('Paired music context requires continuous events')
        audio_block = config.get('local_audio_block_beats', 1)
        if (type(audio_block) is not int or audio_block not in (1, 2)
                or (audio_block == 2 and config.get('sequence_policy') != 'continuous_events_v1')):
            errors.append('局部音频编码配置与连续事件模型不匹配')
        for key in ('audio_layers','song_layers'):
            value=config.get(key,2)
            if not isinstance(value,int) or isinstance(value,bool) or value<1:
                errors.append('Invalid encoder depth: '+key)
        curve_policy=config.get('intensity_policy','off')
        if curve_policy not in ('off',*CURVE_POLICIES) or (curve_policy!='off' and config.get('sequence_policy')!='continuous_events_v1'):
            errors.append('强度曲线配置与连续事件合同不匹配')
        from .onset_policy import POLICY as ONSET_POLICY
        onset_policy = config.get('onset_readout_policy','off')
        if onset_policy not in ('off',ONSET_POLICY) or (onset_policy != 'off' and config.get('sequence_policy') != 'continuous_events_v1'):
            errors.append('独立声学读出配置与连续事件合同不匹配')
        from .rhythm_structure import POLICIES
        structure_policy = config.get('structure_policy','off')
        if structure_policy not in POLICIES or (structure_policy != 'off' and config.get('sequence_policy') != 'continuous_events_v1'):
            errors.append('节拍结构与对齐参考配置与连续事件合同不匹配')
        try:
            policy=policy_from_config(config)
            expected_condition_contract=condition_contract(policy)
            if payload.get('condition_contract') is not None and payload['condition_contract'] != expected_condition_contract:
                errors.append('Composer v2 condition contract does not match its model configuration')
            if policy == RADAR_STYLE and payload.get('condition_contract') != expected_condition_contract:
                errors.append('Radar / Style checkpoint requires an explicit condition contract')
        except ValueError as exc:
            errors.append(str(exc))
        for key in ("d_model","layers","nhead","dim_feedforward","max_tokens"):
            if not isinstance(config.get(key),int) or isinstance(config.get(key),bool) or config[key]<1:
                errors.append("Invalid model config: "+key)
        if config.get("audio_backend") not in {"mert","native"}: errors.append("Unknown audio backend")
        for key in ("window_beats","history_beats","future_beats"):
            value=config.get(key)
            if not isinstance(value,int) or isinstance(value,bool) or value<(1 if key=="window_beats" else 0):
                errors.append("Window lengths must be integral beats: "+key)
    codec=payload.get("codec")
    from .stream_codec import StreamCodec
    expected_codec=StreamCodec.schema if continuous else ComponentCodec.schema
    if not isinstance(codec,dict) or codec.get("schema")!=expected_codec: errors.append("缺少或不兼容的组件词表")
    if isinstance(codec,dict):
        tokens=codec.get("tokens")
        if not isinstance(tokens,list) or not tokens or any(not isinstance(token,str) for token in tokens) or len(set(tokens))!=len(tokens):
            errors.append("Invalid component vocabulary tokens")
    if not isinstance(payload.get("model_state_dict"),dict): errors.append("缺少模型权重")
    state=payload.get("training_state") or {}
    policy=config.get('condition_policy',LEVEL_ONLY) if isinstance(config,dict) else LEVEL_ONLY
    capabilities_contract=condition_contract(policy) if policy in (LEVEL_ONLY,RADAR_STYLE) else {}
    resume=not errors and all(isinstance(payload.get(key),dict) for key in ("optimizer_state_dict","rng_state","training_state","data_identity","training_contract"))
    if resume:
        resume=all(isinstance(state.get(key),int) and state[key]>=0 for key in ("epoch","batch_cursor","optimizer_steps","update_attempts"))
        resume=resume and all(key in payload["rng_state"] for key in ("python","numpy","torch","cuda"))
        if family == LEVARE_V2_FAMILY:
            from maichart.levare.groups import group_policy
            levare = saved_training.get('levare')
            resume = (resume and isinstance(levare, dict)
                      and levare.get('group_policy') == group_policy(model_fields)
                      and type(levare.get('group_horizon')) is int and levare['group_horizon'] > 0)
    return dict(schema=payload.get("schema"),family=payload.get("family"),model_family=payload.get("family"),
        valid=not errors,can_generate=not errors,can_init=not errors,can_train=not errors,can_resume=bool(resume),
        model_config=config or {},config=config or {},args=payload.get("args") or {},
        vocab_size=len(tokens) if not errors else None,
        training_contract=payload.get("training_contract") or {},
        training_capabilities=dict(musical_relation_policy=relation_policy, musical_relation_fraction=relation_fraction,
            intent_policy=intent, hand_plan_policy=plan,
            levare_phrase_writer=phrase_writer and family != LEVARE_V2_FAMILY,
            configuration_groups=not errors and family == LEVARE_V2_FAMILY,
            levare_group_updates=group_updates,
            levare_reprise=bool(not errors and reprise),
            levare_motion_reprise=bool(not errors and motion_reprise),
            levare_phrasing=bool(not errors and phrasing),
            levare_interval=bool(not errors and interval),
            levare_time_reprise=bool(not errors and response),
            levare_partner=bool(not errors and partner),
            levare_alignment=bool(not errors and alignment),
            levare_preparation=bool(not errors and preparation),
            spatial_policy=spatial,
            future_configuration_policy=future_policy, future_configuration_weight=future_weight,
            future_configuration_train_view_fraction=future_train_view_fraction, finetune_scope=scope),
        parameter_audit=payload.get('parameter_audit') or {},
        supervision_audit=payload.get('supervision_audit') or {},
        data_contract=payload.get("data_identity") or {},epoch=state.get("epoch",0),
        batch_cursor=state.get("batch_cursor",0),optimizer_steps=state.get("optimizer_steps",0),
        update_attempts=state.get("update_attempts",state.get("optimizer_steps",0)),
        inference_only=bool(payload.get("inference_only")),best_basis=payload.get("best_basis"),
        condition_contract=capabilities_contract,
        sequence_policy=model_fields.get('sequence_policy','window_v1'),
        generation_capabilities=dict(component_sequence=True,fine_note_strength=False,local_onset_guidance=False,
            levare_review=family in LEVARE_FAMILIES, phrase_intent=family in LEVARE_FAMILIES or intent == intent_policy.POLICY,
            configuration_groups=not errors and group_updates > 0,
            levare_reprise=bool(not errors and reprise and group_updates > 0
                                and torch.count_nonzero(weights['levare_group.reprise.slopes']).item()),
            levare_motion_reprise=bool(not errors and motion_reprise and group_updates > 0
                                       and torch.count_nonzero(weights['levare_group.motion_reprise.gain']).item()),
            levare_phrasing=bool(not errors and phrasing and group_updates > 0
                                 and int(weights['levare_group.phrasing.updates']) > 0),
            levare_interval=bool(not errors and interval and group_updates > 0
                                 and torch.count_nonzero(weights['levare_group.interval.gain']).item()),
            levare_alignment=bool(not errors and alignment and group_updates > 0
                                  and torch.count_nonzero(weights['levare_group.alignment.gain']).item()),
            levare_partner=bool(not errors and partner and group_updates > 0
                                and torch.count_nonzero(weights['levare_group.partner.gain']).item()),
            levare_time_reprise=bool(not errors and response and group_updates > 0
                                     and torch.count_nonzero(weights['levare_group.response.gain']).item()),
            levare_preparation=bool(not errors and preparation and group_updates > 0
                                    and int(weights['levare_group.preparation.updates']) > 0),
            levare_pace_review=bool(not errors and family == LEVARE_V2_FAMILY and preparation
                                    and group_updates > 0 and int(weights['levare_group.preparation.updates']) > 0
                                    and model_fields.get('intensity_policy') == ENHANCED_CURVE),
            levare_phrase_codes=phrase_selector and family != LEVARE_V2_FAMILY,
            local_writing_condition=future_policy in AUDIO_WRITING_POLICIES,
            motion_and_entry_condition=future_policy in MOTION_WRITING_POLICIES,
            intensity_curve=model_fields.get('intensity_policy','off') in CURVE_POLICIES,
            onset_readout=model_fields.get('onset_readout_policy','off')=='phase_audio_v1',
            rhythm_structure=model_fields.get('structure_policy','off')!='off',
            music_context=model_fields.get('music_context_policy','off')!='off',
            paired_music=model_fields.get('music_context_policy')=='song_paired_v2',
            entry_preview=model_fields.get('music_context_policy')=='song_paired_v2',
            continuous_time=continuous,
            condition_policy=policy,condition_keys=capabilities_contract.get('supported_keys',[]),
            radar_style=policy==RADAR_STYLE,automatic_conditions=policy==RADAR_STYLE),
        errors=errors,error="; ".join(errors) if errors else None)

def inspect(path):
    result=inspect_payload(read(path));result["path"]=str(Path(path).resolve());return result
