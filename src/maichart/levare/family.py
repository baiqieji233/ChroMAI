LEVARE_V1_FAMILY = 'levare_v1'
LEVARE_V2_FAMILY = 'levare_v2'
LEVARE_SCHEMAS = {
    LEVARE_V1_FAMILY: 'maichart-levare-v1-checkpoint-v1',
    LEVARE_V2_FAMILY: 'maichart-levare-v2-checkpoint-v1',
}
LEVARE_FAMILIES = tuple(LEVARE_SCHEMAS)
SUPERVISION_WEIGHT_POLICY = 'single_chart_weight_v1'
CONTINUOUS_FAMILIES = ('chart_composer_v2', *LEVARE_FAMILIES)
GROUP_LOSSES = ('levare_group_loss', 'levare_recognition_loss', 'levare_selection_group_loss',
                'levare_interaction_loss', 'levare_execution_loss')

PHRASE_WRITER = 'levare_phrase_writer'
PHRASE_SELECTOR = 'levare_phrase_selector'
PHRASE_SCOPES = (PHRASE_WRITER, PHRASE_SELECTOR)


def supervision_weight_policy(parent_contract, *, resume):
    """An exact resume must keep the objective that produced its Adam moments."""
    if not resume:
        return SUPERVISION_WEIGHT_POLICY
    policy = parent_contract.get('levare', {}).get('supervision_weights')
    if policy not in (None, SUPERVISION_WEIGHT_POLICY):
        raise ValueError('无法识别检查点的 Levare v2 监督权重规则，请检查代码版本。')
    return policy


def resolve_demonstrations(requested, family, mode, scope, contract):
    """Only a new fine-tune may opt out of showing examples to the writer."""
    if requested not in ('auto', 'off'):
        raise ValueError('原谱构思示范仅支持自动或关闭。')
    if mode == 'resume' and family == LEVARE_V2_FAMILY:
        saved = contract.get('levare', {}).get('demonstrations', 'auto')
        if saved not in ('auto', 'off') or (requested != 'auto' and requested != saved):
            raise ValueError('断点续训须沿用检查点的原谱构思示范设置。')
        return saved
    if requested == 'off' and not (family == LEVARE_V2_FAMILY and mode == 'finetune'
                                    and scope in ('all', 'music_reading')):
        raise ValueError('关闭原谱构思示范只适用于 Levare v2 的全部参数或音乐读取连接微调。')
    return requested


def demonstration_probability(progress):
    return .5 * max(0., 1. - progress / .6)


def resolve_auxiliary_scale(requested, family, mode, scope, contract):
    """Zero is a separate token-only objective, never a zero times auxiliary loss."""
    saved = contract.get('levare', {}).get('auxiliary_scale', 1.) if mode == 'resume' and family == LEVARE_V2_FAMILY else 1.
    value = saved if requested in (None, 'auto') else requested
    if isinstance(value, bool) or str(value) not in ('1', '1.0', '0.5', '0.25', '0', '0.0'):
        raise ValueError('辅助任务比重应为 1、0.5、0.25 或 0。')
    value = float(value)
    if mode == 'resume' and value != saved:
        raise ValueError('断点续训须沿用检查点的辅助任务比重。')
    if value != 1. and (family != LEVARE_V2_FAMILY or mode not in ('finetune', 'resume')
                        or scope not in ('all', 'music_reading')):
        raise ValueError('调整辅助任务比重只适用于 Levare v2 的全部参数或音乐读取连接微调。')
    return value


# The same names identify configuration fields, optimizer blocks, state
# dict prefixes and the individual versioned entries in training contracts.
MUSIC_MODULES = {
    'reprise': '乐句呼应学习',
    'phrasing': '采音与动作衔接',
    'motion_reprise': '乐句呼应的相对走向',
    'interval': '落音间隔预判',
    'response': '节奏与时长呼应',
    'partner': '双押配对',
    'alignment': '整组走向',
}


def music_policies():
    """Keep model imports out of the default configuration-only path."""
    from . import intervals, partners, phrasing, relative_motion, reprise, responses
    return dict(reprise=reprise.POLICY, phrasing=phrasing.POLICY, motion_reprise=relative_motion.POLICY,
                interval=intervals.POLICY, response=responses.POLICY, partner=partners.POLICY,
                alignment=relative_motion.SEQUENCE_POLICY)


def group_options(config):
    """Both preview and sampling construct datasets without calling __init__."""
    return {name: True for name in ('parallel_sweeps', 'author_context', 'preparation', *MUSIC_MODULES)
            if getattr(config, 'levare_' + name, False)}


def dataset_type(family):
    if family == LEVARE_V2_FAMILY:
        from .group_data import LevareV2Dataset
        return LevareV2Dataset
    if family == LEVARE_V1_FAMILY:
        from .data import LevareDataset
        return LevareDataset
    if family == 'chart_composer_v2':
        from maichart.composer_v2.stream_data import StreamDataset
        return StreamDataset
    raise ValueError(f'Unknown continuous composer family: {family}')
