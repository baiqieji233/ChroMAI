// Run with node: verify persisted and older log-only fixed-validation records.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../src/maichart/webui/static/app.js'), 'utf8');
function extract(start, end) { return source.slice(source.indexOf(`function ${start}(`), source.indexOf(`function ${end}(`)); }
const resumeError = vm.runInNewContext(extract('composerV2ResumeWorkError', 'applyComposerV2Inspection') +
  '\ncomposerV2ResumeWorkError');
const capped = {valid:true, epoch:2, optimizer_steps:49, update_attempts:50};
assert.match(resumeError(capped, 4, 50), /填 0/);
assert.equal(resumeError(capped, 4, 0), '');
assert.equal(resumeError(capped, 4, 51), '');
assert.match(resumeError(capped, 2, 0), /已完成总目标/);
const handPolicyDefinition = source.match(/^const handPolicyNames = \{[^}]+\};/m)?.[0];
assert.ok(handPolicyDefinition, 'Missing hand policy names in app.js');
const definitions = handPolicyDefinition + '\n' + extract('trainingMetricNumber', 'formatTrainingMetricCount') +
  extract('composerV2TrainingView', 'renderComposerV2TrainingMetrics');
const rows = [500, 1000].map((step, index) => ({stage: 'checkpoint_validation', optimizer_steps: step,
  epoch: 1, batch: step*4, total: 10000, validation_loss: .8+index*.1,
  validation_nonphase_time_loss: .5+index*.2, validation_phase_loss: 1.5-index*.1, validation_sec: 20}));
const training = {stage: 'training', epoch: 1, batch: 4000, total: 10000, optimizer_steps: 1000,
  loss: .8, epoch_processed_batches: 4000, epoch_elapsed_sec: 2000};
function view(task) { return vm.runInNewContext(definitions+'\ncomposerV2TrainingView(task)', {task}); }
function card(result, name) { return result.cards.flatMap(group=>group[1]).find(row=>row[0]===name)?.[1]; }
const turnView = view({status:'running',result:{model_family:'levare_v2',
  effective_settings:{model_family:'levare_v2',levare_transitions:'on'},
  composer_v2_training_metrics:{...training,levare_losses:{levare_transition_loss:.1},
      levare_transition_counts:{kept:90,changed:12,pairs:7}},
  composer_v2_checkpoint_validation:{...rows[1],validation_continuity:{kind_changed:{hits:4,count:10}},
      validation_transition_candidates:{changes:10,misses:6,recoverable:2,same_kind:3}}}});
assert.equal(card(turnView,'本次运行 · 延续 / 转折'),'90 / 12');
assert.equal(card(turnView,'转折未命中时，换候选可命中'),'2 / 6');
assert.equal(card(turnView,'转折未命中时，三个候选首选相同'),'3 / 6');
const persisted = view({status:'running', result:{epoch_target:20, composer_v2_training_metrics:training,
  composer_v2_checkpoint_validation:rows[1], composer_v2_validation_history:rows,
  composer_v2_stage:'training'}});
assert.equal(card(persisted, '最近固定验证步'), '1000');
assert.equal(card(persisted, '固定片段非相位时序 loss'), '0.7000');
assert.equal(persisted.validationHistory.length, 2);
const lastEpoch = {stage:'epoch_complete', epoch:3, optimizer_steps:3060,
  validation_loss:.212367, validation_component_loss:.333};
for (const result of [
  {composer_v2_checkpoint_validation:rows[1], composer_v2_epoch_metrics:lastEpoch},
  {composer_v2_validation_history:rows, composer_v2_epoch_history:[lastEpoch],
    composer_v2_epoch_metrics:{epoch:4, optimizer_steps:4080, validation_loss:null}},
]) {
  const latest = view({status:'running', result:{...result,
    composer_v2_training_metrics:{...training, levare_demo_probability:0}}});
  assert.equal(card(latest,'最近固定验证步'),'3060');
  assert.equal(card(latest,'固定片段配置 loss（无构思示范）'),'0.3330');
  assert.equal(card(latest,'最近一步原谱构思示范概率（上限）'),'0.00%');
  assert.equal(latest.validationHistory.at(-1).optimizer_steps,3060);
}
const older = view({status:'running', result:{epoch_target:20}, logs:[training,...rows,rows[1]]
  .map(row=>'[12:00:00] composer_v2_progress '+JSON.stringify(row))});
assert.equal(card(older, '固定片段验证 loss'), '0.9000');
assert.equal(older.validationHistory.length, 2);
const during = view({status:'running', result:{epoch_target:20, composer_v2_training_metrics:training,
  composer_v2_validation_history:rows, composer_v2_stage:'validation',
  composer_v2_validation:{scope:'checkpoint', started_unix:Date.now()/1000}}});
assert.equal(card(during, '本轮预计剩余'), '约 51 分钟');
const empty = view({status:'queued',result:{}});
const timed = view({status:'running', result:{composer_v2_training_metrics:{...training,
  recent_training_timing:{batches:120,wall_sec_per_batch:.91,forward_ms_per_batch:301.2,
    backward_ms_per_batch:457.8,optimizer_ms_per_attempt:108.2,edit_batches:15,writer_pair_batches:30,
    single_replay_batches:78,local_replay_batches:12}}}});
assert.equal(card(timed,'反向传播（毫秒 / 批）'),'457.8');
assert.equal(card(timed,'优化器（毫秒 / 次更新尝试）'),'108.2');
assert.equal(card(timed,'补写批 / 构思对照批'),'15 / 30');
assert.equal(card(timed,'低显存下重算局部音乐的批数'),'12');
assert.equal(card(older,'反向传播（毫秒 / 批）'),undefined);
const oldIntervals = [{...training, batch:120, optimizer_steps:20, data_sec:12, compute_sec:100},
  {...training, batch:240, optimizer_steps:40, data_sec:24, compute_sec:208}];
const legacySpeed = view({status:'running',result:{},logs:oldIntervals.map(row=>'composer_v2_progress '+JSON.stringify(row))});
assert.equal(card(legacySpeed,'训练循环（秒 / 批）'),'1.000');
assert.equal(card(legacySpeed,'计算与等待（秒 / 批）'),'0.900');
assert.equal(card(empty, '固定片段非相位时序 loss'), '未记录');
assert.equal(empty.validationHistory.length, 0);
const levare = view({status:'completed', result:{
  model_family:'levare_v2',
  composer_v2_stage:'training',
  composer_v2_checkpoint_validation:{...rows[1],validation_group_choices:[0,42,0],
    validation_group_relations:{slide:{hits:4,total:9},hold:{hits:0,total:0},chord:{total:2}}},
  composer_v2_training_metrics:{...training,levare_group_updates:80,
    levare_losses:{levare_recognition_loss:.32,levare_group_loss:.56}},
  composer_v2_hand_labels:{train:{unique_selected:28,hits:26,built:2,no_labels:3}},
}});
assert.doesNotMatch(levare.status,/训练中|正在估算/);
assert.equal(card(levare,'编排构思学习'),'全曲构思与配置组');
assert.equal(card(levare,'动作辨认损失'),'0.3200');
assert.equal(card(levare,'验证时各候选位首选次数（不采样）'),'0 / 42 / 0');
assert.equal(card(levare,'Slide'),'4 / 9');
assert.equal(card(levare,'Hold'),'无样本');
assert.equal(card(levare,'多押'),'未记录');
assert.equal(card(levare,'同向等距移动'),undefined);
assert.match(levare.note,/分项分母不能相加/);
const tokenOnly = view({status:'running', result:{
  model_family:'levare_v2', effective_settings:{levare_auxiliary_scale:0,hand_plan_policy:'contact_memory_v2'},
  composer_v2_runtime:{spatial_policy:'disk_geometry_v1',future_configuration_policy:'audio_writing_v4'},
  composer_v2_training_metrics:{...training,objective_loss:.8,component_loss:.47,levare_demo_probability:0,
    curve_loss:0,hand_plan_loss:0,future_configuration_loss:0,slide_geometry_loss:0,
    levare_losses:{levare_recognition_loss:0,levare_group_loss:0,levare_preparation_loss:0}},
  composer_v2_checkpoint_validation:{...rows[1],validation_curve_loss:.12,validation_hand_plan_loss:.23,
    validation_curve_mae:[.43,.18],validation_curve_extremes:[.37,.15],
    validation_future_configuration_loss:.34,validation_slide_geometry_loss:.45,validation_levare_group_loss:.56,
    validation_pressure_mae:1.3,validation_group_choices:[2,0,7]},
  composer_v2_hand_labels:{validation:{unique_selected:10,hits:9,built:1,no_labels:0}},
}});
assert.match(card(tokenOnly,'辅助任务比重'),/0 倍.*仅主任务/);
assert.equal(card(tokenOnly,'盘面走势预测'),'Slide 轨迹与前文走势');
assert.equal(card(tokenOnly,'编排构思预测'),'全曲构思与配置组');
assert.match(card(tokenOnly,'局部写法预测'),/不计算写法损失/);
assert.ok(tokenOnly.cards.some(([title])=>title==='盘面走势验证'));
assert.equal(card(tokenOnly,'反向传播总目标'),'0.8000');
assert.equal(tokenOnly.slideSteps.length,0);
assert.equal(card(tokenOnly,'配置 token loss（同一累计范围）'),'0.4700');
for (const key of ['训练写法 loss','训练动作 loss','曲线训练 loss','Slide 轨迹训练 loss（累计）',
                   '动作辨认损失','配置组总损失','铺垫写法选择损失','按原比重计算的总目标（仅对照）'])
  assert.equal(card(tokenOnly,key),undefined,key);
assert.equal(card(tokenOnly,'曲线验证 loss'),'0.1200');
assert.equal(card(tokenOnly,'出音频率平均误差（次/秒）'),'0.4300');
assert.equal(card(tokenOnly,'同拍额外物量平均误差（个/秒）'),'0.1800');
assert.equal(card(tokenOnly,'密段平均误差（组/秒）'),'0.3700');
const curveEpoch={...lastEpoch,validation_curve_loss:.22,validation_curve_mae:[.5,.4],validation_curve_extremes:[.3,.2]};
for (const [step, loss, error] of [[2000,'0.2200','0.5000'],[4000,'0.1200','未记录']]) {
  // Older intermediate checks omit MAE. Never combine them with an older epoch's MAE.
  const result=view({status:'running',result:{composer_v2_epoch_metrics:curveEpoch,
    composer_v2_checkpoint_validation:{...rows[1],optimizer_steps:step,validation_curve_loss:.12}}});
  assert.equal(card(result,'曲线验证 loss'),loss);
  assert.equal(card(result,'出音频率平均误差（次/秒）'),error);
  assert.equal(card(result,'密段平均误差（组/秒）'),step>curveEpoch.optimizer_steps?undefined:'0.3000');
}
assert.equal(card(tokenOnly,'验证动作 loss'),'0.2300');
assert.equal(card(tokenOnly,'验证写法 loss'),'0.3400');
assert.equal(card(tokenOnly,'Slide 轨迹验证 loss'),'0.4500');
assert.equal(card(tokenOnly,'验证配置组损失'),'0.5600');
assert.equal(card(tokenOnly,'验证压力误差（加权音符 / 秒）'),'1.3000');
assert.equal(card(tokenOnly,'验证时各候选位首选次数（不采样）'),'2 / 0 / 7');
assert.equal(card(tokenOnly,'已有缓存 / 本次新建'),'9 / 1');
const multi = view({status:'completed', result:{
  model_family:'levare_v2', composer_v2_stage:'training',
  composer_v2_checkpoint_validation:{...rows[1],
    validation_continuity:{
      clock:{hits:33,count:40},clock_kept:{hits:16,count:20},clock_changed:{hits:1,count:5},
      kind:{hits:30,count:41},kind_kept:{hits:8,count:9},kind_changed:{hits:0,count:0},
      clock_and_kind:{hits:24,count:40},
    },
    validation_pressure_mae:1.7,validation_pressure_direction:.65,
    validation_pressure_flat:.15,validation_pressure_opposite:.2,
    validation_pressure_prior_mae:2.,validation_pressure_prior_direction:.55,
    validation_group_starts:{all:{before:.51,after:.535,history_before:.49,history_after:.52,count:10}},
    validation_group_relations:{
    paired_sweep:{total:5,hits:0,detected:5,predicted:6},
    moving_trill:{total:9,hits:1,detected:8,predicted:8},
    pivot_trill:{total:0,hits:0,detected:0,predicted:1},
  }},
  composer_v2_training_metrics:{...training,levare_group_updates:80,levare_author_lr:.0001,
    levare_losses:{levare_group_loss:.51,levare_pressure_loss:.17,levare_preparation_loss:.25}},
}});
assert.equal(card(multi,'双押同向位移'),'认出 5 / 5，误报 1');
assert.equal(card(multi,'完整拍位'),'82.5%（33/40）');
assert.equal(card(multi,'等间隔后变节奏'),'20.0%（1/5）');
assert.equal(card(multi,'打破前面规律的类型'),'本次没有可核对位置');
assert.equal(card(multi,'拍位与起手类型都对'),'60.0%（24/40）');
assert.ok(!levare.cards.some(([title])=>title.includes("跟随与变化")));
assert.equal(card(multi,'铺垫写法选择损失'),'0.2500');
assert.equal(card(multi,'验证压力误差（加权音符 / 秒）'),'1.7000');
assert.equal(card(multi,'验证明显起伏方向命中率'),'65.0%');
assert.equal(card(multi,'预测过平 / 方向相反'),'15.0% / 20.0%');
assert.equal(card(multi,'只用强化曲线折算时的误差'),'2.0000');
assert.equal(card(multi,'只用强化曲线折算时的方向命中率'),'55.0%');
assert.equal(card(multi,'位移交互'),'认出 8 / 9，误报 0');
assert.equal(card(multi,'轴交互'),'认出 0 / 0，误报 1');
assert.equal(card(multi,'新增成稿记忆与动作连接学习率'),'0.00010000');
assert.equal(card(multi,'真实起手排在其他位置前的比例（定拍前 → 定拍后）'),'51.0% → 53.5%（10 处）');
assert.equal(card(multi,'对照 · 动作、节奏与段落位置（定拍前 → 定拍后）'),'49.0% → 52.0%');
assert.match(multi.note,/50% 接近随机排序/);
const generation = vm.runInNewContext(extract('composerGenerationSummary','renderTaskResults')+
  '\ncomposerGenerationSummary',{composerFamilyLabel:()=> 'Levare v2'});
const singleSummary = generation({kind:'composer_v2_generate', result:{composer_v2_report:{
  levare_review:{status:'completed', accepted_transactions:1, remaining_reported_hard:2},
  levare_preparation:{enabled:true},
  music_gap_recovery:{policy:'review_end_v1',count:1},
  configuration_groups:{enabled:true,observable:7,recognized:6,overlapping:1,changed_after_timing:3},
}}});
assert.match(singleSummary,/确定拍位后有 3 组更换了候选写法/);
assert.match(singleSummary,/预测和成稿曲线/);
assert.match(singleSummary,/2 处按当前设置仅提示的硬冲突/);
assert.match(singleSummary,/重新选择收尾 1 次/);
assert.equal(card(older,'验证频率'),'未记录');
const saved = stage => view({status:'running',result:{composer_v2_training_metrics:training,
  composer_v2_stage:stage,effective_settings:{validation_every_saves:0}}});
assert.match(saved('saving').status,/正在保存检查点/);
assert.match(saved('checkpoint').status,/检查点已保存/);
assert.equal(card(saved('epoch_complete'),'验证频率'),'仅每轮结束时');
assert.equal(card(levare,'含有效配置组的更新步数（累计）'),'80');
assert.equal(card(levare,'已有缓存 / 本次新建'),'26 / 2');
assert.equal(card(levare,'整个任务预计剩余'),'本次任务已结束');
const completion = vm.runInNewContext(extract('strictInnerSummary','requireV2ExhaustionSupport')+
  '\ncomposerV2CompletionMessage',{composerFamilyLabel:()=> 'Levare v2'});
const batchMessage = strict_inner => completion({result:{composer_v2_batch:{
  charts:[],completed:3,count:3,strict_inner}}});
assert.match(batchMessage({mode:'report',checked:2,confirmed:3,uncertain:4,failed:1}),
  /已检查 2 张，成稿确认 3 处，待核对 4 处，1 张未完成检查/);
assert.doesNotMatch(batchMessage({mode:'report',checked:0,failed:3}),/确认 0 处/);
assert.doesNotMatch(batchMessage(undefined),/严格内无/);
const fields = {};
for (const [id,value] of Object.entries({Epochs:4,LimitCharts:0,MaxSteps:0,ValidationMaxBatches:128,
  BatchSize:4,GradAccumulation:8,Precision:'bf16',ActivationCheckpointing:'auto',AudioCacheGb:2,
  PresetStatus:''})) fields['#v2Train'+id]={value:String(value),dataset:{}};
fields['#modelFamily']={value:'levare_v2'};
const form = {element:key=>fields[key],currentTrainingMode:()=> 'fresh',markActivePresetChip(){},
  updateTrainingControls(){},invalidateTrainingSourcePreview(){},saveSettings(){},window:{},
  currentModelFamily:()=> 'levare_v2',composerFamilyLabel:()=> 'Levare v2'};
const uiTraining = source.slice(0,source.indexOf('function assertV2AutoQualitySources('));
const html=fs.readFileSync(path.join(__dirname,'../src/maichart/webui/static/index.html'),'utf8');
const scaleOptions=html.match(/<select id="v2TrainLevareAuxiliaryScale">([\s\S]*?)<\/select>/)[1];
assert.match(scaleOptions,/<option value="1" selected>/);
assert.match(scaleOptions,/<option value="0">0 倍（仅主任务）/);
const trainInputs = {'#v2TrainLevareDemonstrations':'off','#v2TrainLevareAuxiliaryScale':'0.25'};
function trainingContext(family,mode,disabled=false,contract={}) {
  return {
    currentModelFamily:()=>family, currentTrainingMode:()=>mode,
    checkpointInspection:{key:'check',data:{valid:true,training_contract:contract}},currentCheckpointKey:()=>'check',
    trainingSourcePaths:()=>({}),selectedTrainingManifests:()=>[],
    checkedOrDefault:(_,fallback)=>fallback,element:()=>({disabled}),
    valueOrDefault:(id,fallback)=>trainInputs[id]??fallback,
  };
}
function readTraining(...args) {
  return vm.runInNewContext(uiTraining+'\ncomposerV2TrainingPayload()', trainingContext(...args));
}
const fine = readTraining('levare_v2','finetune');
assert.equal(fine.levare_demonstrations,'off');
assert.equal(Number(fine.levare_auxiliary_scale),.25);
trainInputs['#v2TrainLevareTransitions']='on';
trainInputs['#v2TrainLevareDemonstrations']='auto';
for (const mode of ['fresh','finetune']) {
  const paired = readTraining('levare_v2',mode);
  assert.equal(paired.levare_transitions,'on');
  assert.equal(paired.levare_demonstrations,'off');
}
for (const other of [readTraining('levare_v1','finetune'),readTraining('levare_v2','resume')])
  assert.ok(!('levare_transitions' in other));
trainInputs['#v2TrainLevareTransitions']='auto';
for (const other of [readTraining('levare_v2','fresh'),readTraining('levare_v2','resume'),
                     readTraining('levare_v2','finetune',true),readTraining('levare_v1','finetune'),
                     readTraining('chart_composer_v2','finetune')]) {
  assert.ok(!('levare_demonstrations' in other) && !('levare_auxiliary_scale' in other));
}
Object.assign(trainInputs,{'#v2TrainLevareDemonstrations':'auto','#v2TrainLevareAuxiliaryScale':'0',
  '#levarePreferencesPath':'previous.jsonl'});
for (const scope of ['auto','all','music_reading']) {
  trainInputs['#v2TrainFinetuneScope']=scope;
  const context=trainingContext('levare_v2','finetune');
  context.selectedTrainingManifests=()=>['a','b'];
  context.mechanicsTrainingSources=()=>['b'];
  context.datasetWorkspaceState={autoQualityExcluded:new Set()};
  const inputs=vm.runInNewContext(uiTraining+'\ncomposerV2TrainingPayload()',context);
  assert.equal(inputs.levare_auxiliary_scale,'0');
  assert.ok(!('levare_transitions' in inputs));
  assert.equal(inputs.levare_demonstrations,'off');
  assert.ok(!('levare_preferences' in inputs));
  assert.equal(inputs.mechanics_manifests.join(','),'b');
  const check=vm.runInNewContext(uiTraining+extract('assertV2AutoQualitySources','composerV2GenerationPayload')+
    '\nassertV2AutoQualitySources',{...context,handPlanEnabled:()=>false});
  assert.throws(()=>check(inputs,{levare_v2_auxiliary_scale:true}),/不支持辅助任务比重 0 倍/);
  check(inputs,{levare_v2_token_only:true,composer_v2_hand_plan:true});
}
const inherited=readTraining('levare_v2','resume',true,{levare:{auxiliary_scale:0,demonstrations:'off'}});
for (const key of ['levare_preferences','levare_auxiliary_scale','levare_demonstrations'])
  assert.ok(!(key in inherited));
trainInputs['#v2TrainFinetuneScope']='levare_selection';
for (const other of [readTraining('levare_v2','finetune'),readTraining('levare_v2','fresh'),
    readTraining('levare_v2','resume',true),readTraining('levare_v1','finetune')]) {
  assert.ok(!('levare_demonstrations' in other) && !('levare_auxiliary_scale' in other));
  assert.equal(other.levare_preferences,'previous.jsonl');
}
trainInputs['#v2TrainFinetuneScope']='all';
trainInputs['#v2TrainLevareAuxiliaryScale']='0.5';
assert.equal(readTraining('levare_v2','finetune').levare_preferences,'previous.jsonl');
assert.equal(readTraining('levare_v2','finetune').levare_demonstrations,'auto');
const controls = {};
for (const id of ['levareTransitionsField','v2TrainLevareTransitions','levareAuxiliaryScaleField','levareDemonstrationsField','v2TrainLevareAuxiliaryScale',
    'v2TrainLevareDemonstrations','levarePreferencesPath','levarePreferencesFile','levarePreferencesHelp'])
  controls['#'+id]={dataset:{},querySelector:()=>({}),value:trainInputs['#'+id]};
const controlContext = {...trainingContext('levare_v2','finetune'),
  element:id=>controls[id],valueOrDefault:(id,defaultValue)=>controls[id]?.value??defaultValue};
const updateFields = vm.runInNewContext(uiTraining+extract('updateLevareAuxiliaryControls','updateTrainingControls')+
  extract('applyComposerV2Inspection','trainingMetricNumber')+
  '\n()=>{if(currentTrainingMode()==="resume")applyComposerV2Inspection(checkpointInspection.data);updateLevareAuxiliaryControls();}',
  controlContext);
const scaleControl=controls['#v2TrainLevareAuxiliaryScale'];
scaleControl.value='0';
updateFields();
assert.equal(scaleControl.disabled,false);
assert.equal(controls['#levareDemonstrationsField'].hidden,true);
assert.equal(controls['#v2TrainLevareDemonstrations'].disabled,true);
assert.equal(controls['#levarePreferencesFile'].disabled,true);
assert.equal(controls['#levarePreferencesPath'].disabled,true);
assert.equal(controls['#levareTransitionsField'].hidden,true);
scaleControl.value='0.5';
updateFields();
assert.equal(controls['#levareDemonstrationsField'].hidden,false);
assert.equal(controls['#v2TrainLevareDemonstrations'].disabled,false);
assert.equal(controls['#levarePreferencesFile'].disabled,false);
assert.equal(controls['#levarePreferencesPath'].disabled,false);
assert.equal(controls['#levarePreferencesPath'].value,'previous.jsonl');
controls['#v2TrainLevareTransitions'].value='on';
updateFields();
assert.equal(controls['#levareTransitionsField'].hidden,false);
assert.equal(controls['#levareDemonstrationsField'].hidden,true);
controls['#v2TrainLevareTransitions'].value='auto';
controlContext.currentTrainingMode=()=> 'resume';
controlContext.checkpointInspection.data.training_contract={levare:{transitions:'paired_continuations_v1',demonstrations:'off'}};
updateFields();
assert.equal(controls['#v2TrainLevareTransitions'].value,'on');
assert.equal(controls['#v2TrainLevareTransitions'].disabled,true);
assert.equal(controls['#levareDemonstrationsField'].hidden,true);
controlContext.checkpointInspection.data.training_contract={levare:{auxiliary_scale:0,demonstrations:'off'}};
updateFields();
assert.equal(scaleControl.value,'0');
assert.equal(scaleControl.disabled,true);
assert.equal(controls['#levareAuxiliaryScaleField'].hidden,false);
assert.equal(controls['#levarePreferencesPath'].disabled,true);
controlContext.checkpointInspection.data.training_contract={};
updateFields();
assert.equal(scaleControl.value,'1');
assert.equal(controls['#levarePreferencesPath'].disabled,false);
controlContext.currentTrainingMode=()=> 'fresh';
updateFields();
assert.equal(controls['#levareAuxiliaryScaleField'].hidden,true);
const setup = source.slice(source.indexOf('const recommendedLearning ='),source.indexOf('function migrateComposerV2ReleaseDefaults'))+
  extract('applyControlMap','applyAutoQualityPreset')+
  source.slice(source.indexOf('const V2_TRAIN_SMOKE_PLAN'),source.indexOf('function applyV2GenPreset'));
vm.runInNewContext(setup+"\napplyV2TrainPreset('smoke');restoreRecommendedLearning();",form);
assert.deepEqual(['Epochs','LimitCharts','MaxSteps','ValidationMaxBatches'].map(id=>fields['#v2Train'+id].value),
  ['4','0','0','128']);
form.currentTrainingMode=()=> 'resume';
vm.runInNewContext(setup+"\napplyV2TrainPreset('standard16g');",{...form});
assert.equal(fields['#v2TrainBatchSize'].value,'4');
assert.equal(fields['#v2TrainGradAccumulation'].value,'8');
const slots = [{id:'trainingMode',value:'fresh',dataset:{}},
  {id:'v2TrainDifficultySlot4',type:'checkbox',checked:true,dataset:{}},
  {id:'v2TrainDifficultySource',value:'chartgate',dataset:{}}];
const state = {settingsFields:()=>slots,element:()=>null,v2ConditionState:new Map(),hadLevareV2Defaults:true,
  v2ConditionActive:false,v2TrainPlanBeforeSmoke:null};
state.values=vm.runInNewContext(extract('collectSettings','migrateSongFormQualityDefaults')+'\ncollectSettings()',state);
assert.equal(state.values.__composerV2MasterSlotsDefault,1);
delete state.values.__composerV2MasterSlotsDefault;
vm.runInNewContext(source.slice(source.indexOf('if (values.__composerV2MasterSlotsDefault'),
  source.indexOf('  migrateSongFormQualityDefaults(values);')),state);
assert.equal(state.values.v2TrainDifficultySlot4,true);
const workspace=fs.readFileSync(path.join(__dirname,'../src/maichart/webui/static/workspace.js'),'utf8');
const summary=vm.runInNewContext(workspace.slice(workspace.indexOf('const value = (id'),workspace.indexOf('function v2GenerationSearchSummary'))+
  '\nv2DifficultySummary()', {document:{getElementById:id=>slots.find(f=>f.id===id)}});
assert.match(summary,/EXPERT/);
console.log('PASS: progress, group validation, batch warnings, presets and training selection.');
