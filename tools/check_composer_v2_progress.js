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
const persisted = view({status:'running', result:{epoch_target:20, composer_v2_training_metrics:training,
  composer_v2_checkpoint_validation:rows[1], composer_v2_validation_history:rows,
  composer_v2_stage:'training'}});
assert.equal(card(persisted, '最近固定验证步'), '1000');
assert.equal(card(persisted, '固定片段非相位时序 loss'), '0.7000');
assert.equal(persisted.validationHistory.length, 2);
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
  composer_v2_checkpoint_validation:{...rows[1],validation_group_choices:[0,42,0]},
  composer_v2_training_metrics:{...training,levare_group_updates:80,
    levare_losses:{levare_recognition_loss:.32,levare_group_loss:.56}},
  composer_v2_hand_labels:{train:{unique_selected:28,hits:26,built:2,no_labels:3}},
}});
assert.doesNotMatch(levare.status,/训练中|正在估算/);
assert.equal(card(levare,'编排构思学习'),'全曲构思与配置组');
assert.equal(card(levare,'动作辨认损失'),'0.3200');
assert.equal(card(levare,'验证时各候选位首选次数（不采样）'),'0 / 42 / 0');
assert.equal(card(levare,'含有效配置组的更新步数（累计）'),'80');
assert.equal(card(levare,'已有缓存 / 本次新建'),'26 / 2');
assert.equal(card(levare,'整个任务预计剩余'),'本次任务已结束');
console.log('PASS: persisted/log-only validation, de-duplication, missing metrics and mid-epoch validation ETA.');
