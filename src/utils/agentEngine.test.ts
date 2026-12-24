import assert from 'node:assert/strict';
import test from 'node:test';
import type { BiometricProfile } from '../types/biometric';
import { findProfileByTarget, runLocalOfflineAgent } from './agentEngine';

const sampleProfiles: BiometricProfile[] = [
  {
    id: 'p1',
    name: 'Sara',
    role: 'engineer',
    createdAt: 1000,
    updatedAt: 1000,
    faceEmbedding: null,
    faceSampleCount: 0,
    faceSamples: [],
    voiceEmbedding: null,
    voiceSampleCount: 0,
    voiceSamples: [],
  },
  {
    id: 'p2',
    name: 'Ali Ahmed',
    role: 'admin',
    createdAt: 2000,
    updatedAt: 2000,
    faceEmbedding: null,
    faceSampleCount: 0,
    faceSamples: [],
    voiceEmbedding: null,
    voiceSampleCount: 0,
    voiceSamples: [],
  },
];

test('findProfileByTarget resolves by id, exact name, and partial name', () => {
  assert.equal(findProfileByTarget(sampleProfiles, 'p2')?.name, 'Ali Ahmed');
  assert.equal(findProfileByTarget(sampleProfiles, 'sara')?.id, 'p1');
  assert.equal(findProfileByTarget(sampleProfiles, 'ahmed')?.id, 'p2');
  assert.equal(findProfileByTarget(sampleProfiles, 'missing'), undefined);
});

test('runLocalOfflineAgent handles add, rename, role update, list, and delete', () => {
  const added = runLocalOfflineAgent('add Maya as lead', sampleProfiles);
  assert.equal(added.actions.length, 1);
  assert.deepEqual(added.actions[0], { type: 'add_identity', name: 'Maya', role: 'lead' });

  const renamed = runLocalOfflineAgent('rename Sara to Sara Lee', sampleProfiles);
  assert.deepEqual(renamed.actions[0], {
    type: 'edit_identity',
    target: 'p1',
    newName: 'Sara Lee',
  });

  const roleChanged = runLocalOfflineAgent('set role of Ali to owner', sampleProfiles);
  assert.deepEqual(roleChanged.actions[0], {
    type: 'edit_identity',
    target: 'p2',
    newRole: 'owner',
  });

  const deleted = runLocalOfflineAgent('delete Sara', sampleProfiles);
  assert.deepEqual(deleted.actions[0], { type: 'remove_identity', target: 'p1' });

  const listed = runLocalOfflineAgent('list identities', sampleProfiles);
  assert.equal(listed.actions.length, 0);
  assert.match(listed.reply, /2 identities/);
  assert.match(listed.reply, /Sara/);
  assert.match(listed.reply, /Ali Ahmed/);

  const noted = runLocalOfflineAgent('set note for Sara to lab access', sampleProfiles);
  assert.deepEqual(noted.actions[0], {
    type: 'edit_identity',
    target: 'p1',
    newNotes: 'lab access',
  });
});

test('runLocalOfflineAgent summarizes recent checks offline', () => {
  const empty = runLocalOfflineAgent('summarize recent checks', sampleProfiles, []);
  assert.match(empty.reply, /No recent recognition checks/i);

  const summary = runLocalOfflineAgent('summarize recent checks', sampleProfiles, [
    {
      id: 'r1',
      timestamp: Date.now(),
      modality: 'dual',
      status: 'verified',
      matchedProfileId: 'p1',
      matchedName: 'Sara',
      matchedRole: 'engineer',
      score: 0.91,
      margin: 0.25,
      faceScore: 0.92,
      voiceScore: 0.9,
      thresholdUsed: 0.75,
      faceLatencyMs: 24,
      voiceLatencyMs: 8,
      totalLatencyMs: 32,
      quality: 0.9,
      candidates: [],
      sourceLabel: 'live:auto',
    },
    {
      id: 'r2',
      timestamp: Date.now() - 5000,
      modality: 'face',
      status: 'unknown',
      matchedProfileId: null,
      matchedName: null,
      matchedRole: null,
      score: 0.42,
      margin: 0.1,
      faceScore: 0.42,
      voiceScore: null,
      thresholdUsed: 0.74,
      faceLatencyMs: 20,
      voiceLatencyMs: null,
      totalLatencyMs: 20,
      quality: 0.85,
      candidates: [],
      sourceLabel: 'neural:live',
    },
  ]);

  assert.equal(summary.actions.length, 0);
  assert.match(summary.reply, /1 verified/);
  assert.match(summary.reply, /1 unknown/);
  assert.match(summary.reply, /Sara/);
});
